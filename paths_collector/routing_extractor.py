from typing import Any, List, Tuple

import torch
import torch.nn.functional as F


class TopKRoutingExtractor:
    """
    Класс для извлечения top-k маршрутизации токенов из выхода MoE-модели.

    - изолирует всю логику работы с `router_logits` в одном месте;
    - упрощает тестирование (можно отдельно проверять обработку форм тензоров и top-k);
    - снижает сложность основного пайплайна `collect_and_store_routing`.

    Что делает класс:
    1) получает `router_logits` из выхода модели;
    2) приводит представление к списку слоёв;
    3) на каждом слое приводит форму к `[B, S, E]`;
    4) считает вероятности по экспертам и выбирает top-k;
    5) собирает общий тензор маршрутов по слоям.
    """

    def __init__(self, top_k: int):
        # `top_k` сохраняем как int один раз, чтобы ниже не делать повторные приведения.
        self.top_k = int(top_k)

    def _get_router_logits(self, outputs: Any) -> Any:
        """
        Безопасно извлекает `router_logits` из `outputs`.

        Поддерживаем оба типичных формата:
        - объект с атрибутом `outputs.router_logits`;
        - словарь с ключом `outputs["router_logits"]`.
        """
        router_logits = getattr(outputs, "router_logits", None)
        if router_logits is None and isinstance(outputs, dict):
            router_logits = outputs.get("router_logits")
        if router_logits is None:
            raise RuntimeError(
                "Model output does not include router_logits. "
                "Check that model is MoE-compatible and output_router_logits=True is passed."
            )
        return router_logits

    def _as_layer_list(self, router_logits: Any) -> List[torch.Tensor]:
        """
        Преобразует `router_logits` к списку тензоров по слоям.

        Ожидаемые форматы:
        - 4D-тензор `[L, B, S, E]` (или эквивалентный по смыслу), где первый индекс — слой;
        - список/кортеж тензоров по слоям.
        """
        if isinstance(router_logits, torch.Tensor):
            if router_logits.dim() == 4:
                return [router_logits[layer_idx] for layer_idx in range(router_logits.shape[0])]
            raise ValueError(f"Unsupported tensor format for router_logits: shape={tuple(router_logits.shape)}")

        if isinstance(router_logits, (list, tuple)):
            return list(router_logits)

        raise ValueError(f"Unsupported router_logits type: {type(router_logits)}")

    def _reshape_layer_logits(
        self,
        layer_logits: torch.Tensor,
        batch_size: int,
        seq_len: int,
        layer_idx: int,
    ) -> torch.Tensor:
        """
        Приводит logits слоя к форме `[B, S, E]`.

        Поддерживаем два часто встречающихся представления:
        - уже развёрнутое `[B, S, E]`;
        - сплющенное `[B*S, E]`, которое разворачиваем обратно.
        """
        if layer_logits.dim() == 3 and layer_logits.shape[0] == batch_size and layer_logits.shape[1] == seq_len:
            return layer_logits
        if layer_logits.dim() == 2 and layer_logits.shape[0] == batch_size * seq_len:
            return layer_logits.view(batch_size, seq_len, -1)
        raise ValueError(
            f"Unsupported router logits shape at layer {layer_idx}: {tuple(layer_logits.shape)}; "
            f"expected [B,S,E] or [B*S,E]"
        )

    def _extract_layer_topk(self, layer_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Для одного слоя считает вероятности и извлекает top-k экспертов.

        Возвращает:
        - `top_indices`: индексы экспертов формы `[B, S, K]`;
        - `top_scores`: вероятности выбранных экспертов формы `[B, S, K]`.
        """
        # Важно: применяем softmax, чтобы получить интерпретируемые вероятности,
        # а не сырые logits. Так метрика стабильнее при сравнении разных батчей.
        probs = F.softmax(layer_logits.float(), dim=-1)
        k = min(self.top_k, int(probs.shape[-1]))
        top_scores, top_indices = torch.topk(probs, k=k, dim=-1)
        return top_indices, top_scores

    def extract(
        self,
        outputs: Any,
        batch_size: int,
        seq_len: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Извлекает top-k маршруты для всех слоёв сразу.

        Возвращает:
        - `expert_ids` формы `[B, S, L, K]`;
        - `expert_scores` формы `[B, S, L, K]`;
        - `num_experts`: число экспертов `E`.
        """
        router_logits = self._get_router_logits(outputs)
        layer_logits_list = self._as_layer_list(router_logits)
        if not layer_logits_list:
            raise RuntimeError("router_logits is empty, cannot extract expert routes")

        per_layer_ids: List[torch.Tensor] = []
        per_layer_scores: List[torch.Tensor] = []
        num_experts = None

        for layer_idx, layer_logits in enumerate(layer_logits_list):
            layer_logits = self._reshape_layer_logits(
                layer_logits=layer_logits,
                batch_size=batch_size,
                seq_len=seq_len,
                layer_idx=layer_idx,
            )
            if num_experts is None:
                num_experts = int(layer_logits.shape[-1])

            layer_ids, layer_scores = self._extract_layer_topk(layer_logits)
            # With `device_map="auto"` different MoE layers may live on GPU and CPU;
            # stack therefore needs a common device. Indices/scores are small.
            per_layer_ids.append(layer_ids.cpu())
            per_layer_scores.append(layer_scores.cpu())

        expert_ids = torch.stack(per_layer_ids, dim=2)        # [B, S, L, K]
        expert_scores = torch.stack(per_layer_scores, dim=2)  # [B, S, L, K]
        return expert_ids, expert_scores, int(num_experts)

    def extract_top1(
        self,
        outputs: Any,
        batch_size: int,
        seq_len: int,
    ) -> Tuple[torch.Tensor, int]:
        """
        Упрощённый интерфейс для сценариев, где нужен только top-1 эксперт.

        Возвращает:
        - `top1_expert_ids` формы `[B, S, L]`:
          для каждого токена хранится один лучший эксперт на каждом слое;
        - `num_experts`: число экспертов `E`.
        """
        expert_ids, _, num_experts = self.extract(
            outputs=outputs,
            batch_size=batch_size,
            seq_len=seq_len,
        )
        # Берём первый столбец по top-k оси: это и есть top-1 маршрут.
        top1_expert_ids = expert_ids[..., 0]
        return top1_expert_ids, num_experts
