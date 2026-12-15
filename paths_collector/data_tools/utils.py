from typing import Any, List, Set


def log_first_token_class_pairs(logger, tokenizer, split_name: str, dataset: Any, top_k: int = 10) -> None:
    if len(dataset) == 0:
        logger.info("%s split is empty, no preview available", split_name)
        return

    sample = dataset[0]
    # Prefer original word-level tokens for readable logging.
    words = sample.get("tokens", [])
    word_labels = sample.get("word_labels", sample.get("word_upos", []))
    if words and word_labels:
        preview_size = min(top_k, len(words), len(word_labels))
        pairs = [f"{words[idx]}->{word_labels[idx]}" for idx in range(preview_size)]
    else:
        input_ids = sample.get("input_ids", [])
        token_labels = sample.get("token_labels", sample.get("token_upos", []))
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        preview_size = min(top_k, len(tokens), len(token_labels))
        pairs = [f"{tokens[idx]}->{token_labels[idx]}" for idx in range(preview_size)]

    logger.info(
        "First %s sample: first %d token/class pairs: %s",
        split_name,
        preview_size,
        ", ".join(pairs),
    )


def collect_moe_layer_expert_counts(model: Any) -> List[int]:
    """
    Возвращает число экспертов для каждого слоя, где обнаружены expert-модули.
    """
    experts_per_layer: List[int] = []
    seen_module_ids: Set[int] = set()

    for module_name, module in model.named_modules():
        # Пропускаем корневой модуль: у Qwen3.5 MoE у него есть служебный
        # атрибут `num_experts`, но это не отдельный MoE-слой.
        if module is model or module_name == "":
            continue

        # Не считаем контейнеры вида "...experts" как отдельные MoE-слои.
        if module_name.endswith(".experts") or ".experts." in module_name:
            continue

        module_id = id(module)
        if module_id in seen_module_ids:
            continue

        expert_count = None

        module_num_experts = getattr(module, "num_experts", None)
        if isinstance(module_num_experts, int) and module_num_experts > 0:
            expert_count = int(module_num_experts)
        else:
            experts_attr = getattr(module, "experts", None)
            if experts_attr is not None:
                try:
                    experts_len = len(experts_attr)
                except TypeError:
                    experts_len = 0
                if experts_len > 0:
                    expert_count = int(experts_len)

        if expert_count is not None:
            experts_per_layer.append(expert_count)
            seen_module_ids.add(module_id)

    return experts_per_layer
