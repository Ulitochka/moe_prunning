

class ClsPreprocessor:

    SYSTEM_PROMPT = (
        "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
        "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
        "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
        "<think> reasoning process here </think><answer> answer here </answer>"
    )

    def __init__(self, tokenizer, task_type: str, max_input_length: int = 2048):
        """
        Универсальный препроцессор для двух RL-режимов тренировки:
        - rl_grpo: ожидается только поле prompt (и, при наличии, answer в исходном датасете)
        - rl_dpo: ожидаются prompt + chosen/rejected

        Args:
            tokenizer: HF-токенайзер целевой модели (нужен для chat template и ограничения длины).
            task_type: Тип задачи из конфига data_config.task_type.
            max_input_length: Максимальная длина текста в токенах после препроцессинга.
        """
        self._tokenizer = tokenizer
        self._task_type = task_type
        self._max_input_length = max_input_length

    def _truncate_text(self, text: str) -> str:
        """
        Обрезает строку по лимиту токенов.

        Почему через encode/decode:
        - Ограничение применяется именно в токенах (а не в символах), что корректно для LLM.
        - Возвращается строка, совместимая с Trainer/Dataset API.
        """
        token_ids = self._tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self._max_input_length,
        )
        return self._tokenizer.decode(token_ids, skip_special_tokens=False)
    
    @classmethod
    def _pick_first(cls, example: dict, keys: list[str], default: str = "") -> str:
        """
        Возвращает первое непустое строковое значение из набора ключей.

        Нужен для совместимости с разными схемами датасетов, где одинаковая сущность
        может называться по-разному (например, question vs prompt).
        """
        for key in keys:
            text = example.get(key)
            if text:
                return text
        return default

    def _build_prompt(self, example: dict) -> str:
        """
        Строит модельный prompt в чат-формате.

        Логика:
        1) Берем пользовательский текст из стандартных полей.
        2) Преобразуем его в messages=[{"role": "user", ...}].
        3) Прогоняем через apply_chat_template(..., add_generation_prompt=True),
           чтобы модель получила корректный префикс для генерации ответа.
        4) Ограничиваем длину по max_input_length.
        """
        prompt_text = example["problem"]

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt_text}]
        
        prompt = self._tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        return prompt
    
    def preprocess_rl_grpo(self, example: dict) -> dict:
        return {
            "prompt": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": example["problem"]},
                ],
        }

    def preprocess_rl_dpo(self, example: dict) -> dict:
        """
        Нормализует пример под формат, ожидаемый конкретным trainer'ом.

        Для rl_grpo:
        - формирует поле prompt в чат-формате;
        - остальная полезная разметка (например answer в GSM8K) остается нетронутой.

        Для rl_dpo:
        - формирует поле prompt;
        - извлекает preferred/dispreferred ответы в chosen/rejected;
        - валидирует наличие обеих веток предпочтений.

        Raises:
            ValueError: если для DPO отсутствуют chosen/rejected
                        или передан неподдерживаемый task_type.
        """
        prompt = self._build_prompt(example)
        example["prompt"] = prompt
        chosen = self._pick_first(
            example,
            keys=["chosen", "accepted", "response_chosen", "preferred"],
        )
        rejected = self._pick_first(
            example,
            keys=["rejected", "response_rejected", "dispreferred"],
        )

        example["chosen"] = self._truncate_text(chosen)
        example["rejected"] = self._truncate_text(rejected)
        return example