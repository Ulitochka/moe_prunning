from typing import Any, Dict, List, Optional


class ClsPreprocessor:
    """
    Preprocessor for classification-style inputs.

    Logic: keep token class tags (e.g. UPOS/DEPREL) from each sample.
    """

    DEFAULT_UPOS_TO_ID = {
        "ADJ": 0,
        "ADP": 1,
        "ADV": 2,
        "AUX": 3,
        "CCONJ": 4,
        "DET": 5,
        "INTJ": 6,
        "NOUN": 7,
        "NUM": 8,
        "PART": 9,
        "PRON": 10,
        "PROPN": 11,
        "PUNCT": 12,
        "SCONJ": 13,
        "SYM": 14,
        "VERB": 15,
        "X": 16,
    }

    def __init__(
        self,
        tokenizer,
        max_input_length: int = 512,
        token_class_field: str = "upos",
        class_to_id: Optional[Dict[str, int]] = None,
    ):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.token_class_field = str(token_class_field).strip().lower() or "upos"
        default_class_to_id: Dict[str, int] = self.DEFAULT_UPOS_TO_ID if self.token_class_field == "upos" else {}
        self.class_to_id = dict(class_to_id or default_class_to_id)
        self.word_label_key = f"word_{self.token_class_field}"
        self.token_label_key = f"token_{self.token_class_field}"

    @staticmethod
    def _extract_tags(tags_field: Any) -> List[str]:
        if tags_field is None:
            return []
        if isinstance(tags_field, list):
            raw_tags = tags_field
        else:
            raw_tags = str(tags_field).split()
        return [str(tag) for tag in raw_tags if tag not in (None, "", "_")]

    def _to_label_id(self, label: str) -> int:
        if label in self.class_to_id:
            return self.class_to_id[label]
        if "X" in self.class_to_id:
            return self.class_to_id["X"]
        label_id = len(self.class_to_id)
        self.class_to_id[label] = label_id
        return label_id

    def preprocess_sample(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        words = sample.get("tokens", [])
        if not isinstance(words, list):
            words = str(words).split()
        words = [str(word) for word in words if str(word)]

        class_tags = self._extract_tags(sample.get(self.token_class_field))
        aligned_word_count = min(len(words), len(class_tags))
        words = words[:aligned_word_count]
        class_tags = class_tags[:aligned_word_count]

        encoded = self.tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_input_length,
        )
        word_ids = encoded.word_ids()

        token_labels: List[str] = []
        label_ids: List[int] = []
        for word_idx in word_ids:
            if word_idx is None:
                token_labels.append("SPECIAL")
                label_ids.append(-100)
                continue

            tag_label = class_tags[word_idx] if word_idx < len(class_tags) else "X"
            token_labels.append(tag_label)
            label_ids.append(self._to_label_id(tag_label))

        encoded["labels"] = label_ids
        encoded[self.token_label_key] = token_labels
        encoded[self.word_label_key] = class_tags
        encoded["token_labels"] = token_labels
        encoded["word_labels"] = class_tags

        # Backward compatibility for consumers expecting UPOS field names.
        if self.token_class_field == "upos":
            encoded["token_upos"] = token_labels
            encoded["word_upos"] = class_tags
        return encoded

    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        return self.preprocess_sample(sample)
