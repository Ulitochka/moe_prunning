from typing import Any, Dict, List

import numpy as np


class ContextFeatureExtractor:
    """Builds contextual feature vectors using a fixed token window."""

    def __init__(self, context_window: int = 0, pad_value: float = 0.0):
        self.context_window = max(0, int(context_window))
        self.pad_value = float(pad_value)

    @staticmethod
    def _safe_int(value: Any, default: int = -1) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def transform(self, x: np.ndarray, meta_rows: List[Dict[str, Any]]) -> np.ndarray:
        """
        Expand per-token features with left/right context from the same sample.

        For context_window=2 output is:
            [x(w-2), x(w-1), x(w), x(w+1), x(w+2)]
        Missing neighbors are padded with zeros.
        """
        if x.ndim != 2:
            raise ValueError(f"Expected 2D features matrix, got shape={x.shape}")
        if len(meta_rows) != x.shape[0]:
            raise ValueError(
                f"Rows/meta size mismatch: features={x.shape[0]}, meta_rows={len(meta_rows)}"
            )
        if self.context_window == 0:
            return x

        num_rows, feat_dim = x.shape
        window = self.context_window
        output_dim = (2 * window + 1) * feat_dim
        contextual_x = np.full((num_rows, output_dim), self.pad_value, dtype=x.dtype)

        sample_ids = [self._safe_int(row.get("sample_id"), default=-1) for row in meta_rows]
        word_indices = [self._safe_int(row.get("word_idx"), default=-1) for row in meta_rows]

        for center_idx in range(num_rows):
            center_sample_id = sample_ids[center_idx]
            center_word_idx = word_indices[center_idx]

            for rel_pos in range(-window, window + 1):
                neighbor_idx = center_idx + rel_pos
                if neighbor_idx < 0 or neighbor_idx >= num_rows:
                    continue
                if sample_ids[neighbor_idx] != center_sample_id:
                    continue
                if word_indices[neighbor_idx] != center_word_idx + rel_pos:
                    continue

                block_idx = rel_pos + window
                start = block_idx * feat_dim
                end = start + feat_dim
                contextual_x[center_idx, start:end] = x[neighbor_idx]

        return contextual_x
