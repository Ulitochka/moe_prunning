import ast
import csv
import os
from typing import Dict

import numpy as np
from tqdm.auto import tqdm


class ClsPreprocessor:
    """
    Preprocessor for classification-style inputs.

    Logic: keep only UPOS tags from each sample.
    """


    def __init__(
        self,
        prune_ration: str = "no",
        layers_position: str = "last",
        experts_per_layer: int = 8,
    ):
        self.prune_ration = prune_ration
        self.layers_position = layers_position
        self.experts_per_layer = int(experts_per_layer)

    def _prune_layers(self, features):
        """Drop features by layer count when pruning is requested."""
        if self.prune_ration == "no":
            return features

        try:
            layers_to_prune = int(self.prune_ration)
        except ValueError as exc:
            raise ValueError(
                f"prune_ration must be integer or 'no', got: {self.prune_ration}"
            ) from exc

        if layers_to_prune < 0:
            raise ValueError(f"prune_ration must be >= 0, got: {layers_to_prune}")
        if layers_to_prune == 0:
            return features

        features_to_drop = layers_to_prune * self.experts_per_layer
        if features_to_drop >= len(features):
            raise ValueError(
                f"Requested to drop {features_to_drop} features, but sample has only {len(features)}"
            )

        if self.layers_position == "last":
            return features[:-features_to_drop]

        if self.layers_position == "first":
            return features[features_to_drop:]

        raise ValueError(
            f"layers_position must be 'first' or 'last', got: {self.layers_position}"
        )

    @staticmethod
    def parse_feature_vector(raw_value):
        """Parse '[1, 2, 3]' string to numeric list."""
        if isinstance(raw_value, list):
            return [float(x) for x in raw_value]

        if not isinstance(raw_value, str):
            raise ValueError(f"Expected string/list with features, got: {type(raw_value)}")

        parsed = ast.literal_eval(raw_value)
        if not isinstance(parsed, list):
            raise ValueError(f"Feature value must be list, got: {type(parsed)}")

        return [float(x) for x in parsed]

    def load_xy_from_csv(
        self,
        csv_path: str,
        feature_col: str,
        label_col: str,
        nrows=None,
    ):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV not found: {csv_path}")

        features = []
        labels = []
        meta_rows = []

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            if feature_col not in fieldnames:
                raise KeyError(f"Feature column '{feature_col}' not found in {csv_path}")
            if label_col not in fieldnames:
                raise KeyError(f"Label column '{label_col}' not found in {csv_path}")

            iterator = tqdm(
                reader,
                total=nrows,
                desc=f"Loading {os.path.basename(csv_path)}",
                unit="rows",
                dynamic_ncols=True,
            )
            for idx, row in enumerate(iterator):
                if nrows is not None and idx >= nrows:
                    break

                raw_features = row.get(feature_col)
                raw_label = row.get(label_col)
                if raw_features in (None, "") or raw_label in (None, ""):
                    continue

                try:
                    parsed_features = self.parse_feature_vector(raw_features)
                    parsed_features = self._prune_layers(parsed_features)
                except Exception as exc:
                    raise ValueError(
                        f"Failed to parse features at {csv_path}, row #{idx + 2}: {raw_features}"
                    ) from exc

                features.append(parsed_features)
                labels.append(str(raw_label))
                meta_rows.append(
                    {
                        "sample_id": row.get("sample_id", ""),
                        "split": row.get("split", ""),
                        "word_idx": row.get("word_idx", ""),
                        "word": row.get("word", ""),
                    }
                )

        if not features:
            raise ValueError(f"No valid rows loaded from {csv_path}")

        unique_feature_lengths = {len(vec) for vec in features}
        if len(unique_feature_lengths) != 1:
            raise ValueError(
                f"Inconsistent feature vector lengths in {csv_path}: {sorted(unique_feature_lengths)}"
            )

        x = np.asarray(features, dtype=np.float32)
        y = np.asarray(labels, dtype=str)

        if x.ndim != 2:
            raise ValueError(f"Parsed features must have 2 dimensions, got shape={x.shape}")

        return x, y, meta_rows
