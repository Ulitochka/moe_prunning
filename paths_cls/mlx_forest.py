"""Experimental histogram-based Random Forest with GPU split statistics.

The Metal kernel computes per-feature, per-value, per-class histograms. Tree
control flow and row partitioning stay on the CPU. This is a prototype, not a
drop-in sklearn replacement.
"""

import math
import time

import mlx.core as mx
import numpy as np


_HISTOGRAM = mx.fast.metal_kernel(
    name="rf_class_histogram",
    input_names=["x", "y", "rows", "features"],
    output_names=["hist"],
    atomic_outputs=True,
    source="""
        uint elem = thread_position_in_grid.x;
        uint feature_count = features_shape[0];
        uint row_count = rows_shape[0];
        if (elem >= row_count * feature_count) return;
        uint row = rows[elem / feature_count];
        uint feature_slot = elem % feature_count;
        uint feature = features[feature_slot];
        int value = int(x[row * x_shape[1] + feature]);
        uint label = y[row];
        if (value >= 0 && value < B && label < C) {
            uint offset = (feature_slot * B + uint(value)) * C + label;
            atomic_fetch_add_explicit(&hist[offset], 1u, memory_order_relaxed);
        }
    """,
)

_PREDICT = mx.fast.metal_kernel(
    name="rf_predict_compact",
    input_names=["x", "features", "thresholds", "left", "right", "probabilities", "offsets"],
    output_names=["out"],
    source="""
        uint row = thread_position_in_grid.x;
        if (row >= x_shape[0]) return;
        for (uint cls = 0; cls < C; ++cls) out[row * C + cls] = 0.0f;
        for (uint tree = 0; tree < T; ++tree) {
            int node = offsets[tree];
            while (features[node] >= 0) {
                uint feature = uint(features[node]);
                node = x[row * x_shape[1] + feature] <= thresholds[node]
                    ? left[node] : right[node];
            }
            for (uint cls = 0; cls < C; ++cls) {
                out[row * C + cls] += probabilities[node * C + cls];
            }
        }
        for (uint cls = 0; cls < C; ++cls) out[row * C + cls] /= float(T);
    """,
)


class MLXForestClassifier:
    def __init__(self, n_estimators=1, max_depth=8, max_features="sqrt", min_samples_leaf=1,
                 bootstrap=True, class_weight="balanced", random_state=42, n_bins=64):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.bootstrap = bootstrap
        self.class_weight = class_weight
        self.random_state = random_state
        self.n_bins = n_bins
        self.trees_ = []
        self.gpu_histogram_seconds_ = 0.0
        self.gpu_histogram_calls_ = 0
        self._compact = None
        self._gpu_compact = None

    def _feature_count(self, width):
        if self.max_features == "sqrt":
            return max(1, math.isqrt(width))
        return width if self.max_features is None else int(self.max_features)

    def _histogram(self, gpu_x, gpu_y, rows, features, class_count):
        start = time.perf_counter()
        gpu_rows = mx.array(rows.astype(np.uint32, copy=False))
        gpu_features = mx.array(features.astype(np.uint32, copy=False))
        hist = _HISTOGRAM(
            inputs=[gpu_x, gpu_y, gpu_rows, gpu_features],
            template=[("B", self.n_bins), ("C", class_count)],
            grid=(len(rows) * len(features), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(len(features), self.n_bins, class_count)],
            output_dtypes=[mx.uint32],
            init_value=0,
        )[0]
        result = np.asarray(hist)
        self.gpu_histogram_seconds_ += time.perf_counter() - start
        self.gpu_histogram_calls_ += 1
        return result

    def _best_split(self, histogram, weights):
        counts = np.cumsum(histogram, axis=1, dtype=np.int64)
        total = counts[:, -1:, :]
        left_counts = counts[:, :-1, :]
        right_counts = total - left_counts
        left_n = left_counts.sum(axis=2)
        right_n = right_counts.sum(axis=2)
        left_weighted = left_counts * weights[None, None, :]
        right_weighted = right_counts * weights[None, None, :]
        left_w = left_weighted.sum(axis=2)
        right_w = right_weighted.sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = (left_weighted ** 2).sum(axis=2) / left_w
            score += (right_weighted ** 2).sum(axis=2) / right_w
        score[(left_n < self.min_samples_leaf) | (right_n < self.min_samples_leaf)] = -np.inf
        best = np.unravel_index(np.argmax(score), score.shape)
        parent = total[0, 0, :] * weights
        parent_score = (parent ** 2).sum() / parent.sum()
        if not np.isfinite(score[best]) or score[best] <= parent_score + 1e-7:
            return None
        return best

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float32)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        encoded = encoded.astype(np.uint32, copy=False)
        if x.ndim != 2 or len(x) != len(encoded):
            raise ValueError("Expected X with one row per label")
        if not np.isfinite(x).all() or not np.equal(x, np.floor(x)).all():
            raise ValueError("Prototype supports only finite integer-valued features")
        if x.min() < 0 or x.max() >= self.n_bins:
            raise ValueError("Feature values exceed histogram bin range")
        class_count = len(self.classes_)
        if self.class_weight == "balanced":
            frequencies = np.bincount(encoded, minlength=class_count)
            weights = len(encoded) / (class_count * frequencies)
        elif self.class_weight is None:
            weights = np.ones(class_count)
        else:
            raise ValueError("Only balanced or None class_weight is supported")

        gpu_x = mx.array(x)
        gpu_y = mx.array(encoded)
        mx.eval(gpu_x, gpu_y)
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        self.gpu_histogram_seconds_ = 0.0
        self.gpu_histogram_calls_ = 0
        self._compact = None
        self._gpu_compact = None
        feature_count = self._feature_count(x.shape[1])

        for _ in range(self.n_estimators):
            rows = (rng.integers(0, len(x), len(x), dtype=np.uint32)
                    if self.bootstrap else np.arange(len(x), dtype=np.uint32))
            nodes = []

            def build(node_rows, depth):
                counts = np.bincount(encoded[node_rows], minlength=class_count)
                weighted = counts * weights
                probability = weighted / weighted.sum()
                node_id = len(nodes)
                nodes.append({"feature": -1, "threshold": -1, "left": -1, "right": -1,
                              "probability": probability})
                if depth >= self.max_depth or len(node_rows) < 2 * self.min_samples_leaf:
                    return node_id
                if np.count_nonzero(counts) <= 1:
                    return node_id
                selected = rng.choice(x.shape[1], feature_count, replace=False).astype(np.uint32)
                hist = self._histogram(gpu_x, gpu_y, node_rows, selected, class_count)
                best = self._best_split(hist, weights)
                if best is None:
                    return node_id
                feature = int(selected[best[0]])
                threshold = int(best[1])
                left_mask = x[node_rows, feature] <= threshold
                left_rows, right_rows = node_rows[left_mask], node_rows[~left_mask]
                nodes[node_id]["feature"] = feature
                nodes[node_id]["threshold"] = threshold
                nodes[node_id]["left"] = build(left_rows, depth + 1)
                nodes[node_id]["right"] = build(right_rows, depth + 1)
                return node_id

            build(rows, 0)
            self.trees_.append(nodes)
        return self

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32)
        result = np.zeros((len(x), len(self.classes_)), dtype=np.float64)
        for nodes in self.trees_:
            for row, values in enumerate(x):
                node = nodes[0]
                while node["feature"] >= 0:
                    next_id = node["left"] if values[node["feature"]] <= node["threshold"] else node["right"]
                    node = nodes[next_id]
                result[row] += node["probability"]
        return result / len(self.trees_)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

    def compact_arrays(self):
        if self._compact is not None:
            return self._compact
        offsets = []
        features, thresholds, left, right, probabilities = [], [], [], [], []
        for nodes in self.trees_:
            offset = len(features)
            offsets.append(offset)
            for node in nodes:
                features.append(node["feature"])
                thresholds.append(node["threshold"])
                left.append(offset + node["left"] if node["left"] >= 0 else -1)
                right.append(offset + node["right"] if node["right"] >= 0 else -1)
                probabilities.append(node["probability"])
        self._compact = {
            "features": np.asarray(features, dtype=np.int32),
            "thresholds": np.asarray(thresholds, dtype=np.float32),
            "left": np.asarray(left, dtype=np.int32),
            "right": np.asarray(right, dtype=np.int32),
            "probabilities": np.asarray(probabilities, dtype=np.float32),
            "offsets": np.asarray(offsets, dtype=np.int32),
        }
        return self._compact

    def predict_proba_gpu(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("Expected 2D features")
        compact = self.compact_arrays()
        if self._gpu_compact is None:
            self._gpu_compact = [mx.array(compact[key]) for key in (
                "features", "thresholds", "left", "right", "probabilities", "offsets"
            )]
        result = _PREDICT(
            inputs=[mx.array(x), *self._gpu_compact],
            template=[("C", len(self.classes_)), ("T", self.n_estimators)],
            grid=(len(x), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(len(x), len(self.classes_))],
            output_dtypes=[mx.float32],
        )[0]
        return np.asarray(result)

    def predict_gpu(self, x):
        return self.classes_[self.predict_proba_gpu(x).argmax(axis=1)]

    def save_compact(self, path):
        np.savez_compressed(path, classes=self.classes_, **self.compact_arrays())

    @classmethod
    def load_compact(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            compact = {key: saved[key] for key in (
                "features", "thresholds", "left", "right", "probabilities", "offsets"
            )}
            classes = saved["classes"]
        model = cls(n_estimators=len(compact["offsets"]))
        model.classes_ = classes
        model._compact = compact
        return model
