"""Compare an experimental MLX tree with a matching small sklearn tree."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from paths_cls.data_tools.feature_cache import vectorized_context
from paths_cls.mlx_forest import MLXForestClassifier


def split(cache_dir, name, limit, window=2):
    raw = np.load(cache_dir / f"{name}_x.npy", mmap_mode="r")
    labels = np.load(cache_dir / f"{name}_y.npy", mmap_mode="r")
    ids = np.load(cache_dir / f"{name}_sample_ids.npy", mmap_mode="r")
    indices = np.load(cache_dir / f"{name}_word_indices.npy", mmap_mode="r")
    rng = np.random.default_rng(42 if name == "train" else 43)
    selected = np.sort(rng.choice(len(raw), min(limit, len(raw)), replace=False))
    x = vectorized_context(raw, ids, indices, window)[selected]
    return x, labels[selected]


def check_histogram():
    rng = np.random.default_rng(7)
    x = rng.integers(0, 8, (103, 7), dtype=np.uint32).astype(np.float32)
    y = rng.integers(0, 4, 103, dtype=np.uint32)
    rows = rng.integers(0, 103, 130, dtype=np.uint32)
    features = np.array([0, 3, 6], dtype=np.uint32)
    model = MLXForestClassifier(n_bins=8)
    actual = model._histogram(mx.array(x), mx.array(y), rows, features, 4)
    expected = np.zeros_like(actual)
    for row in rows:
        for slot, feature in enumerate(features):
            expected[slot, int(x[row, feature]), y[row]] += 1
    np.testing.assert_array_equal(actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-rows", type=int, default=10_000)
    parser.add_argument("--test-rows", type=int, default=2_000)
    parser.add_argument("--trees", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args()
    check_histogram()
    x_train, y_train = split(args.cache_dir, "train", args.train_rows)
    x_test, y_test = split(args.cache_dir, "test", args.test_rows)

    mlx_model = MLXForestClassifier(
        n_estimators=args.trees, max_depth=args.max_depth, n_bins=64,
        max_features="sqrt", min_samples_leaf=1, bootstrap=True,
        class_weight="balanced", random_state=42,
    )
    start = time.perf_counter()
    mlx_model.fit(x_train, y_train)
    mlx_fit = time.perf_counter() - start
    start = time.perf_counter()
    mlx_pred = mlx_model.predict(x_test)
    mlx_predict = time.perf_counter() - start

    sklearn_model = RandomForestClassifier(
        n_estimators=args.trees, max_depth=args.max_depth, max_features="sqrt",
        min_samples_leaf=1, bootstrap=True, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    start = time.perf_counter()
    sklearn_model.fit(x_train, y_train)
    sklearn_fit = time.perf_counter() - start
    start = time.perf_counter()
    sklearn_pred = sklearn_model.predict(x_test)
    sklearn_predict = time.perf_counter() - start

    result = {
        "train_rows": len(y_train), "test_rows": len(y_test), "feature_dim": x_train.shape[1],
        "trees": args.trees, "max_depth": args.max_depth, "sampling": "uniform_without_replacement",
        "histogram_exact": True, "mlx_device": str(mx.default_device()),
        "mlx": {
            "fit_seconds": mlx_fit, "predict_seconds": mlx_predict,
            "gpu_histogram_seconds": mlx_model.gpu_histogram_seconds_,
            "gpu_histogram_calls": mlx_model.gpu_histogram_calls_,
            "nodes": [len(tree) for tree in mlx_model.trees_],
            "accuracy": accuracy_score(y_test, mlx_pred),
            "macro_f1": f1_score(y_test, mlx_pred, average="macro", zero_division=0),
        },
        "sklearn": {
            "fit_seconds": sklearn_fit, "predict_seconds": sklearn_predict,
            "accuracy": accuracy_score(y_test, sklearn_pred),
            "macro_f1": f1_score(y_test, sklearn_pred, average="macro", zero_division=0),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
