"""Reusable numeric cache and vectorized context features for path classification."""

import csv
import json
import time
from pathlib import Path

import numpy as np


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def vectorized_context(x, sample_ids, word_indices, window, pad_value=0.0):
    """Match ContextFeatureExtractor.transform without a Python loop over rows."""
    if x.ndim != 2 or len(sample_ids) != len(x) or len(word_indices) != len(x):
        raise ValueError("Mismatched feature and metadata shapes")
    window = max(0, int(window))
    if window == 0:
        return x

    count, width = x.shape
    out = np.full((count, (2 * window + 1) * width), pad_value, dtype=x.dtype)
    for rel in range(-window, window + 1):
        block = slice((rel + window) * width, (rel + window + 1) * width)
        if rel == 0:
            out[:, block] = x
            continue
        if abs(rel) >= count:
            continue
        center = slice(max(0, -rel), min(count, count - rel))
        neighbor = slice(max(0, rel), min(count, count + rel))
        valid = (sample_ids[center] == sample_ids[neighbor]) & (
            word_indices[neighbor] == word_indices[center] + rel
        )
        np.copyto(out[center, block], x[neighbor], where=valid[:, None])
    return out


def _read_split(path, feature_column, label_column, include_words):
    features, labels, sample_ids, word_indices, words = [], [], [], [], []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if feature_column not in fields or label_column not in fields:
            raise KeyError(f"Required columns missing from {path}")
        width = None
        for row_number, row in enumerate(reader, start=2):
            raw, label = row.get(feature_column), row.get(label_column)
            if raw in (None, "") or label in (None, ""):
                continue
            if not raw.startswith("[") or not raw.endswith("]"):
                raise ValueError(f"Invalid feature list at {path}:{row_number}")
            values = np.fromstring(raw[1:-1], dtype=np.float32, sep=",")
            if not len(values) or len(values) != raw.count(",") + 1:
                raise ValueError(f"Invalid numeric features at {path}:{row_number}")
            if width is None:
                width = len(values)
            elif len(values) != width:
                raise ValueError(f"Feature width mismatch at {path}:{row_number}")
            features.append(values)
            labels.append(str(label))
            sample_ids.append(_safe_int(row.get("sample_id")))
            word_indices.append(_safe_int(row.get("word_idx")))
            if include_words:
                words.append(row.get("word", ""))
    if not features:
        raise ValueError(f"No usable rows in {path}")
    return {
        "x": np.stack(features),
        "y": np.asarray(labels, dtype=str),
        "sample_ids": np.asarray(sample_ids, dtype=np.int64),
        "word_indices": np.asarray(word_indices, dtype=np.int64),
        "words": np.asarray(words, dtype=str) if include_words else np.empty(0, dtype="U1"),
    }


def build_feature_cache(data_dir, cache_dir, feature_column, label_column):
    build_start = time.perf_counter()
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "feature_column": feature_column, "label_column": label_column, "splits": {}}
    for split in ("train", "test"):
        source = data_dir / f"word_routes_{split}.csv"
        start = time.perf_counter()
        arrays = _read_split(source, feature_column, label_column, include_words=split == "test")
        parse_seconds = time.perf_counter() - start
        for key, array in arrays.items():
            np.save(cache_dir / f"{split}_{key}.npy", array, allow_pickle=False)
        manifest["splits"][split] = {
            "source": str(source.resolve()),
            "source_bytes": source.stat().st_size,
            "rows": len(arrays["y"]),
            "raw_feature_dim": arrays["x"].shape[1],
            "parse_seconds": parse_seconds,
            "cache_bytes": sum((cache_dir / f"{split}_{key}.npy").stat().st_size for key in arrays),
        }
        del arrays
    manifest["build_seconds"] = time.perf_counter() - build_start
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def load_feature_cache(
    cache_dir, split, prune_ration="no", layers_position="no", context_window=2,
    data_dir=None, feature_column=None, label_column=None,
):
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    if manifest["version"] != 1 or split not in manifest["splits"]:
        raise ValueError("Unsupported or incomplete feature cache")
    if feature_column is not None and manifest["feature_column"] != feature_column:
        raise ValueError("Feature column does not match the cache")
    if label_column is not None and manifest["label_column"] != label_column:
        raise ValueError("Label column does not match the cache")
    if data_dir is not None:
        source = Path(data_dir) / f"word_routes_{split}.csv"
        cached = manifest["splits"][split]
        if cached["source"] != str(source.resolve()) or cached["source_bytes"] != source.stat().st_size:
            raise ValueError(f"Source CSV does not match the {split} cache")
    arrays = {
        key: np.load(cache_dir / f"{split}_{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("x", "y", "sample_ids", "word_indices", "words")
    }
    x = arrays["x"]
    if prune_ration != "no":
        count = int(prune_ration) * 4
        if count < 0 or count >= x.shape[1]:
            raise ValueError("Invalid prune_ration for cached features")
        if count:
            if layers_position == "last":
                x = x[:, :-count]
            elif layers_position == "first":
                x = x[:, count:]
            else:
                raise ValueError("layers_position must be first or last")
    arrays["x"] = vectorized_context(
        x, arrays["sample_ids"], arrays["word_indices"], context_window
    )
    return arrays
