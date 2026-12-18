import json
import os
import time

import numpy as np
import pandas as pd

REPO = "/Users/mikhail_d/projects/moe_prunning"
DATA_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/pos_upos/2026_12_16-04_04_5528e3bbd3_Qwen_Qwen3.5-35B-A3B"
OUT_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/codex_xhigh_c017b723-1a28-431e-ab9a-df3a30759dc3_POS"
TRAIN_CSV = f"{DATA_DIR}/word_routes_train.csv"
TEST_CSV = f"{DATA_DIR}/word_routes_test.csv"
CACHE_DIR = "/private/tmp/moe_qwen35_pos_cache"

FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_upos"
EXPERTS_PER_LAYER = 8
NUM_LAYERS = 40
WINDOW = 2
BASE_DIM = EXPERTS_PER_LAYER * NUM_LAYERS
FULL_DIM = (2 * WINDOW + 1) * BASE_DIM

TRAIN_ROWS = 1_204_544
TEST_ROWS = 157_706

RF_KWARGS = dict(
    n_estimators=100,
    criterion="gini",
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
    verbose=0,
)


def log(msg):
    print(msg, flush=True)


def parse_feature_vector(raw):
    if isinstance(raw, list):
        return np.asarray(raw, dtype=np.float32)
    return np.asarray(json.loads(raw), dtype=np.float32)


def _parse_csv(path, expected_rows):
    t0 = time.time()
    dtype = {
        "sample_id": "int64",
        "word_idx": "int64",
        "word": "str",
        "topk_expert_ids": "str",
        LABEL_COL: "str",
    }
    chunks = []
    reader = pd.read_csv(path, dtype=dtype, chunksize=200_000, usecols=["sample_id", "word_idx", "topk_expert_ids", LABEL_COL])
    for chunk in reader:
        chunk = chunk.dropna(subset=["topk_expert_ids", LABEL_COL])
        vecs = np.vstack(chunk["topk_expert_ids"].map(parse_feature_vector).to_numpy())
        chunk_x = vecs.astype(np.float32)
        chunk_y = chunk[LABEL_COL].to_numpy(dtype=str)
        chunk_sid = chunk["sample_id"].to_numpy(dtype=np.int64)
        chunk_wid = chunk["word_idx"].to_numpy(dtype=np.int64)
        chunks.append((chunk_x, chunk_y, chunk_sid, chunk_wid))
        del vecs, chunk
    x = np.concatenate([c[0] for c in chunks], axis=0)
    y = np.concatenate([c[1] for c in chunks], axis=0)
    sids = np.concatenate([c[2] for c in chunks], axis=0)
    wids = np.concatenate([c[3] for c in chunks], axis=0)
    log(f"parsed {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s")
    if expected_rows and len(x) != expected_rows:
        log(f"WARNING: expected {expected_rows} rows, got {len(x)}")
    return x, y, sids, wids


def _load_cached(prefix, force_reload):
    os.makedirs(CACHE_DIR, exist_ok=True)
    paths = [f"{CACHE_DIR}/{prefix}_{name}.npy" for name in ("x", "y", "sids", "wids")]
    if (not force_reload) and all(os.path.exists(p) for p in paths):
        t0 = time.time()
        x = np.load(paths[0])
        y = np.load(paths[1])
        sids = np.load(paths[2])
        wids = np.load(paths[3])
        log(f"loaded {prefix} cache in {time.time()-t0:.1f}s ({len(x)} rows)")
        return x, y, sids, wids
    if prefix == "train":
        src, expected = TRAIN_CSV, TRAIN_ROWS
    else:
        src, expected = TEST_CSV, TEST_ROWS
    x, y, sids, wids = _parse_csv(src, expected)
    for path, arr in zip(paths, (x, y, sids, wids)):
        np.save(path, arr)
    log(f"{prefix} cache written")
    return x, y, sids, wids


def load_train(force_reload=False):
    return _load_cached("train", force_reload)


def load_test(force_reload=False):
    return _load_cached("test", force_reload)


def build_context_for_rows(x, sids, wids, rows, window=WINDOW):
    fd = x.shape[1]
    out = np.zeros((len(rows), (2 * window + 1) * fd), dtype=np.float32)
    for k, i in enumerate(rows):
        si, wi = sids[i], wids[i]
        for rel in range(-window, window + 1):
            j = i + rel
            if j < 0 or j >= len(sids):
                continue
            if sids[j] != si or wids[j] != wi + rel:
                continue
            block = rel + window
            out[k, block * fd:(block + 1) * fd] = x[j]
    return out


def build_context(x, sids, wids, window=WINDOW):
    return build_context_for_rows(x, sids, wids, np.arange(len(x)), window=window)


def topk_columns(top_k):
    return np.asarray(
        [layer * EXPERTS_PER_LAYER + j for layer in range(NUM_LAYERS) for j in range(top_k)],
        dtype=np.int64,
    )


def layer_expert_columns(layer, top_k=EXPERTS_PER_LAYER):
    start = layer * EXPERTS_PER_LAYER
    return np.arange(start, start + top_k, dtype=np.int64)
