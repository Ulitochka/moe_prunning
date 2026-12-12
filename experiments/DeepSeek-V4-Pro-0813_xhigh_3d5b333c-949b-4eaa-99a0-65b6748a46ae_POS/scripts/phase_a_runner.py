import ast
import csv
import json
import os
import time
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# ---- paths ----
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "pos", "2026_03_15-07_54_0818173868_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")

FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_upos"
CONTEXT_WINDOW = 2
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

# ---- fixed RF hyperparameters (same as baseline POS RF) ----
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


def parse_feature_vector(raw):
    if isinstance(raw, list):
        return [float(x) for x in raw]
    parsed = ast.literal_eval(raw)
    return [float(x) for x in parsed]


def load_csv(path):
    x = []
    y = []
    meta = []
    t0 = time.time()
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_f = row.get(FEATURE_COL)
            raw_l = row.get(LABEL_COL)
            if raw_f in (None, "") or raw_l in (None, ""):
                continue
            x.append(parse_feature_vector(raw_f))
            y.append(str(raw_l))
            meta.append((row.get("sample_id", ""), row.get("word_idx", ""), row.get("word", "")))
    print(f"  loaded {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s", flush=True)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta


def build_context(x, meta, window=CONTEXT_WINDOW):
    num_rows, feat_dim = x.shape
    out_dim = (2 * window + 1) * feat_dim
    cx = np.zeros((num_rows, out_dim), dtype=np.float32)
    sample_ids = []
    word_indices = []
    for s, w, _ in meta:
        try:
            sample_ids.append(int(s))
        except (TypeError, ValueError):
            sample_ids.append(-1)
        try:
            word_indices.append(int(w))
        except (TypeError, ValueError):
            word_indices.append(-1)
    for i in range(num_rows):
        sid = sample_ids[i]
        wid = word_indices[i]
        for rel in range(-window, window + 1):
            j = i + rel
            if j < 0 or j >= num_rows:
                continue
            if sample_ids[j] != sid or word_indices[j] != wid + rel:
                continue
            block = rel + window
            cx[i, block * feat_dim:(block + 1) * feat_dim] = x[j]
    return cx


def save_report(out_dir, y_test, y_pred, feature_dim, elapsed):
    os.makedirs(out_dir, exist_ok=True)
    report_text = classification_report(y_test, y_pred, digits=4, zero_division=0)
    report_json = classification_report(y_test, y_pred, digits=4, zero_division=0, output_dict=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)
    acc = report_json["accuracy"]
    macro_f1 = report_json["macro avg"]["f1-score"]
    weighted_f1 = report_json["weighted avg"]["f1-score"]
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"feature_dim": int(feature_dim), "elapsed_sec": round(elapsed, 1),
                   "accuracy": acc, "macro_f1": macro_f1, "weighted_f1": weighted_f1}, f, indent=2)
    print(f"  -> acc={acc:.4f} macroF1={macro_f1:.4f} weightedF1={weighted_f1:.4f} dim={feature_dim} ({elapsed:.1f}s)", flush=True)
    return acc, macro_f1, weighted_f1


def main():
    print("Loading train/test once...", flush=True)
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)
    print(f"train {x_train.shape}, test {x_test.shape}", flush=True)

    print("Building context features (window=2, full 96-dim)...", flush=True)
    t0 = time.time()
    X_train_full = build_context(x_train, meta_train)
    X_test_full = build_context(x_test, meta_test)
    print(f"  context done in {time.time()-t0:.1f}s; train {X_train_full.shape}", flush=True)

    summary_rows = []

    # A0 baseline: full 480 features
    t0 = time.time()
    model = RandomForestClassifier(**RF_KWARGS)
    model.fit(X_train_full, y_train)
    y_pred = model.predict(X_test_full)
    out_dir = os.path.join(BASE, "phase_a", "baseline")
    acc, mf1, wf1 = save_report(out_dir, y_test, y_pred, X_train_full.shape[1], time.time() - t0)
    summary_rows.append(("baseline", "no", "all", X_train_full.shape[1], acc, mf1, wf1))

    # A1 single-layer scan: keep only one routed layer (4 experts x 5 context = 20 features)
    for layer in range(NUM_LAYERS):
        cols = []
        for block in range(2 * CONTEXT_WINDOW + 1):
            base = block * (NUM_LAYERS * EXPERTS_PER_LAYER)
            start = base + layer * EXPERTS_PER_LAYER
            cols.extend(range(start, start + EXPERTS_PER_LAYER))
        X_train = X_train_full[:, cols]
        X_test = X_test_full[:, cols]
        t0 = time.time()
        model = RandomForestClassifier(**RF_KWARGS)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        out_dir = os.path.join(BASE, "phase_a", "layer_only", f"layer_{layer:02d}")
        acc, mf1, wf1 = save_report(out_dir, y_test, y_pred, X_train.shape[1], time.time() - t0)
        summary_rows.append((f"layer_{layer:02d}", "single_layer", layer + 1, X_train.shape[1], acc, mf1, wf1))
        # incremental summary
        with open(os.path.join(BASE, "summaries", "phase_a_summary.csv"), "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["run", "variant", "layer", "feature_dim", "accuracy", "macro_f1", "weighted_f1"])
            for r in summary_rows:
                wcsv.writerow([r[0], r[1], r[2], r[3], round(r[4], 4), round(r[5], 4), round(r[6], 4)])

    print("Phase A finished.", flush=True)


if __name__ == "__main__":
    main()
