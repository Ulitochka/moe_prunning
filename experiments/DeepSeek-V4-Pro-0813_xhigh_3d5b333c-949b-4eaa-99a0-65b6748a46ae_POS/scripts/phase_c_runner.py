import ast
import csv
import json
import os
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "pos", "2026_03_15-07_54_0818173868_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_upos"
CONTEXT_WINDOW = 2
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24
TOP_K = 1

RF_KWARGS = dict(
    n_estimators=100, criterion="gini", max_depth=None,
    min_samples_split=2, min_samples_leaf=1, max_features="sqrt",
    class_weight="balanced", n_jobs=-1, random_state=42, verbose=0,
)


def parse_feature_vector(raw):
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in ast.literal_eval(raw)]


def load_csv(path):
    x, y, meta = [], [], []
    t0 = time.time()
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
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
    sample_ids, word_indices = [], []
    for s, w, _ in meta:
        sample_ids.append(int(s) if str(s).lstrip('-').isdigit() else -1)
        word_indices.append(int(w) if str(w).lstrip('-').isdigit() else -1)
    for i in range(num_rows):
        sid, wid = sample_ids[i], word_indices[i]
        for rel in range(-window, window + 1):
            j = i + rel
            if j < 0 or j >= num_rows:
                continue
            if sample_ids[j] != sid or word_indices[j] != wid + rel:
                continue
            block = rel + window
            cx[i, block * feat_dim:(block + 1) * feat_dim] = x[j]
    return cx


def layer_columns(layers):
    cols = []
    per_block = NUM_LAYERS * EXPERTS_PER_LAYER
    for block in range(2 * CONTEXT_WINDOW + 1):
        base = block * per_block
        for layer in layers:
            cols.append(base + layer * EXPERTS_PER_LAYER)  # top-1 expert of that layer
    return cols


def run(out_dir, X_train, X_test, y_train, y_test, layers):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    model = RandomForestClassifier(**RF_KWARGS)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    elapsed = time.time() - t0
    txt = classification_report(y_test, y_pred, digits=4, zero_division=0)
    js = classification_report(y_test, y_pred, digits=4, zero_division=0, output_dict=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, ensure_ascii=False, indent=2)
    acc = js["accuracy"]; mf1 = js["macro avg"]["f1-score"]; wf1 = js["weighted avg"]["f1-score"]
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"feature_dim": int(X_train.shape[1]), "layers": layers,
                   "elapsed_sec": round(elapsed, 1), "accuracy": acc,
                   "macro_f1": mf1, "weighted_f1": wf1}, f, indent=2)
    print(f"  -> {os.path.basename(out_dir)} acc={acc:.4f} macroF1={mf1:.4f} weightedF1={wf1:.4f} dim={X_train.shape[1]} layers={layers} ({elapsed:.1f}s)", flush=True)
    return acc, mf1, wf1


def main():
    print("Loading data once...", flush=True)
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)
    print("Building full context features...", flush=True)
    X_train_full = build_context(x_train, meta_train)
    X_test_full = build_context(x_test, meta_test)

    # C1: single-layer scan on top-1 features
    per_layer = []
    for layer in range(NUM_LAYERS):
        cols = layer_columns([layer])
        out_dir = os.path.join(BASE, "phase_c", "single_top1", f"layer_{layer:02d}")
        acc, mf1, wf1 = run(out_dir, X_train_full[:, cols], X_test_full[:, cols], y_train, y_test, [layer])
        per_layer.append((layer, acc, mf1, wf1))

    with open(os.path.join(BASE, "summaries", "phase_c_single_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "accuracy", "macro_f1", "weighted_f1"])
        for layer, acc, mf1, wf1 in per_layer:
            w.writerow([layer + 1, round(acc, 4), round(mf1, 4), round(wf1, 4)])

    # C3: cumulative top-k layers by individual accuracy
    ranked = sorted(per_layer, key=lambda r: -r[1])
    kset = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
    cum_rows = []
    for k in kset:
        layers = sorted([r[0] for r in ranked[:k]])
        cols = layer_columns(layers)
        out_dir = os.path.join(BASE, "phase_c", "cumulative_top1", f"top{k:02d}_layers")
        acc, mf1, wf1 = run(out_dir, X_train_full[:, cols], X_test_full[:, cols], y_train, y_test, layers)
        cum_rows.append((k, layers, acc, mf1, wf1))
        with open(os.path.join(BASE, "summaries", "phase_c_cumulative_summary.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["num_layers", "layers", "accuracy", "macro_f1", "weighted_f1"])
            for kk, ls, a, m, ww in cum_rows:
                w.writerow([kk, ",".join(str(l + 1) for l in ls), round(a, 4), round(m, 4), round(ww, 4)])

    print("Phase C finished.", flush=True)


if __name__ == "__main__":
    main()
