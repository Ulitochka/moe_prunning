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
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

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


def build_context(x, meta, window=2):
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
            cx[i, (rel + window) * feat_dim:(rel + window + 1) * feat_dim] = x[j]
    return cx


def parse_layer_sets():
    sets = {}
    with open(os.path.join(BASE, "summaries", "phase_c_cumulative_summary.csv")) as f:
        for row in csv.DictReader(f):
            k = int(row["num_layers"])
            layers = [int(v) - 1 for v in row["layers"].split(",")]
            sets[k] = layers
    return sets


def run(name, X_train, X_test, y_train, y_test, desc):
    out_dir = os.path.join(BASE, "phase_g", name)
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
        json.dump({"variant": desc, "feature_dim": int(X_train.shape[1]),
                   "elapsed_sec": round(elapsed, 1), "accuracy": acc,
                   "macro_f1": mf1, "weighted_f1": wf1}, f, indent=2)
    print(f"  -> {name} acc={acc:.4f} macroF1={mf1:.4f} weightedF1={wf1:.4f} dim={X_train.shape[1]} ({elapsed:.1f}s)", flush=True)
    return acc, mf1, wf1


def main():
    print("Loading data once...", flush=True)
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)
    # top-1 slice
    top1 = [l * EXPERTS_PER_LAYER for l in range(NUM_LAYERS)]
    x_train = x_train[:, top1]
    x_test = x_test[:, top1]
    print("Building context window=2 on top-1...", flush=True)
    X_train_5 = build_context(x_train, meta_train, window=2)
    X_test_5 = build_context(x_test, meta_test, window=2)

    layer_sets = parse_layer_sets()
    variants = {
        "w1": [1, 2, 3],          # window1 symmetric
        "l0r2": [2, 3, 4],        # left0 right2
    }
    summary = []
    for k, layers in layer_sets.items():
        for vname, blocks in variants.items():
            cols = []
            for b in blocks:
                base = b * NUM_LAYERS
                cols.extend([base + l for l in layers])
            name = f"w1" if vname == "w1" else "l0r2"
            dirname = f"{name}_top{k:02d}"
            desc = f"top{k} layers, {'window1' if vname=='w1' else 'left0_right2'}"
            acc, mf1, wf1 = run(dirname, X_train_5[:, cols], X_test_5[:, cols], y_train, y_test, desc)
            summary.append((dirname, desc, X_train_5[:, cols].shape[1], acc, mf1, wf1))

    with open(os.path.join(BASE, "summaries", "phase_g_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "description", "feature_dim", "accuracy", "macro_f1", "weighted_f1"])
        for r in summary:
            w.writerow([r[0], r[1], r[2], round(r[3], 4), round(r[4], 4), round(r[5], 4)])
    print("Phase G finished.", flush=True)


if __name__ == "__main__":
    main()
