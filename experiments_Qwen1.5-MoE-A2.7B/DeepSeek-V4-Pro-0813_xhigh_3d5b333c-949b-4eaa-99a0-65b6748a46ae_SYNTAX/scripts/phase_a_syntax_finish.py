import ast, csv, json, os, time
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

RF_KWARGS = dict(n_estimators=100, criterion="gini", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features="sqrt",
                 class_weight="balanced", n_jobs=-1, random_state=42, verbose=0)


def log(msg):
    print(msg, flush=True)


def parse_feature_vector(raw):
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in ast.literal_eval(raw)]


def load_csv(path):
    x, y, meta = [], [], []
    t0 = time.time()
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rf, rl = row.get(FEATURE_COL), row.get(LABEL_COL)
            if rf in (None, "") or rl in (None, ""):
                continue
            x.append(parse_feature_vector(rf)); y.append(str(rl))
            meta.append((row.get("sample_id", ""), row.get("word_idx", ""), row.get("word", "")))
    log(f"  loaded {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta


def build_context(x, meta, window=1):
    nr, fd = x.shape
    out = np.zeros((nr, (2*window+1)*fd), dtype=np.float32)
    sids = [int(s) if str(s).lstrip('-').isdigit() else -1 for s, _, _ in meta]
    wids = [int(w) if str(w).lstrip('-').isdigit() else -1 for _, w, _ in meta]
    for i in range(nr):
        for rel in range(-window, window+1):
            j = i + rel
            if j < 0 or j >= nr:
                continue
            if sids[j] != sids[i] or wids[j] != wids[i] + rel:
                continue
            b = rel + window
            out[i, b*fd:(b+1)*fd] = x[j]
    return out


def slice_top1(Xw):
    cols = [l * EXPERTS_PER_LAYER for l in range(NUM_LAYERS)]
    per_block = NUM_LAYERS * EXPERTS_PER_LAYER
    blocks = Xw.shape[1] // per_block
    return np.concatenate([Xw[:, b*per_block + np.array(cols)] for b in range(blocks)], axis=1)


def metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return {"accuracy": d["accuracy"], "macro_f1": d["macro avg"]["f1-score"],
            "weighted_f1": d["weighted avg"]["f1-score"]}, d


def save_run(name, rd, y_true, y_pred, elapsed, extra):
    out_dir = os.path.join(BASE, "phase_a", name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(rd, f, ensure_ascii=False, indent=2)
    meta = {"variant": name, "elapsed_sec": round(elapsed, 1)}
    meta.update(extra)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < 20 else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)
    log(f"val split: train={len(tr_idx)} val={len(va_idx)}")

    log("=== Build top-1 window=1 ===")
    Xw_train = build_context(x_train, meta_train, window=1)
    Xw_test = build_context(x_test, meta_test, window=1)
    Xtr = slice_top1(Xw_train[tr_idx])
    Xva = slice_top1(Xw_train[va_idx])
    log(f"features dim={Xtr.shape[1]}")

    # LogReg saga
    log("=== LogReg saga (subsample 250k) ===")
    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=250000, random_state=42,
                                      stratify=y_train[tr_idx])
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=250000, replace=False)
    t0 = time.time()
    lr = LogisticRegression(solver="saga", max_iter=100, class_weight="balanced", n_jobs=-1, random_state=42)
    lr.fit(Xtr[sub_idx], y_train[tr_idx][sub_idx])
    yp = lr.predict(Xva)
    elapsed = time.time() - t0
    lr_val, lr_rd = metrics(y_train[va_idx], yp)
    save_run("model_grid/logreg_saga_250k", lr_rd, y_train[va_idx], yp, elapsed, {"feature_dim": int(Xtr.shape[1]), "train_rows": 250000})
    log(f"  logreg val acc={lr_val['accuracy']:.4f} macroF1={lr_val['macro_f1']:.4f} weightedF1={lr_val['weighted_f1']:.4f} ({elapsed:.1f}s)")

    # champion: rf_leaf2 (best RF from grid) on full train -> test
    log("=== Champion RF min_samples_leaf=2 on full train -> test ===")
    t0 = time.time()
    rf = RandomForestClassifier(**{**RF_KWARGS, "min_samples_leaf": 2})
    rf.fit(slice_top1(Xw_train), y_train)
    Xte = slice_top1(Xw_test)
    yp = rf.predict(Xte)
    elapsed = time.time() - t0
    r, rd = metrics(y_test, yp)
    save_run("champion", rd, y_test, yp, elapsed, {"feature_dim": int(Xte.shape[1]), "model": "rf_min_samples_leaf_2", "spec": "top1_w1"})
    log(f"  champion rf_leaf2 test acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} weightedF1={r['weighted_f1']:.4f} ({elapsed:.1f}s)")

    with open(os.path.join(BASE, "summaries", "phase_a_finish_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "feature_dim", "accuracy", "macro_f1", "weighted_f1", "elapsed_sec"])
        w.writerow(["logreg_saga_250k_val", int(Xtr.shape[1]), round(lr_val['accuracy'],4), round(lr_val['macro_f1'],4), round(lr_val['weighted_f1'],4), round(elapsed,1)])
        w.writerow(["champion_rf_leaf2_test", int(Xte.shape[1]), round(r['accuracy'],4), round(r['macro_f1'],4), round(r['weighted_f1'],4), round(elapsed,1)])
    log("Finish done.")


if __name__ == "__main__":
    main()
