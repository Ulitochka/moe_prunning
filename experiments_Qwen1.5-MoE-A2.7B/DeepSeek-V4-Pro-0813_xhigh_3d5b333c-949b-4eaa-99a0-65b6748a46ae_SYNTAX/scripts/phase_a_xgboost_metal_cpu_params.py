import ast, csv, json, os, sys, time
from collections import Counter

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

# Exact CPU A6 champion params
CPU_PARAMS = dict(
    n_estimators=362,
    learning_rate=0.12895996591928752,
    max_depth=12,
    min_child_weight=14,
    subsample=0.9975999943243773,
    colsample_bytree=0.6197760004937094,
    reg_lambda=0.0015029519357500516,
    reg_alpha=0.16976903458606804,
)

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
    cols = np.array([l * EXPERTS_PER_LAYER for l in range(NUM_LAYERS)])
    per_block = NUM_LAYERS * EXPERTS_PER_LAYER
    blocks = Xw.shape[1] // per_block
    return np.concatenate([Xw[:, b*per_block + cols] for b in range(blocks)], axis=1)

def main():
    build = xgb.build_info()
    log(f"=== xgboost-metal {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

    le = LabelEncoder()
    y_all = le.fit_transform(np.concatenate([y_train, y_test]))
    y_train_enc = y_all[:len(y_train)]
    y_test_enc = y_all[len(y_train):]

    log("=== Build top-1 window=1 ===")
    Xtr = slice_top1(build_context(x_train, meta_train, window=1))
    Xte = slice_top1(build_context(x_test, meta_test, window=1))
    log(f"feature dim={Xtr.shape[1]}")

    params = dict(CPU_PARAMS)
    params.update(dict(tree_method="hist", device="metal", objective="multi:softprob",
                       num_class=len(le.classes_), n_jobs=-1, random_state=42, verbosity=0))

    log("=== Fit full train (CPU A6 params, Metal backend) -> predict test ===")
    t0 = time.time()
    model = xgb.XGBClassifier(**params)
    sw_full = compute_sample_weight("balanced", y_train_enc)
    model.fit(Xtr, y_train_enc, sample_weight=sw_full, verbose=False)
    fit_t = time.time() - t0
    t0 = time.time()
    yp = model.predict(Xte)
    pred_t = time.time() - t0
    elapsed = fit_t + pred_t

    d = classification_report(y_test_enc, yp, digits=4, zero_division=0, output_dict=True)
    acc, mf, wf = d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"]

    out_dir = os.path.join(BASE, "phase_a", "xgboost_metal_cpu_params")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_test_enc, yp, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"variant": "xgboost_metal_cpu_params_top1_w1", "feature_dim": int(Xte.shape[1]),
                   "fit_sec": round(fit_t, 1), "predict_sec": round(pred_t, 1),
                   "elapsed_sec": round(elapsed, 1), "accuracy": acc, "macro_f1": mf,
                   "weighted_f1": wf, "params": CPU_PARAMS,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)

    log(f"fit={fit_t:.1f}s predict={pred_t:.1f}s elapsed={elapsed:.1f}s")
    log(f"test acc={acc:.4f} macroF1={mf:.4f} weightedF1={wf:.4f}")
    log("done.")

if __name__ == "__main__":
    main()
