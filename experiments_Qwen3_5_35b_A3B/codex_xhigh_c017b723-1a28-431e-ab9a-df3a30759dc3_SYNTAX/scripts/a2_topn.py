import argparse, ast, csv, json, os, sys, time
from collections import Counter

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

REPO = "/Users/mikhail_d/projects/moe_prunning"
DATA_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/syntax/2026_12_16-04_04_5528e3bbd3_Qwen_Qwen3.5-35B-A3B"
OUT_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/codex_xhigh_c017b723-1a28-431e-ab9a-df3a30759dc3_SYNTAX"
TRAIN_CSV = f"{DATA_DIR}/word_routes_train.csv"

FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 8
NUM_LAYERS = 40
WINDOW = 2
BASE_DIM = EXPERTS_PER_LAYER * NUM_LAYERS
FIT_SUBSAMPLE = 200_000
RARE_THRESHOLD = 20
TOPNS = [80, 120, 160, 200, 240]

CHAMPION_PARAMS = dict(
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
            x.append(parse_feature_vector(rf))
            y.append(str(rl))
            meta.append((row.get("sample_id", ""), row.get("word_idx", ""), row.get("word", "")))
    log(f"loaded {len(x)} rows in {time.time()-t0:.1f}s")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta


def int_arr(meta, pos, default=-1):
    return np.asarray([int(r[pos]) if str(r[pos]).lstrip('-').isdigit() else default for r in meta], dtype=np.int64)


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


def metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"], d


def make_model(num_class):
    params = dict(CHAMPION_PARAMS)
    params.update(dict(
        tree_method="hist",
        device=os.environ.get("XGB_DEVICE", "metal"),
        objective="multi:softprob",
        num_class=num_class,
        n_jobs=-1,
        random_state=42,
        verbosity=0,
    ))
    return xgb.XGBClassifier(**params)


def fit_eval(Xfit, yfit, Xva, yva, num_class):
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    model = make_model(num_class)
    model.fit(Xfit, yfit, sample_weight=sw, verbose=False)
    yp = model.predict(Xva)
    elapsed = time.time() - t0
    acc, mf, wf, d = metrics(yva, yp)
    return yp, d, elapsed, acc, mf, wf


def save_run(subdir, d, y_true, y_pred, extra):
    path = os.path.join(OUT_DIR, "phase_a", subdir)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def main():
    build = xgb.build_info()
    log(f"=== xgboost {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    num_class = len(le.classes_)
    sids = int_arr(meta_train, 0)
    wids = int_arr(meta_train, 1)

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < RARE_THRESHOLD else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)

    sub_idx, _ = train_test_split(
        np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
        stratify=np.array(["__rare__" if counts[y_train[i]] < RARE_THRESHOLD else y_train[i] for i in tr_idx]))
    fit_idx = np.sort(tr_idx[sub_idx])

    present = set(y_train_enc[fit_idx].tolist())
    for c in range(num_class):
        if c in present:
            continue
        cand = [i for i in np.where(y_train_enc == c)[0] if i not in set(fit_idx.tolist())]
        if not cand:
            continue
        fit_idx = np.append(fit_idx, cand[0])
        va_idx = np.setdiff1d(va_idx, [cand[0]])
        present.add(c)
    fit_idx = np.unique(fit_idx)
    yfit = y_train_enc[fit_idx]
    yva = y_train_enc[va_idx]
    log(f"fit={len(fit_idx)} val={len(va_idx)} classes={num_class}")

    log("build full 1600 context")
    Xfull_fit = build_context_for_rows(x_train, sids, wids, fit_idx)
    Xfull_va = build_context_for_rows(x_train, sids, wids, va_idx)
    log(f"full dim={Xfull_fit.shape[1]}")

    with open(os.path.join(OUT_DIR, "phase_a", "feature_importance_order.json"), "r", encoding="utf-8") as f:
        imp = json.load(f)
    order = np.asarray(imp["order_by_gain_desc"], dtype=np.int64)

    rows = []
    for n in TOPNS:
        sel = order[:n]
        log(f"=== top-{n} by gain ===")
        yp, d, e, acc, mf, wf = fit_eval(Xfull_fit[:, sel], yfit, Xfull_va[:, sel], yva, num_class)
        save_run(f"top{n}_by_gain", d, yva, yp, {
            "phase": "A2", "variant": f"top{n}_by_gain", "feature_dim": int(n),
            "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
            "elapsed_sec": round(e, 1), "fit_subsample": len(fit_idx),
            "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
        })
        rows.append({"top_n": n, "feature_dim": int(n), "val_accuracy": acc,
                     "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(e, 1)})
        log(f"top-{n}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({e:.1f}s)")

    with open(os.path.join(OUT_DIR, "phase_a", "a2_topn_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["top_n", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    best = max(rows, key=lambda r: (r["val_weighted_f1"], r["val_accuracy"]))
    with open(os.path.join(OUT_DIR, "phase_a", "a2_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": "A2", "best": best, "all": rows,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    log(f"best: top-{best['top_n']} weighted={best['val_weighted_f1']:.4f}")
    log("A2 done.")


if __name__ == "__main__":
    main()
