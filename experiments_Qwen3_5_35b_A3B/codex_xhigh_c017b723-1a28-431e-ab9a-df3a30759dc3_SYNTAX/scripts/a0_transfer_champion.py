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
TEST_CSV = f"{DATA_DIR}/word_routes_test.csv"

FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 8
NUM_LAYERS = 40
WINDOW = 2
BASE_DIM = EXPERTS_PER_LAYER * NUM_LAYERS
FULL_DIM = (2 * WINDOW + 1) * BASE_DIM
TOP_N = 120
FIT_SUBSAMPLE = 200_000
RARE_THRESHOLD = 20

# Champion hyperparameters from Qwen1.5-MoE-A2.7B syntax experiments.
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


def load_csv(path, nrows=None):
    x, y, meta = [], [], []
    t0 = time.time()
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if nrows is not None and i >= nrows:
                break
            rf, rl = row.get(FEATURE_COL), row.get(LABEL_COL)
            if rf in (None, "") or rl in (None, ""):
                continue
            x.append(parse_feature_vector(rf))
            y.append(str(rl))
            meta.append((row.get("sample_id", ""), row.get("word_idx", ""), row.get("word", "")))
    log(f"  loaded {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta


def _int_arr(meta, pos, default=-1):
    out = []
    for row in meta:
        val = row[pos]
        try:
            out.append(int(val))
        except (TypeError, ValueError):
            out.append(default)
    return np.asarray(out, dtype=np.int64)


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
    return model, yp, d, elapsed, acc, mf, wf


def save_run(subdir, d, y_true, y_pred, extra):
    path = os.path.join(OUT_DIR, "phase_a", subdir)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        CHAMPION_PARAMS["n_estimators"] = 5

    build = xgb.build_info()
    log(f"=== xgboost {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    nrows = 30_000 if args.smoke else None
    log("=== Load syntax train ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV, nrows=nrows)

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    num_class = len(le.classes_)
    log(f"rows={len(y_train)} classes={num_class}")

    sids = _int_arr(meta_train, 0)
    wids = _int_arr(meta_train, 1)

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < RARE_THRESHOLD else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)
    log(f"train_90={len(tr_idx)} val={len(va_idx)}")

    if args.smoke:
        fit_idx = np.sort(np.random.default_rng(42).choice(tr_idx, size=min(10_000, len(tr_idx)), replace=False))
    else:
        sub_idx, _ = train_test_split(
            np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
            stratify=np.array(["__rare__" if counts[y_train[i]] < RARE_THRESHOLD else y_train[i] for i in tr_idx]))
        fit_idx = np.sort(tr_idx[sub_idx])

    yfit = y_train_enc[fit_idx]
    yva = y_train_enc[va_idx]

    # Make sure every class is present in the fit set (XGBoost requires
    # the full 0..num_class-1 label range when num_class is specified).
    present = set(yfit.tolist())
    for c in range(num_class):
        if c in present:
            continue
        candidates = [i for i in np.where(y_train_enc == c)[0] if i not in set(fit_idx.tolist())]
        if not candidates:
            continue
        pick = candidates[0]
        fit_idx = np.append(fit_idx, pick)
        va_idx = np.setdiff1d(va_idx, [pick])
        present.add(c)
    fit_idx = np.unique(fit_idx)
    yfit = y_train_enc[fit_idx]
    yva = y_train_enc[va_idx]
    log(f"fit_subsample={len(fit_idx)} val={len(va_idx)} (all classes ensured)")

    log("=== Build full 1600 context (top-8 x window +-2) ===")
    Xfull_fit = build_context_for_rows(x_train, sids, wids, fit_idx)
    Xfull_va = build_context_for_rows(x_train, sids, wids, va_idx)
    log(f"full dim={Xfull_fit.shape[1]} fit={Xfull_fit.shape} val={Xfull_va.shape}")

    log("=== Fit full 1600 for importance ===")
    model, yp, d, elapsed, acc, mf, wf = fit_eval(Xfull_fit, yfit, Xfull_va, yva, num_class)
    save_run("full1600", d, yva, yp, {
        "phase": "A0", "variant": "full1600", "feature_dim": int(Xfull_fit.shape[1]),
        "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
        "elapsed_sec": round(elapsed, 1), "fit_subsample": len(fit_idx),
        "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
    })
    log(f"  full1600 val acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")

    try:
        score = model.get_booster().get_score(importance_type="gain")
    except Exception:
        score = model.get_booster().get_score(importance_type="weight")
    gains = np.zeros(Xfull_fit.shape[1], dtype=np.float64)
    for key, val in score.items():
        if key.startswith("f"):
            gains[int(key[1:])] = float(val)
    order = np.argsort(-gains)
    sel = order[:TOP_N]
    with open(os.path.join(OUT_DIR, "phase_a", "feature_importance_order.json"), "w", encoding="utf-8") as f:
        json.dump({"gain": gains.tolist(), "order_by_gain_desc": [int(x) for x in order]}, f, ensure_ascii=False, indent=2)
    log(f"  top-20 features: {sel[:20].tolist()}")

    log(f"=== Fit top-{TOP_N} by gain ===")
    model2, yp2, d2, e2, acc2, mf2, wf2 = fit_eval(
        Xfull_fit[:, sel], yfit, Xfull_va[:, sel], yva, num_class)
    save_run(f"top{TOP_N}_by_gain", d2, yva, yp2, {
        "phase": "A0", "variant": f"top{TOP_N}_by_gain", "feature_dim": int(TOP_N),
        "val_accuracy": acc2, "val_macro_f1": mf2, "val_weighted_f1": wf2,
        "elapsed_sec": round(e2, 1), "fit_subsample": len(fit_idx),
        "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
    })
    log(f"  top{TOP_N} val acc={acc2:.4f} macro={mf2:.4f} weighted={wf2:.4f} ({e2:.1f}s)")

    summary = {
        "phase": "A0",
        "data": DATA_DIR,
        "full1600": {"val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf},
        f"top{TOP_N}_by_gain": {"val_accuracy": acc2, "val_macro_f1": mf2, "val_weighted_f1": wf2},
        "selected_feature_indices": [int(x) for x in sel],
        "backend": build.get("BACKEND"),
        "metal_device": build.get("METAL_DEVICE"),
        "xgboost_version": xgb.__version__,
        "champion_params": CHAMPION_PARAMS,
    }
    with open(os.path.join(OUT_DIR, "phase_a", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    log("A0 done.")


if __name__ == "__main__":
    main()
