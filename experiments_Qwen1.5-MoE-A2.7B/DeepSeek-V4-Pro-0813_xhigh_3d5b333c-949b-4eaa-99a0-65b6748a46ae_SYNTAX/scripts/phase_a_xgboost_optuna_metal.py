import ast, csv, json, os, sys, time
from collections import Counter

# xgboost-metal (Apple GPU backend) lives outside the main venv to avoid
# clobbering upstream xgboost 3.4.1. Make it shadow the upstream package.
METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

FIT_SUBSAMPLE = 200_000
N_TRIALS = 20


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


def weighted_f1(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"]


def main():
    build = xgb.build_info()
    log("=== xgboost-metal backend ===")
    log(f"  version={xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} USE_METAL={build.get('USE_METAL')}")

    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

    le = LabelEncoder()
    y_all = le.fit_transform(np.concatenate([y_train, y_test]))
    y_train_enc = y_all[:len(y_train)]
    y_test_enc = y_all[len(y_train):]

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < 20 else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)
    log(f"train_90={len(tr_idx)} val={len(va_idx)}")

    log("=== Build top-1 window=1 ===")
    Xw_train = build_context(x_train, meta_train, window=1)
    Xw_test = build_context(x_test, meta_test, window=1)
    Xtr = slice_top1(Xw_train[tr_idx])
    Xva = slice_top1(Xw_train[va_idx])
    Xte = slice_top1(Xw_test)
    ytr = y_train_enc[tr_idx]
    yva = y_train_enc[va_idx]
    yte = y_test_enc
    log(f"feature dim={Xtr.shape[1]}")

    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
                                      stratify=np.array(["__rare__" if counts[c] < 20 else c for c in y_train[tr_idx]]))
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=FIT_SUBSAMPLE, replace=False)
    Xfit, yfit = Xtr[sub_idx], ytr[sub_idx]
    sw_fit = compute_sample_weight("balanced", yfit)
    log(f"optuna fit subsample={len(sub_idx)}")

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 400),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            tree_method="hist",
            device="metal",
            objective="multi:softprob",
            num_class=len(le.classes_),
            eval_metric="mlogloss",
            early_stopping_rounds=20,
            n_jobs=-1,
            random_state=42,
            verbosity=0,
        )
        model = xgb.XGBClassifier(**params)
        model.fit(Xfit, yfit, sample_weight=sw_fit, eval_set=[(Xva, yva)], verbose=False)
        yp = model.predict(Xva)
        _, _, wf = weighted_f1(yva, yp)
        return wf

    log(f"=== Optuna search for xgboost-metal ({N_TRIALS} trials) ===")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best = study.best_params
    log(f"best params: {best}")
    log(f"best val weightedF1: {study.best_value:.4f}")

    out_dir = os.path.join(BASE, "phase_a", "xgboost_optuna_metal")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump({"best_params": best, "best_val_weighted_f1": study.best_value,
                   "n_trials": N_TRIALS, "fit_subsample": FIT_SUBSAMPLE,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)

    log("=== Retrain best xgboost-metal on full train -> test ===")
    t0 = time.time()
    final_params = {k: v for k, v in best.items() if k != "n_estimators"}
    final_params.update(dict(tree_method="hist", device="metal", objective="multi:softprob",
                             num_class=len(le.classes_), n_jobs=-1, random_state=42, verbosity=0))
    model = xgb.XGBClassifier(n_estimators=best["n_estimators"], **final_params)
    sw_full = compute_sample_weight("balanced", y_train_enc)
    model.fit(slice_top1(Xw_train), y_train_enc, sample_weight=sw_full, verbose=False)
    yp = model.predict(Xte)
    elapsed = time.time() - t0
    acc, mf, wf = weighted_f1(yte, yp)
    d = classification_report(yte, yp, digits=4, zero_division=0, output_dict=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(yte, yp, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"variant": "xgboost_optuna_metal_top1_w1", "feature_dim": int(Xte.shape[1]),
                   "elapsed_sec": round(elapsed, 1), "accuracy": acc, "macro_f1": mf,
                   "weighted_f1": wf, "best_params": best,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    log(f"xgboost-metal champion test acc={acc:.4f} macroF1={mf:.4f} weightedF1={wf:.4f} ({elapsed:.1f}s)")
    log("xgboost-metal Optuna done.")


if __name__ == "__main__":
    main()
