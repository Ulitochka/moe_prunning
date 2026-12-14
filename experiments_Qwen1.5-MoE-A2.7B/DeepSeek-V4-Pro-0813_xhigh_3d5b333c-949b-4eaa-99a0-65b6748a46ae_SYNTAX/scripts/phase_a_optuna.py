import ast, csv, json, os, time
from collections import Counter

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

FIT_SUBSAMPLE = 300000
N_TRIALS = 30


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
    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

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
    ytr = y_train[tr_idx]
    yva = y_train[va_idx]
    log(f"feature dim={Xtr.shape[1]}")

    # stratified subsample for trial fits
    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
                                      stratify=np.array(["__rare__" if counts[c] < 20 else c for c in ytr]))
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=FIT_SUBSAMPLE, replace=False)
    Xfit, yfit = Xtr[sub_idx], ytr[sub_idx]
    log(f"optuna fit subsample={len(sub_idx)}")

    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", 50, 400)
        max_depth = trial.suggest_categorical("max_depth", [None, 8, 16, 24, 32, 48, 64])
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 10)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
        max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5])
        rf = RandomForestClassifier(
            n_estimators=n_estimators, criterion="gini", max_depth=max_depth,
            min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
            max_features=max_features, class_weight="balanced", n_jobs=-1, random_state=42,
        )
        rf.fit(Xfit, yfit)
        yp = rf.predict(Xva)
        _, _, wf = weighted_f1(yva, yp)
        return wf

    log(f"=== Optuna search ({N_TRIALS} trials) ===")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best = study.best_params
    log(f"best params: {best}")
    log(f"best val weightedF1: {study.best_value:.4f}")

    out_dir = os.path.join(BASE, "phase_a", "optuna")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "best_params.json"), "w", encoding="utf-8") as f:
        json.dump({"best_params": best, "best_val_weighted_f1": study.best_value,
                   "n_trials": N_TRIALS, "fit_subsample": FIT_SUBSAMPLE}, f, ensure_ascii=False, indent=2)

    # final: best params on full train -> test
    log("=== Retrain best params on full train -> test ===")
    t0 = time.time()
    rf = RandomForestClassifier(**best, criterion="gini", class_weight="balanced", n_jobs=-1, random_state=42)
    rf.fit(slice_top1(Xw_train), y_train)
    yp = rf.predict(Xte)
    elapsed = time.time() - t0
    acc, mf, wf = weighted_f1(y_test, yp)
    d = classification_report(y_test, yp, digits=4, zero_division=0, output_dict=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, yp, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"variant": "optuna_best_rf_top1_w1", "feature_dim": int(Xte.shape[1]),
                   "elapsed_sec": round(elapsed, 1), "accuracy": acc, "macro_f1": mf,
                   "weighted_f1": wf, "best_params": best}, f, ensure_ascii=False, indent=2)
    log(f"optuna champion test acc={acc:.4f} macroF1={mf:.4f} weightedF1={wf:.4f} ({elapsed:.1f}s)")
    log("Optuna done.")


if __name__ == "__main__":
    main()
