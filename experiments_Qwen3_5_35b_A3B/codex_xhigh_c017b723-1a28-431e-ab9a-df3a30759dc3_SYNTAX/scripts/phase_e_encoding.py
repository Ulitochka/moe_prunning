import csv, json, os, sys, time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

import common

OUT_DIR = common.OUT_DIR
PHASE_DIR = os.path.join(OUT_DIR, "phase_e")
os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE = 200_000
HASH_PRIMES = np.asarray([1, 31, 37, 41, 43, 47, 53, 59], dtype=np.int64)
HASH_MOD = 1000003
PCA_COMPS = [8, 16, 24, 32, 48, 64]


def metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"], d


def make_model(num_class):
    params = dict(common.CHAMPION_PARAMS)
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


def save_run(variant, d, y_true, y_pred, extra):
    path = os.path.join(PHASE_DIR, variant)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def eval_arr(variant, arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build_info):
    common.log(f"=== {variant}: per-word dim={arr.shape[1]} ===")
    Xfit = common.build_context_for_rows(arr, sids, wids, fit_idx)
    Xva = common.build_context_for_rows(arr, sids, wids, va_idx)
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    model = make_model(num_class)
    model.fit(Xfit, yfit, sample_weight=sw, verbose=False)
    yp = model.predict(Xva)
    elapsed = time.time() - t0
    d = classification_report(yva, yp, digits=4, zero_division=0, output_dict=True)
    acc, mf, wf = d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"]
    save_run(variant, d, yva, yp, {
        "phase": "E", "variant": variant, "feature_dim": int(Xfit.shape[1]),
        "per_word_dim": int(arr.shape[1]), "val_accuracy": acc,
        "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(elapsed, 1),
        "backend": build_info.get("BACKEND"), "metal_device": build_info.get("METAL_DEVICE"),
    })
    common.log(f"{variant}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")
    return {"variant": variant, "feature_dim": int(Xfit.shape[1]), "per_word_dim": int(arr.shape[1]),
            "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(elapsed, 1)}


def feature_hash(X, dim):
    N = X.shape[0]
    out = np.zeros((N, dim), dtype=np.float32)
    row_idx = np.arange(N, dtype=np.int64)
    cols = X.astype(np.int64)
    for j in range(cols.shape[1]):
        col = cols[:, j]
        bucket = (col * 1000003 + j) % dim
        sign = np.where(col & 1, -1.0, 1.0).astype(np.float32)
        out[row_idx, bucket] += sign
    return out


def presence256(X):
    N = X.shape[0]
    pres = np.zeros((N, 256), dtype=np.float32)
    idx = np.arange(N, dtype=np.int64)[:, None] * 256 + X.astype(np.int64)
    pres.ravel()[idx.ravel()] = 1.0
    return pres


def main():
    build = xgb.build_info()
    common.log(f"=== xgboost {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    x_train, y_train, sids, wids = common.load_train()
    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)
    num_class = len(le.classes_)

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < common.RARE_THRESHOLD else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)
    sub_idx, _ = train_test_split(
        np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
        stratify=np.array(["__rare__" if counts[y_train[i]] < common.RARE_THRESHOLD else y_train[i] for i in tr_idx]))
    fit_idx = np.sort(tr_idx[sub_idx])

    present = set(y_enc[fit_idx].tolist())
    for c in range(num_class):
        if c in present:
            continue
        cand = [i for i in np.where(y_enc == c)[0] if i not in set(fit_idx.tolist())]
        if not cand:
            continue
        fit_idx = np.append(fit_idx, cand[0])
        va_idx = np.setdiff1d(va_idx, [cand[0]])
        present.add(c)
    fit_idx = np.unique(fit_idx)
    yfit = y_enc[fit_idx]
    yva = y_enc[va_idx]
    common.log(f"fit={len(fit_idx)} val={len(va_idx)} classes={num_class}")

    rows = []

    # E1: hash top-8 experts per layer into one feature.
    r = x_train.reshape(len(x_train), common.NUM_LAYERS, common.EXPERTS_PER_LAYER).astype(np.int64)
    arr = ((r * HASH_PRIMES).sum(axis=2) % HASH_MOD).astype(np.float32)
    rows.append(eval_arr("e1_hash_layer", arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build))
    del arr

    # E2: per-layer statistics of top-8 experts.
    r = x_train.reshape(len(x_train), common.NUM_LAYERS, common.EXPERTS_PER_LAYER).astype(np.float32)
    stats = np.stack([r.sum(axis=2), r.min(axis=2), r.max(axis=2), r.mean(axis=2)], axis=2)
    arr = stats.reshape(len(x_train), -1).astype(np.float32)
    rows.append(eval_arr("e2_layer_stats", arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build))
    del r, stats, arr

    # E3: binary presence over all 256 experts (any layer).
    arr = presence256(x_train)
    rows.append(eval_arr("e3_presence256", arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build))
    del arr

    # E4: feature hashing of the 320-dim route.
    for dim in [32, 64, 128, 256]:
        arr = feature_hash(x_train, dim)
        rows.append(eval_arr(f"e4_hash{dim}", arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build))
        del arr

    # E5: PCA of the 320-dim route.
    pca = PCA(n_components=max(PCA_COMPS), random_state=42)
    pca.fit(x_train[fit_idx])
    proj = ((x_train - pca.mean_) @ pca.components_.T).astype(np.float32)
    for n in PCA_COMPS:
        arr = proj[:, :n]
        rows.append(eval_arr(f"e5_pca{n}", arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build))
    del proj

    with open(os.path.join(PHASE_DIR, "phase_e_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "feature_dim", "per_word_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    champ = json.load(open(os.path.join(OUT_DIR, "phase_d", "phase_d_summary.json"), encoding="utf-8"))["chosen_minimal"]
    base_acc = champ["val_accuracy"]
    base_wf = champ["val_weighted_f1"]
    chosen = None
    for r in sorted(rows, key=lambda z: z["feature_dim"]):
        if r["val_accuracy"] >= base_acc - 0.005 and r["val_weighted_f1"] >= base_wf - 0.005:
            chosen = r
            break
    with open(os.path.join(PHASE_DIR, "phase_e_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": "E", "baseline_variant": champ["variant"], "baseline_acc": base_acc,
                   "baseline_weighted_f1": base_wf, "rows": rows, "chosen_minimal": chosen,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    common.log(f"chosen minimal E variant: {chosen}")
    common.log("phase E done.")


if __name__ == "__main__":
    main()
