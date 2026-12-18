import csv, json, os, sys, time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

import common

OUT_DIR = common.OUT_DIR
PHASE_DIR = os.path.join(OUT_DIR, "phase_d")
os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE = 200_000
VARIANTS = [
    ("window0", 0, 0),
    ("window1", 1, 1),
    ("left0_right2", 0, 2),
    ("left2_right0", 2, 0),
]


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
    path = os.path.join(PHASE_DIR, subdir)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def build_context_window(x, sids, wids, rows, left, right):
    fd = x.shape[1]
    out = np.zeros((len(rows), (left + right + 1) * fd), dtype=np.float32)
    for k, i in enumerate(rows):
        si, wi = sids[i], wids[i]
        for rel in range(-left, right + 1):
            j = i + rel
            if j < 0 or j >= len(sids):
                continue
            if sids[j] != si or wids[j] != wi + rel:
                continue
            block = rel + left
            out[k, block * fd:(block + 1) * fd] = x[j]
    return out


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

    xr = x_train[:, common.topk_columns(1)]
    baseline = json.load(open(os.path.join(OUT_DIR, "phase_b", "phase_b_summary.json"), encoding="utf-8"))
    base_row = next(r for r in baseline["rows"] if r["variant"] == "top1")
    base_acc = base_row["val_accuracy"]
    base_wf = base_row["val_weighted_f1"]
    common.log(f"baseline top1/window2 acc={base_acc:.4f} weighted={base_wf:.4f}")

    rows = []
    for variant, left, right in VARIANTS:
        common.log(f"=== {variant}: left={left} right={right} ===")
        Xfit = build_context_window(xr, sids, wids, fit_idx, left, right)
        Xva = build_context_window(xr, sids, wids, va_idx, left, right)
        yp, d, e, acc, mf, wf = fit_eval(Xfit, yfit, Xva, yva, num_class)
        save_run(variant, d, yva, yp, {
            "phase": "D", "variant": variant, "left": left, "right": right,
            "feature_dim": int(Xfit.shape[1]), "val_accuracy": acc,
            "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(e, 1),
            "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
        })
        rows.append({"variant": variant, "left": left, "right": right,
                     "feature_dim": int(Xfit.shape[1]), "val_accuracy": acc,
                     "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(e, 1)})
        common.log(f"{variant}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({e:.1f}s)")
        del Xfit, Xva

    with open(os.path.join(PHASE_DIR, "phase_d_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "left", "right", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    chosen = None
    for r in rows:
        if r["val_accuracy"] >= base_acc - 0.005 and r["val_weighted_f1"] >= base_wf - 0.005:
            chosen = r
            break
    with open(os.path.join(PHASE_DIR, "phase_d_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": "D", "baseline_variant": "top1_window2",
                   "baseline_acc": base_acc, "baseline_weighted_f1": base_wf,
                   "rows": rows, "chosen_minimal": chosen,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    common.log(f"chosen minimal window: {chosen}")
    common.log("phase D done.")


if __name__ == "__main__":
    main()
