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
PHASE_DIR = os.path.join(OUT_DIR, "phase_c")
os.makedirs(PHASE_DIR, exist_ok=True)
TOP_K = 1
LAYER_SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 40]
FIT_SUBSAMPLE = 200_000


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
    return model, yp, d, elapsed, acc, mf, wf


def save_run(subdir, d, y_true, y_pred, extra):
    path = os.path.join(PHASE_DIR, subdir)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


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

    cols_top1 = common.topk_columns(TOP_K)
    xr = x_train[:, cols_top1]
    Xfit_full = common.build_context_for_rows(xr, sids, wids, fit_idx)
    Xva_full = common.build_context_for_rows(xr, sids, wids, va_idx)
    common.log(f"full top-1 context dim={Xfit_full.shape[1]}")

    model, yp, d, e, base_acc, base_mf, base_wf = fit_eval(Xfit_full, yfit, Xva_full, yva, num_class)
    save_run("layers_top40", d, yva, yp, {
        "phase": "C", "variant": "layers_top40", "top_k": TOP_K,
        "feature_dim": int(Xfit_full.shape[1]), "val_accuracy": base_acc,
        "val_macro_f1": base_mf, "val_weighted_f1": base_wf,
        "elapsed_sec": round(e, 1), "backend": build.get("BACKEND"),
        "metal_device": build.get("METAL_DEVICE"),
    })
    common.log(f"layers_top40: acc={base_acc:.4f} macro={base_mf:.4f} weighted={base_wf:.4f} ({e:.1f}s)")

    try:
        score = model.get_booster().get_score(importance_type="gain")
    except Exception:
        score = model.get_booster().get_score(importance_type="weight")
    gains = np.zeros(Xfit_full.shape[1], dtype=np.float64)
    for key, val in score.items():
        if key.startswith("f"):
            gains[int(key[1:])] = float(val)
    blocks = 2 * common.WINDOW + 1
    layer_gain = gains.reshape(blocks, common.NUM_LAYERS, TOP_K).sum(axis=(0, 2))
    order = np.argsort(-layer_gain)
    with open(os.path.join(PHASE_DIR, "layer_importance.json"), "w", encoding="utf-8") as f:
        json.dump({"top_k": TOP_K, "layer_gain": layer_gain.tolist(),
                   "layer_order_by_gain_desc": [int(x) for x in order]}, f, ensure_ascii=False, indent=2)
    common.log(f"layer order (desc gain): {order.tolist()}")

    rows = []
    for n_layers in LAYER_SIZES:
        if n_layers == common.NUM_LAYERS:
            rows.append({"variant": "layers_top40", "n_layers": 40, "feature_dim": int(Xfit_full.shape[1]),
                         "val_accuracy": base_acc, "val_macro_f1": base_mf,
                         "val_weighted_f1": base_wf, "elapsed_sec": round(e, 1)})
            continue
        layers = [int(x) for x in order[:n_layers]]
        cols = np.asarray([common.EXPERTS_PER_LAYER * l + j for l in layers for j in range(TOP_K)], dtype=np.int64)
        xr_sel = x_train[:, cols]
        Xfit = common.build_context_for_rows(xr_sel, sids, wids, fit_idx)
        Xva = common.build_context_for_rows(xr_sel, sids, wids, va_idx)
        common.log(f"=== layers_top{n_layers}: layers={layers} dim={Xfit.shape[1]} ===")
        _, yp2, d2, e2, acc, mf, wf = fit_eval(Xfit, yfit, Xva, yva, num_class)
        name = f"layers_top{n_layers}"
        save_run(name, d2, yva, yp2, {
            "phase": "C", "variant": name, "top_k": TOP_K, "layers": layers,
            "feature_dim": int(Xfit.shape[1]), "val_accuracy": acc,
            "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(e2, 1),
            "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
        })
        rows.append({"variant": name, "n_layers": n_layers, "layers": layers,
                     "feature_dim": int(Xfit.shape[1]), "val_accuracy": acc,
                     "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(e2, 1)})
        common.log(f"{name}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({e2:.1f}s)")
        del xr_sel, Xfit, Xva

    with open(os.path.join(PHASE_DIR, "phase_c_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "n_layers", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in ["variant", "n_layers", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"]})

    chosen = None
    for r in rows:
        if r["val_accuracy"] >= base_acc - 0.005 and r["val_weighted_f1"] >= base_wf - 0.005:
            chosen = r
            break
    with open(os.path.join(PHASE_DIR, "phase_c_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": "C", "baseline_variant": "layers_top40", "baseline_acc": base_acc,
                   "baseline_weighted_f1": base_wf, "rows": rows, "chosen_minimal": chosen,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    common.log(f"chosen minimal layers: {chosen}")
    common.log("phase C done.")


if __name__ == "__main__":
    main()
