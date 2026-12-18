import csv
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, "phase_a")
os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE = 200_000


def report_metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"], d


def save_report(subdir, y_true, y_pred, extra):
    path = os.path.join(PHASE_DIR, subdir)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True), f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def fit_predict(Xfit, yfit, Xeval):
    model = RandomForestClassifier(**common.RF_KWARGS)
    t0 = time.time()
    model.fit(Xfit, yfit)
    yp = model.predict(Xeval)
    elapsed = time.time() - t0
    return yp, elapsed


def build_split(x, y):
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=y)
    sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42, stratify=y[tr_idx])
    fit_idx = np.sort(tr_idx[sub_idx])
    present = set(y[fit_idx].tolist())
    for c in np.unique(y):
        if c in present:
            continue
        cand = np.where(y == c)[0]
        cand = cand[~np.isin(cand, fit_idx)]
        if len(cand) == 0:
            continue
        fit_idx = np.append(fit_idx, cand[0])
        va_idx = va_idx[va_idx != cand[0]]
        present.add(c)
    fit_idx = np.unique(fit_idx)
    return fit_idx, va_idx


def load_a1_summary():
    rows = {}
    path = os.path.join(PHASE_DIR, "phase_a1_summary.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows[int(row["layer"])] = {
                    "layer": int(row["layer"]),
                    "accuracy": float(row["accuracy"]),
                    "macro_f1": float(row["macro_f1"]),
                    "weighted_f1": float(row["weighted_f1"]),
                }
    return rows


def write_a1_summary(rows):
    path = os.path.join(PHASE_DIR, "phase_a1_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "accuracy", "macro_f1", "weighted_f1"])
        for layer in sorted(rows):
            r = rows[layer]
            w.writerow([r["layer"], round(r["accuracy"], 4), round(r["macro_f1"], 4), round(r["weighted_f1"], 4)])


def main():
    common.log("loading data...")
    x_train, y_train, sids_train, wids_train = common.load_train()
    x_test, y_test, sids_test, wids_test = common.load_test()
    fit_idx, va_idx = build_split(x_train, y_train)
    common.log(f"fit={len(fit_idx)} val={len(va_idx)} test={len(y_test)} classes={len(np.unique(y_train))}")

    # A0: transfer Qwen1.5 champion representation -> top-1 expert/layer, window=1 (120 features)
    a0_path = os.path.join(PHASE_DIR, "a0_transfer", "meta.json")
    if not os.path.exists(a0_path):
        cols = common.topk_columns(1)
        xr_train = x_train[:, cols]
        xr_test = x_test[:, cols]
        Xfit = common.build_context_for_rows(xr_train, sids_train, wids_train, fit_idx, window=1)
        Xva = common.build_context_for_rows(xr_train, sids_train, wids_train, va_idx, window=1)
        Xte = common.build_context_for_rows(xr_test, sids_test, wids_test, np.arange(len(y_test)), window=1)
        yva_pred, e1 = fit_predict(Xfit, y_train[fit_idx], Xva)
        acc, mf, wf, _ = report_metrics(y_train[va_idx], yva_pred)
        common.log(f"A0 val: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xfit.shape[1]} ({e1:.1f}s)")
        yte_pred, e2 = fit_predict(Xfit, y_train[fit_idx], Xte)
        tacc, tmf, twf, _ = report_metrics(y_test, yte_pred)
        common.log(f"A0 test: acc={tacc:.4f} macro={tmf:.4f} weighted={twf:.4f} ({e2:.1f}s)")
        save_report("a0_transfer", y_test, yte_pred, {
            "phase": "A0", "variant": "top1_w1", "feature_dim": int(Xfit.shape[1]),
            "window": 1, "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
            "test_accuracy": tacc, "test_macro_f1": tmf, "test_weighted_f1": twf,
            "elapsed_sec": round(e1 + e2, 1), "fit_rows": int(len(fit_idx)),
            "val_rows": int(len(va_idx)), "test_rows": int(len(y_test)),
            "model": "RandomForestClassifier", "rf_kwargs": common.RF_KWARGS,
        })
    else:
        common.log("A0 cached")

    # A1: single layer scan (all 8 experts of that layer, window=2 -> 40 features)
    rows = load_a1_summary()
    for layer in range(common.NUM_LAYERS):
        if layer in rows:
            common.log(f"skip A1 layer {layer} (cached)")
            continue
        cols = common.layer_expert_columns(layer)
        xr_train = x_train[:, cols]
        Xfit = common.build_context_for_rows(xr_train, sids_train, wids_train, fit_idx, window=2)
        Xva = common.build_context_for_rows(xr_train, sids_train, wids_train, va_idx, window=2)
        yp, elapsed = fit_predict(Xfit, y_train[fit_idx], Xva)
        acc, mf, wf, _ = report_metrics(y_train[va_idx], yp)
        common.log(f"A1 layer {layer+1:02d}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")
        save_report(f"a1_layer_{layer:02d}", y_train[va_idx], yp, {
            "phase": "A1", "variant": f"layer_{layer:02d}", "layer": layer + 1,
            "feature_dim": int(Xfit.shape[1]), "window": 2,
            "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
            "elapsed_sec": round(elapsed, 1), "fit_rows": int(len(fit_idx)), "val_rows": int(len(va_idx)),
        })
        rows[layer] = {"layer": layer, "accuracy": acc, "macro_f1": mf, "weighted_f1": wf}
        write_a1_summary(rows)
    common.log("phase A done")


if __name__ == "__main__":
    main()
