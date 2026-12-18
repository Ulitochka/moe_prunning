import csv, json, os, sys, time
from collections import Counter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

import common

OUT_DIR = common.OUT_DIR
PHASE_DIR = os.path.join(OUT_DIR, "phase_f")
os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE = 200_000
RF_N_ESTIMATORS = int(os.environ.get("PHASE_F_RF_ESTIMATORS", "150"))
MI_SUBSAMPLE = int(os.environ.get("PHASE_F_MI_SUBSAMPLE", "20000"))

F1_NS = [20, 40, 80, 120, 200, 300]
F2_NS = [40, 80, 120, 200, 300]
F2B_NS = [80, 200]
F3_NS = [800, 400, 200, 120]

CSV_FIELDS = ["variant", "method", "feature_dim", "val_accuracy", "val_macro_f1",
              "val_weighted_f1", "min_rare_recall", "elapsed_sec"]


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


def save_run(variant, d, yva, yp, extra):
    path = os.path.join(PHASE_DIR, variant)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(yva, yp, digits=4, zero_division=0))
    with open(os.path.join(path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def row_from_meta(variant):
    meta = json.load(open(os.path.join(PHASE_DIR, variant, "meta.json"), encoding="utf-8"))
    return {k: meta.get(k) for k in CSV_FIELDS}


def write_csv(rows):
    with open(os.path.join(PHASE_DIR, "phase_f_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})


def eval_cols(variant, cols, yfit, yva, num_class, build_info, rare_enc, method, extra_note=""):
    meta_path = os.path.join(PHASE_DIR, variant, "meta.json")
    if os.path.exists(meta_path):
        common.log(f"skip {variant} (cached)")
        return row_from_meta(variant), None

    Xf = np.ascontiguousarray(Xfit[:, cols])
    Xv = np.ascontiguousarray(Xva[:, cols])
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    model = make_model(num_class)
    model.fit(Xf, yfit, sample_weight=sw, verbose=False)
    yp = model.predict(Xv)
    elapsed = time.time() - t0
    d = classification_report(yva, yp, digits=4, zero_division=0, output_dict=True)
    rare_recalls = [d[str(c)]["recall"] for c in rare_enc if str(c) in d]
    min_rare_recall = float(min(rare_recalls)) if rare_recalls else 1.0
    extra = {
        "phase": "F", "variant": variant, "method": method,
        "feature_dim": int(Xf.shape[1]),
        "val_accuracy": d["accuracy"], "val_macro_f1": d["macro avg"]["f1-score"],
        "val_weighted_f1": d["weighted avg"]["f1-score"], "min_rare_recall": min_rare_recall,
        "elapsed_sec": round(elapsed, 1), "backend": build_info.get("BACKEND"),
        "metal_device": build_info.get("METAL_DEVICE"), "note": extra_note,
    }
    save_run(variant, d, yva, yp, extra)
    common.log(f"{variant}: acc={d['accuracy']:.4f} macro={d['macro avg']['f1-score']:.4f} "
               f"weighted={d['weighted avg']['f1-score']:.4f} rare_recall={min_rare_recall:.4f} ({elapsed:.1f}s)")
    return {k: extra.get(k) for k in CSV_FIELDS}, model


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

    rare_enc = np.asarray([int(v) for v in le.transform([lab for lab, c in counts.items() if c < common.RARE_THRESHOLD])], dtype=np.int64)

    global Xfit, Xva
    Xfit = common.build_context_for_rows(x_train, sids, wids, fit_idx)
    Xva = common.build_context_for_rows(x_train, sids, wids, va_idx)
    common.log(f"context fit={Xfit.shape} val={Xva.shape}")

    rows = []

    # F1: RandomForest importance.
    order_path = os.path.join(PHASE_DIR, "f1_rf_importance_order.json")
    if os.path.exists(order_path):
        order_f1 = np.asarray(json.load(open(order_path, encoding="utf-8")), dtype=np.int64)
        common.log("loaded cached f1_rf order")
    else:
        common.log("=== F1: training RandomForest for importance ===")
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, max_depth=14,
                                    min_samples_leaf=5, n_jobs=-1, random_state=42)
        rf.fit(Xfit, yfit)
        order_f1 = np.argsort(rf.feature_importances_)[::-1].astype(np.int64)
        common.log(f"RF trained in {time.time()-t0:.1f}s")
        with open(order_path, "w", encoding="utf-8") as f:
            json.dump(order_f1.tolist(), f)
    for n in F1_NS:
        row, _ = eval_cols(f"f1_rf_top{n}", order_f1[:n], yfit, yva, num_class, build,
                           rare_enc, "rf_importance", f"RF top-{n} by importance")
        rows.append(row)
        write_csv(rows)

    # F2: ANOVA F.
    order_path = os.path.join(PHASE_DIR, "f2_anova_order.json")
    if os.path.exists(order_path):
        order_f2 = np.asarray(json.load(open(order_path, encoding="utf-8")), dtype=np.int64)
        common.log("loaded cached f2_anova order")
    else:
        common.log("=== F2a: ANOVA f_classif ===")
        t0 = time.time()
        F, _ = f_classif(Xfit, yfit)
        order_f2 = np.argsort(F)[::-1].astype(np.int64)
        common.log(f"ANOVA done in {time.time()-t0:.1f}s")
        with open(order_path, "w", encoding="utf-8") as f:
            json.dump(order_f2.tolist(), f)
    for n in F2_NS:
        row, _ = eval_cols(f"f2_anova_top{n}", order_f2[:n], yfit, yva, num_class, build,
                           rare_enc, "anova_f", f"ANOVA top-{n}")
        rows.append(row)
        write_csv(rows)

    # F2b: mutual information on a fixed subsample.
    order_path = os.path.join(PHASE_DIR, "f2b_mi_order.json")
    if os.path.exists(order_path):
        order_mi = np.asarray(json.load(open(order_path, encoding="utf-8")), dtype=np.int64)
        common.log("loaded cached f2b_mi order")
    else:
        common.log("=== F2b: mutual_info_classif on subsample ===")
        t0 = time.time()
        rng = np.random.default_rng(42)
        sub = rng.choice(len(Xfit), MI_SUBSAMPLE, replace=False)
        mi = mutual_info_classif(Xfit[sub], yfit[sub], n_neighbors=3, random_state=42)
        order_mi = np.argsort(mi)[::-1].astype(np.int64)
        common.log(f"MI done in {time.time()-t0:.1f}s")
        with open(order_path, "w", encoding="utf-8") as f:
            json.dump(order_mi.tolist(), f)
    for n in F2B_NS:
        row, _ = eval_cols(f"f2b_mi_top{n}", order_mi[:n], yfit, yva, num_class, build,
                           rare_enc, "mutual_info", f"MI top-{n} on {MI_SUBSAMPLE} subsample")
        rows.append(row)
        write_csv(rows)

    # F3: approximate backward elimination with the fixed champion classifier.
    common.log("=== F3: backward elimination (champion XGBoost importances) ===")
    cur = order_f1[:F3_NS[0]].astype(np.int64)
    for target in F3_NS:
        variant = f"f3_rfe_top{target}"
        row, model = eval_cols(variant, cur, yfit, yva, num_class, build, rare_enc,
                               "rfe_xgb", f"RFE step to {target} features")
        rows.append(row)
        write_csv(rows)
        imp_path = os.path.join(PHASE_DIR, f"{variant}_importance.npy")
        if os.path.exists(imp_path):
            imp = np.load(imp_path)
        else:
            if model is None:
                common.log(f"cannot rank next RFE step (no model for {variant}); reusing order_f1")
                imp = None
            else:
                imp = np.asarray(model.feature_importances_, dtype=np.float64)
                np.save(imp_path, imp)
        idx = F3_NS.index(target)
        if idx + 1 < len(F3_NS):
            nxt = F3_NS[idx + 1]
            if imp is not None:
                cur = cur[np.argsort(imp)[::-1][:nxt]].astype(np.int64)
            else:
                cur = order_f1[:nxt].astype(np.int64)

    baseline = json.load(open(os.path.join(OUT_DIR, "phase_a", "a3_baseline.json"), encoding="utf-8"))
    base_acc = baseline["val_accuracy"]
    base_wf = baseline["val_weighted_f1"]
    chosen = None
    for r in sorted(rows, key=lambda z: z["feature_dim"]):
        if r["val_accuracy"] >= base_acc - 0.005 and r["val_weighted_f1"] >= base_wf - 0.005:
            chosen = r
            break
    with open(os.path.join(PHASE_DIR, "phase_f_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"phase": "F", "baseline_variant": baseline["baseline_variant"],
                   "baseline_acc": base_acc, "baseline_weighted_f1": base_wf,
                   "rows": rows, "chosen_minimal": chosen,
                   "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
                   "xgboost_version": xgb.__version__}, f, ensure_ascii=False, indent=2)
    common.log(f"chosen minimal F variant: {chosen}")
    common.log("phase F done.")


if __name__ == "__main__":
    main()
