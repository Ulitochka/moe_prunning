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
PHASE_DIR = os.path.join(OUT_DIR, "phase_g")
GRID_DIR = os.path.join(PHASE_DIR, "grid")
TEST_DIR = os.path.join(PHASE_DIR, "test")
os.makedirs(GRID_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

FIT_SUBSAMPLE = 200_000
TEST_CSV = os.path.join(common.DATA_DIR, "word_routes_test.csv")
TEST_CACHE_X = os.path.join(common.CACHE_DIR, "x_test.npy")
TEST_CACHE_Y = os.path.join(common.CACHE_DIR, "y_test.npy")
TEST_CACHE_S = os.path.join(common.CACHE_DIR, "sids_test.npy")
TEST_CACHE_W = os.path.join(common.CACHE_DIR, "wids_test.npy")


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


def load_test():
    if all(os.path.exists(p) for p in (TEST_CACHE_X, TEST_CACHE_Y, TEST_CACHE_S, TEST_CACHE_W)):
        common.log("loaded test cache")
        return (np.load(TEST_CACHE_X), np.load(TEST_CACHE_Y),
                np.load(TEST_CACHE_S), np.load(TEST_CACHE_W))
    x, y, sids, wids = [], [], [], []
    t0 = time.time()
    with open(TEST_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rf = row.get(common.FEATURE_COL)
            rl = row.get(common.LABEL_COL)
            if rf in (None, "") or rl in (None, ""):
                continue
            x.append(common.parse_feature_vector(rf))
            y.append(str(rl))
            sid = row.get("sample_id", "")
            wid = row.get("word_idx", "")
            sids.append(int(sid) if str(sid).lstrip('-').isdigit() else -1)
            wids.append(int(wid) if str(wid).lstrip('-').isdigit() else -1)
    common.log(f"parsed test {len(x)} rows in {time.time()-t0:.1f}s")
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=str)
    sids = np.asarray(sids, dtype=np.int64)
    wids = np.asarray(wids, dtype=np.int64)
    np.save(TEST_CACHE_X, x)
    np.save(TEST_CACHE_Y, y)
    np.save(TEST_CACHE_S, sids)
    np.save(TEST_CACHE_W, wids)
    common.log("test cache written")
    return x, y, sids, wids


def stats_arr(x):
    r = x.reshape(len(x), common.NUM_LAYERS, common.EXPERTS_PER_LAYER).astype(np.float32)
    return np.stack([r.sum(axis=2), r.min(axis=2), r.max(axis=2), r.mean(axis=2)], axis=2)


def layer_order():
    imp = json.load(open(os.path.join(OUT_DIR, "phase_c", "layer_importance.json"), encoding="utf-8"))
    return np.argsort(imp["layer_gain"])[::-1].astype(np.int64)


def _report_extra(d, rare_enc):
    rare_recalls = [d[str(c)]["recall"] for c in rare_enc if str(c) in d]
    return float(min(rare_recalls)) if rare_recalls else 1.0


def grid_eval(variant, arr, fit_idx, va_idx, yfit, yva, sids, wids, num_class, build_info,
              window, rare_enc):
    meta_path = os.path.join(GRID_DIR, variant, "meta.json")
    if os.path.exists(meta_path):
        common.log(f"skip grid {variant} (cached)")
        return json.load(open(meta_path, encoding="utf-8"))
    Xfit = common.build_context_for_rows(arr, sids, wids, fit_idx, window=window)
    Xva = common.build_context_for_rows(arr, sids, wids, va_idx, window=window)
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    model = make_model(num_class)
    model.fit(Xfit, yfit, sample_weight=sw, verbose=False)
    yp = model.predict(Xva)
    elapsed = time.time() - t0
    d = classification_report(yva, yp, digits=4, zero_division=0, output_dict=True)
    extra = {
        "phase": "G", "variant": variant, "feature_dim": int(Xfit.shape[1]),
        "window": window, "val_accuracy": d["accuracy"],
        "val_macro_f1": d["macro avg"]["f1-score"], "val_weighted_f1": d["weighted avg"]["f1-score"],
        "min_rare_recall": _report_extra(d, rare_enc), "elapsed_sec": round(elapsed, 1),
        "backend": build_info.get("BACKEND"), "metal_device": build_info.get("METAL_DEVICE"),
    }
    os.makedirs(os.path.join(GRID_DIR, variant), exist_ok=True)
    with open(os.path.join(GRID_DIR, variant, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(yva, yp, digits=4, zero_division=0))
    with open(os.path.join(GRID_DIR, variant, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
    common.log(f"{variant}: acc={d['accuracy']:.4f} macro={d['macro avg']['f1-score']:.4f} "
               f"weighted={d['weighted avg']['f1-score']:.4f} rare_recall={extra['min_rare_recall']:.4f} ({elapsed:.1f}s)")
    return extra


def test_eval(variant, arr_train, arr_test, sids_train, wids_train, sids_test, wids_test,
              fit_idx, yfit, y_test, num_class, build_info, rare_enc, window,
              extra_note="", context_cols=None):
    out_path = os.path.join(TEST_DIR, variant)
    meta_path = os.path.join(out_path, "meta.json")
    if os.path.exists(meta_path):
        common.log(f"skip test {variant} (cached)")
        return json.load(open(meta_path, encoding="utf-8"))
    Xtr = common.build_context_for_rows(arr_train, sids_train, wids_train, fit_idx, window=window)
    Xte = common.build_context_for_rows(arr_test, sids_test, wids_test, np.arange(len(y_test)), window=window)
    if context_cols is not None:
        Xtr = np.ascontiguousarray(Xtr[:, context_cols])
        Xte = np.ascontiguousarray(Xte[:, context_cols])
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    model = make_model(num_class)
    model.fit(Xtr, yfit, sample_weight=sw, verbose=False)
    yp = model.predict(Xte)
    elapsed = time.time() - t0
    d = classification_report(y_test, yp, digits=4, zero_division=0, output_dict=True)
    extra = {
        "phase": "G_test", "variant": variant, "feature_dim": int(Xtr.shape[1]),
        "window": window, "test_accuracy": d["accuracy"],
        "test_macro_f1": d["macro avg"]["f1-score"], "test_weighted_f1": d["weighted avg"]["f1-score"],
        "min_rare_recall": _report_extra(d, rare_enc), "elapsed_sec": round(elapsed, 1),
        "train_rows": int(len(fit_idx)), "test_rows": int(len(y_test)),
        "backend": build_info.get("BACKEND"), "metal_device": build_info.get("METAL_DEVICE"),
        "note": extra_note,
    }
    os.makedirs(out_path, exist_ok=True)
    with open(os.path.join(out_path, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_test, yp, digits=4, zero_division=0))
    with open(os.path.join(out_path, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)
    common.log(f"TEST {variant}: acc={d['accuracy']:.4f} macro={d['macro avg']['f1-score']:.4f} "
               f"weighted={d['weighted avg']['f1-score']:.4f} rare_recall={extra['min_rare_recall']:.4f} ({elapsed:.1f}s)")
    return extra


def main():
    build = xgb.build_info()
    common.log(f"=== xgboost {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    x_train, y_train, sids_train, wids_train = common.load_train()
    x_test, y_test_str, sids_test, wids_test = load_test()

    le = LabelEncoder()
    y_enc = le.fit_transform(y_train)
    num_class = len(le.classes_)
    counts = Counter(y_train)
    known = set(le.classes_.tolist())
    keep_test = np.asarray([lab in known for lab in y_test_str], dtype=bool)
    y_test = le.transform(y_test_str[keep_test])
    x_test = x_test[keep_test]
    sids_test = sids_test[keep_test]
    wids_test = wids_test[keep_test]
    common.log(f"test kept {keep_test.sum()}/{len(keep_test)} rows, classes={num_class}")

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
    common.log(f"fit={len(fit_idx)} val={len(va_idx)}")

    rare_enc = np.asarray([int(v) for v in le.transform([lab for lab, c in counts.items() if c < common.RARE_THRESHOLD])], dtype=np.int64)

    stats = stats_arr(x_train)
    stats_test = stats_arr(x_test)
    layers = layer_order()
    common.log(f"layer_order head={layers[:8].tolist()}")

    # Validation grid around the E2 stats representation.
    grid_rows = []
    for nlayers, variant in [(8, "g_e2_w1_top8"), (16, "g_e2_w1_top16"),
                       (24, "g_e2_w1_top24"), (40, "g_e2_w1_all")]:
        lay = layers[:nlayers]
        arr = stats[:, lay, :].reshape(len(x_train), -1).astype(np.float32)
        grid_rows.append(grid_eval(variant, arr, fit_idx, va_idx, yfit, yva, sids_train, wids_train,
                                   num_class, build, 1, rare_enc))
        del arr
    arr = stats.reshape(len(x_train), -1).astype(np.float32)
    grid_rows.append(grid_eval("g_e2_w0_all", arr, fit_idx, va_idx, yfit, yva, sids_train, wids_train,
                               num_class, build, 0, rare_enc))
    del arr
    arr = stats[:, layers[:24], :].reshape(len(x_train), -1).astype(np.float32)
    grid_rows.append(grid_eval("g_e2_w2_top24", arr, fit_idx, va_idx, yfit, yva, sids_train, wids_train,
                               num_class, build, 2, rare_enc))
    del arr

    with open(os.path.join(PHASE_DIR, "phase_g_grid_summary.csv"), "w", encoding="utf-8", newline="") as f:
        fields = ["variant", "feature_dim", "window", "val_accuracy", "val_macro_f1", "val_weighted_f1",
                  "min_rare_recall", "elapsed_sec"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in grid_rows:
            w.writerow({k: r.get(k) for k in fields})

    # Reconstruct F feature subsets (indices into the 1600-dim context space).
    order_f1 = np.asarray(json.load(open(os.path.join(OUT_DIR, "phase_f", "f1_rf_importance_order.json"), encoding="utf-8")), dtype=np.int64)
    order800 = order_f1[:800]
    imp800 = np.load(os.path.join(OUT_DIR, "phase_f", "f3_rfe_top800_importance.npy"))
    cols400 = order800[np.argsort(imp800)[::-1][:400]].astype(np.int64)
    cols300 = order_f1[:300].astype(np.int64)

    stats_all = stats.reshape(len(x_train), -1).astype(np.float32)
    stats_test_all = stats_test.reshape(len(x_test), -1).astype(np.float32)

    finalists = []
    finalists.append(test_eval("full1600", x_train, x_test, sids_train, wids_train, sids_test, wids_test,
                               fit_idx, yfit, y_test, num_class, build, rare_enc, 2,
                               "A3 improved baseline (raw top-8 x window2)"))
    finalists.append(test_eval("e2_stats_w2_all", stats_all, stats_test_all, sids_train, wids_train, sids_test, wids_test,
                               fit_idx, yfit, y_test, num_class, build, rare_enc, 2,
                               "phase E champion (sum/min/max/mean of top-8 per layer)"))
    finalists.append(test_eval("e2_stats_w1_all", stats_all, stats_test_all, sids_train, wids_train, sids_test, wids_test,
                               fit_idx, yfit, y_test, num_class, build, rare_enc, 1,
                               "compressed E representation"))
    finalists.append(test_eval("f3_rfe_top400", x_train, x_test, sids_train, wids_train, sids_test, wids_test,
                               fit_idx, yfit, y_test, num_class, build, rare_enc, 2,
                               "phase F RFE winner (context feature subset)", context_cols=cols400))
    finalists.append(test_eval("f1_rf_top300", x_train, x_test, sids_train, wids_train, sids_test, wids_test,
                               fit_idx, yfit, y_test, num_class, build, rare_enc, 2,
                               "phase F minimal feature subset", context_cols=cols300))

    with open(os.path.join(PHASE_DIR, "phase_g_test_summary.csv"), "w", encoding="utf-8", newline="") as f:
        fields = ["variant", "feature_dim", "window", "test_accuracy", "test_macro_f1", "test_weighted_f1",
                  "min_rare_recall", "elapsed_sec", "train_rows", "test_rows"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in finalists:
            w.writerow({k: r.get(k) for k in fields})

    baseline = json.load(open(os.path.join(OUT_DIR, "phase_a", "a3_baseline.json"), encoding="utf-8"))
    summary = {
        "phase": "G", "baseline_variant": baseline["baseline_variant"],
        "baseline_val_acc": baseline["val_accuracy"], "baseline_val_weighted_f1": baseline["val_weighted_f1"],
        "grid": grid_rows, "test_finalists": finalists,
        "backend": build.get("BACKEND"), "metal_device": build.get("METAL_DEVICE"),
        "xgboost_version": xgb.__version__,
        "note": "Final test retrains each candidate on the same 200k fit subsample used for model selection.",
    }
    with open(os.path.join(PHASE_DIR, "phase_g_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    common.log("phase G done.")


if __name__ == "__main__":
    main()
