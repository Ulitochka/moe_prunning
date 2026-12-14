import ast, csv, json, os, sys, time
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

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24

# Fixed classifier for compression phases: XGBoost on Metal, CPU A6 champion params.
FIXED_PARAMS = dict(
    n_estimators=362,
    learning_rate=0.12895996591928752,
    max_depth=12,
    min_child_weight=14,
    subsample=0.9975999943243773,
    colsample_bytree=0.6197760004937094,
    reg_lambda=0.0015029519357500516,
    reg_alpha=0.16976903458606804,
)

FIT_SUBSAMPLE = 200_000
WINDOW = 1
LAYER_SIZES = [1, 2, 3, 4, 6, 8, 12, 16, 24]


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


def build_context(x, meta, window):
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


def slice_blocks(Xw, k=1, layers=None):
    per_block = NUM_LAYERS * EXPERTS_PER_LAYER
    blocks = Xw.shape[1] // per_block
    if layers is None:
        cols = np.array([l * EXPERTS_PER_LAYER + i for l in range(NUM_LAYERS) for i in range(k)], dtype=np.int64)
    else:
        cols = np.array([l * EXPERTS_PER_LAYER + i for l in layers for i in range(k)], dtype=np.int64)
    parts = [Xw[:, b * per_block + cols] for b in range(blocks)]
    return np.concatenate(parts, axis=1)


def metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return d["accuracy"], d["macro avg"]["f1-score"], d["weighted avg"]["f1-score"], d


def make_model(num_class):
    p = dict(FIXED_PARAMS)
    p.update(dict(tree_method="hist", device="metal", objective="multi:softprob",
                  num_class=num_class, n_jobs=-1, random_state=42, verbosity=0))
    return xgb.XGBClassifier(**p)


def fit_eval(Xfit, yfit, Xva, yva, num_class):
    t0 = time.time()
    sw = compute_sample_weight("balanced", yfit)
    m = make_model(num_class)
    m.fit(Xfit, yfit, sample_weight=sw, verbose=False)
    yp = m.predict(Xva)
    elapsed = time.time() - t0
    acc, mf, wf, d = metrics(yva, yp)
    return m, yp, d, elapsed, acc, mf, wf


def save_run(out_dir, d, y_true, y_pred, elapsed, extra):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)


def stratified_split(y, test_size=0.1, seed=42):
    counts = Counter(y)
    proxy = np.array(["__rare__" if counts[c] < 20 else c for c in y])
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=proxy)
    return tr_idx, va_idx


def main():
    build = xgb.build_info()
    log(f"=== xgboost-metal {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")

    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

    le = LabelEncoder()
    y_all = le.fit_transform(np.concatenate([y_train, y_test]))
    y_train_enc = y_all[:len(y_train)]
    y_test_enc = y_all[len(y_train):]

    tr_idx, va_idx = stratified_split(y_train)
    log(f"train_90={len(tr_idx)} val={len(va_idx)}")

    log(f"=== Build context window={WINDOW} ===")
    Xw_train = build_context(x_train, meta_train, window=WINDOW)
    Xw_test = build_context(x_test, meta_test, window=WINDOW)
    Xva_all = slice_blocks(Xw_train[va_idx], k=1)
    yva = y_train_enc[va_idx]
    log(f"val top-1 window1 dim={Xva_all.shape[1]}")

    # stratified subsample of train-90 for selection fits
    counts = Counter(y_train)
    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
                                      stratify=np.array(["__rare__" if counts[c] < 20 else c for c in y_train[tr_idx]]))
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=FIT_SUBSAMPLE, replace=False)
    yfit = y_train_enc[tr_idx][sub_idx]
    log(f"fit subsample={len(sub_idx)}")

    summary = []

    # ---------------- Phase B: top-k experts ----------------
    log("=== Phase B: top-k x window=1 (XGBoost Metal, fixed params) ===")
    for k in (1, 2, 3):
        Xfit = slice_blocks(Xw_train[tr_idx][sub_idx], k=k)
        Xva = slice_blocks(Xw_train[va_idx], k=k)
        m, yp, d, elapsed, acc, mf, wf = fit_eval(Xfit, yfit, Xva, yva, len(le.classes_))
        name = f"top{k}_w1"
        out_dir = os.path.join(BASE, "phase_b", name)
        save_run(out_dir, d, yva, yp, elapsed, {"phase": "B", "variant": name, "feature_dim": int(Xfit.shape[1]),
                                                "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
                                                "elapsed_sec": round(elapsed, 1), "fit_subsample": FIT_SUBSAMPLE,
                                                "backend": build.get("BACKEND")})
        summary.append({"phase": "B", "variant": name, "feature_dim": int(Xfit.shape[1]),
                        "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(elapsed, 1)})
        log(f"  {name} dim={Xfit.shape[1]} val acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")
        if k == 1:
            baseline_acc, baseline_mf, baseline_wf = acc, mf, wf
            base_model = m

    # ---------------- Phase C: layer selection ----------------
    log("=== Phase C: layer ranking by gain importance ===")
    try:
        score = base_model.get_booster().get_score(importance_type="gain")
    except Exception:
        score = base_model.get_booster().get_score(importance_type="weight")
    gains = np.zeros(72, dtype=np.float64)
    for key, val in score.items():
        if key.startswith("f"):
            gains[int(key[1:])] = float(val)
    layer_gain = gains.reshape(3, NUM_LAYERS).sum(axis=0)
    order = np.argsort(-layer_gain)
    with open(os.path.join(BASE, "phase_c", "layer_importance.json"), "w", encoding="utf-8") as f:
        json.dump({"layer_gain": layer_gain.tolist(),
                   "layer_order_by_gain_desc": [int(x) for x in order]}, f, ensure_ascii=False, indent=2)
    log(f"  layer order (desc gain): {order.tolist()}")

    Xfit_base = slice_blocks(Xw_train[tr_idx][sub_idx], k=1)
    for n_layers in LAYER_SIZES:
        layers = [int(x) for x in order[:n_layers]]
        Xfit = slice_blocks(Xw_train[tr_idx][sub_idx], k=1, layers=layers)
        Xva = slice_blocks(Xw_train[va_idx], k=1, layers=layers)
        m, yp, d, elapsed, acc, mf, wf = fit_eval(Xfit, yfit, Xva, yva, len(le.classes_))
        name = f"layers_top{n_layers}_w1"
        out_dir = os.path.join(BASE, "phase_c", name)
        save_run(out_dir, d, yva, yp, elapsed, {"phase": "C", "variant": name,
                                                "layers": layers, "feature_dim": int(Xfit.shape[1]),
                                                "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
                                                "elapsed_sec": round(elapsed, 1), "fit_subsample": FIT_SUBSAMPLE,
                                                "backend": build.get("BACKEND")})
        summary.append({"phase": "C", "variant": name, "layers": layers, "feature_dim": int(Xfit.shape[1]),
                        "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf, "elapsed_sec": round(elapsed, 1)})
        log(f"  {name} layers={layers} dim={Xfit.shape[1]} val acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")

    # selection rule: smallest layer set within 0.5pp accuracy and weighted-F1 of baseline
    candidates = [s for s in summary if s["phase"] == "C"]
    chosen = None
    for s in sorted(candidates, key=lambda z: z["feature_dim"]):
        if s["val_accuracy"] >= baseline_acc - 0.005 and s["val_weighted_f1"] >= baseline_wf - 0.005:
            chosen = s
            break
    if chosen is None:
        chosen = [s for s in candidates if s["variant"] == "layers_top24_w1"][0]
    log(f"  chosen minimal layer set: {chosen['variant']} layers={chosen.get('layers')} dim={chosen['feature_dim']}")

    os.makedirs(os.path.join(BASE, "summaries"), exist_ok=True)
    with open(os.path.join(BASE, "summaries", "phase_bc_summary.csv"), "w", encoding="utf-8", newline="") as f:
        keys = ["phase", "variant", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for s in summary:
            w.writerow(s)

    # ---------------- Final champion: chosen layers on full train -> test ----------------
    log(f"=== Final champion: {chosen['variant']} full train -> test ===")
    layers = chosen["layers"]
    Xtr_full = slice_blocks(Xw_train, k=1, layers=layers)
    Xte = slice_blocks(Xw_test, k=1, layers=layers)
    t0 = time.time()
    sw_full = compute_sample_weight("balanced", y_train_enc)
    m = make_model(len(le.classes_))
    m.fit(Xtr_full, y_train_enc, sample_weight=sw_full, verbose=False)
    fit_t = time.time() - t0
    t0 = time.time()
    yp = m.predict(Xte)
    pred_t = time.time() - t0
    acc, mf, wf, d = metrics(y_test_enc, yp)
    out_dir = os.path.join(BASE, "phase_c", "champion")
    save_run(out_dir, d, y_test_enc, yp, fit_t + pred_t, {"phase": "C", "variant": "champion",
                                                          "layers": layers, "feature_dim": int(Xte.shape[1]),
                                                          "test_accuracy": acc, "test_macro_f1": mf, "test_weighted_f1": wf,
                                                          "fit_sec": round(fit_t, 1), "predict_sec": round(pred_t, 1),
                                                          "backend": build.get("BACKEND")})
    log(f"  champion test acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} (fit={fit_t:.1f}s predict={pred_t:.1f}s)")
    log("phase B/C done.")


if __name__ == "__main__":
    main()
