import ast, csv, json, os, sys, time
from collections import Counter

METAL_PKG = os.environ.get("XGB_METAL_PKG", "/Users/mikhail_d/projects/.local/xgboost-metal")
if os.path.isdir(METAL_PKG):
    sys.path.insert(0, METAL_PKG)

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24
WINDOW = 1

FIXED_PARAMS = dict(
    n_estimators=362, learning_rate=0.12895996591928752, max_depth=12,
    min_child_weight=14, subsample=0.9975999943243773,
    colsample_bytree=0.6197760004937094, reg_lambda=0.0015029519357500516,
    reg_alpha=0.16976903458606804,
)

FIT_SUBSAMPLE = 200_000

def log(msg): print(msg, flush=True)

def parse_feature_vector(raw):
    return [float(x) for x in (raw if isinstance(raw, list) else ast.literal_eval(raw))]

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

def build_context(f, meta, window=1):
    nr, fd = f.shape
    out = np.zeros((nr, (2*window+1)*fd), dtype=np.float32)
    sids = [int(s) if str(s).lstrip('-').isdigit() else -1 for s, _, _ in meta]
    wids = [int(w) if str(w).lstrip('-').isdigit() else -1 for _, w, _ in meta]
    for i in range(nr):
        for rel in range(-window, window+1):
            j = i + rel
            if j < 0 or j >= nr or sids[j] != sids[i] or wids[j] != wids[i] + rel:
                continue
            out[i, (rel+1)*fd:(rel+2)*fd] = f[j]
    return out

def hash_top2(x):
    e0 = x[:, 0::4]
    e1 = x[:, 1::4]
    lo = np.minimum(e0, e1)
    hi = np.maximum(e0, e1)
    return (lo * 60 + hi).astype(np.float32)

def hash_route(x, D):
    nr = x.shape[0]
    out = np.zeros((nr, D), dtype=np.float32)
    for j in range(x.shape[1]):
        h = j % D
        sign = 1.0 if ((j // D) % 2 == 0) else -1.0
        out[:, h] += x[:, j] * sign
    return out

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

def save_run(out_dir, d, y_true, y_pred, extra):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(y_true, y_pred, digits=4, zero_division=0))
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(extra, f, ensure_ascii=False, indent=2)

def main():
    build = xgb.build_info()
    log(f"=== xgboost-metal {xgb.__version__} backend={build.get('BACKEND')} device={build.get('METAL_DEVICE')} ===")
    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)
    le = LabelEncoder()
    y_all = le.fit_transform(np.concatenate([y_train, y_test]))
    y_train_enc = y_all[:len(y_train)]; y_test_enc = y_all[len(y_train):]

    counts = Counter(y_train)
    proxy = np.array(["__rare__" if counts[c] < 20 else c for c in y_train])
    idx = np.arange(len(y_train))
    tr_idx, va_idx = train_test_split(idx, test_size=0.1, random_state=42, stratify=proxy)
    log(f"train_90={len(tr_idx)} val={len(va_idx)}")

    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=FIT_SUBSAMPLE, random_state=42,
                                      stratify=np.array(["__rare__" if counts[c] < 20 else c for c in y_train[tr_idx]]))
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=FIT_SUBSAMPLE, replace=False)
    yfit = y_train_enc[tr_idx][sub_idx]
    yva = y_train_enc[va_idx]
    log(f"fit subsample={len(sub_idx)}")

    # PCA fitted on a random 200k subsample of raw 96-dim routes
    rng = np.random.default_rng(42)
    pca_idx = rng.choice(len(x_train), size=200_000, replace=False)
    scaler = StandardScaler().fit(x_train[pca_idx])
    Xs = scaler.transform(x_train[pca_idx])
    pca = PCA(n_components=32, random_state=42).fit(Xs)
    log(f"pca explained variance (32): {pca.explained_variance_ratio_.sum():.4f}")

    def pca_transform(x, n):
        return pca.transform(scaler.transform(x))[:, :n].astype(np.float32)

    # candidate feature builders: name -> (builder, D)
    candidates = [
        ("top2_w1", lambda: (x_train[:, [l*4+i for l in range(NUM_LAYERS) for i in (0,1)]].astype(np.float32),
                             x_test[:, [l*4+i for l in range(NUM_LAYERS) for i in (0,1)]].astype(np.float32))),
        ("e1_hash24", lambda: (hash_top2(x_train), hash_top2(x_test))),
        ("e4_hash32", lambda: (hash_route(x_train, 32), hash_route(x_test, 32))),
        ("e5_pca8", lambda: (pca_transform(x_train, 8), pca_transform(x_test, 8))),
        ("e5_pca16", lambda: (pca_transform(x_train, 16), pca_transform(x_test, 16))),
        ("e5_pca24", lambda: (pca_transform(x_train, 24), pca_transform(x_test, 24))),
        ("e5_pca32", lambda: (pca_transform(x_train, 32), pca_transform(x_test, 32))),
    ]

    summary = []
    base_metrics = None
    for name, builder in candidates:
        log(f"=== E candidate {name} ===")
        F_train, F_test = builder()
        D = F_train.shape[1]
        log(f"  per-token D={D}, building context +-1 ...")
        Cw_train = build_context(F_train, meta_train, WINDOW)
        Cw_test = build_context(F_test, meta_test, WINDOW)
        Xfit = Cw_train[tr_idx][sub_idx]
        Xva = Cw_train[va_idx]
        m, yp, d, elapsed, acc, mf, wf = fit_eval(Xfit, yfit, Xva, yva, len(le.classes_))
        out_dir = os.path.join(BASE, "phase_e", name)
        save_run(out_dir, d, yva, yp, {"phase": "E", "variant": name, "per_token_dim": D,
                                       "feature_dim": int(Xfit.shape[1]), "val_accuracy": acc,
                                       "val_macro_f1": mf, "val_weighted_f1": wf,
                                       "elapsed_sec": round(elapsed, 1), "fit_subsample": FIT_SUBSAMPLE,
                                       "backend": build.get("BACKEND")})
        summary.append({"variant": name, "per_token_dim": D, "feature_dim": int(Xfit.shape[1]),
                        "val_accuracy": acc, "val_macro_f1": mf, "val_weighted_f1": wf,
                        "elapsed_sec": round(elapsed, 1)})
        log(f"  {name} dim={Xfit.shape[1]} val acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} ({elapsed:.1f}s)")
        if name == "top2_w1":
            base_metrics = (acc, mf, wf)
        del F_train, F_test, Cw_train, Cw_test, Xfit, Xva

    with open(os.path.join(BASE, "summaries", "phase_e_summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "per_token_dim", "feature_dim", "val_accuracy", "val_macro_f1", "val_weighted_f1", "elapsed_sec"])
        w.writeheader()
        for s in summary:
            w.writerow(s)

    base_acc, base_mf, base_wf = base_metrics
    chosen = None
    for s in sorted([s for s in summary if s["variant"] != "top2_w1"], key=lambda z: z["feature_dim"]):
        if s["val_accuracy"] >= base_acc - 0.005 and s["val_weighted_f1"] >= base_wf - 0.005:
            chosen = s
            break
    if chosen is None:
        log("  no aggregation within 0.5pp; champion stays top2_w1 (144)")
        return
    log(f"  chosen minimal aggregation: {chosen['variant']} dim={chosen['feature_dim']}")

    # final champion full train -> test
    builder = dict(candidates)[chosen["variant"]]
    F_train, F_test = builder()
    Cw_train = build_context(F_train, meta_train, WINDOW)
    Cw_test = build_context(F_test, meta_test, WINDOW)
    t0 = time.time()
    sw_full = compute_sample_weight("balanced", y_train_enc)
    m = make_model(len(le.classes_))
    m.fit(Cw_train, y_train_enc, sample_weight=sw_full, verbose=False)
    fit_t = time.time() - t0
    t0 = time.time(); yp = m.predict(Cw_test); pred_t = time.time() - t0
    acc, mf, wf, d = metrics(y_test_enc, yp)
    out_dir = os.path.join(BASE, "phase_e", "champion")
    save_run(out_dir, d, y_test_enc, yp, {"phase": "E", "variant": "champion", "base": chosen["variant"],
                                           "per_token_dim": chosen["per_token_dim"], "feature_dim": int(Cw_test.shape[1]),
                                           "test_accuracy": acc, "test_macro_f1": mf, "test_weighted_f1": wf,
                                           "fit_sec": round(fit_t, 1), "predict_sec": round(pred_t, 1),
                                           "backend": build.get("BACKEND")})
    log(f"  champion test acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} (fit={fit_t:.1f}s predict={pred_t:.1f}s)")
    log("phase E done.")

if __name__ == "__main__":
    main()
