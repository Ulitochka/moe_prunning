import ast, csv, json, os, time
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "syntax", "2026_03_16-04_14_073cb0965b_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(os.path.normpath(DATA_DIR), "word_routes_train.csv")
TEST_CSV = os.path.join(os.path.normpath(DATA_DIR), "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 4
NUM_LAYERS = 24
NUM_EXPERTS = 60

RF_KWARGS = dict(
    n_estimators=100, criterion="gini", max_depth=None,
    min_samples_split=2, min_samples_leaf=1, max_features="sqrt",
    class_weight="balanced", n_jobs=-1, random_state=42, verbose=0,
)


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
            raw_f = row.get(FEATURE_COL)
            raw_l = row.get(LABEL_COL)
            if raw_f in (None, "") or raw_l in (None, ""):
                continue
            x.append(parse_feature_vector(raw_f))
            y.append(str(raw_l))
            meta.append((row.get("sample_id", ""), row.get("word_idx", ""), row.get("word", "")))
    log(f"  loaded {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s")
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta


def build_context(x, meta, window=2):
    num_rows, feat_dim = x.shape
    out_dim = (2 * window + 1) * feat_dim
    cx = np.zeros((num_rows, out_dim), dtype=np.float32)
    sample_ids = [int(s) if str(s).lstrip('-').isdigit() else -1 for s, _, _ in meta]
    word_indices = [int(w) if str(w).lstrip('-').isdigit() else -1 for _, w, _ in meta]
    for i in range(num_rows):
        sid, wid = sample_ids[i], word_indices[i]
        for rel in range(-window, window + 1):
            j = i + rel
            if j < 0 or j >= num_rows:
                continue
            if sample_ids[j] != sid or word_indices[j] != wid + rel:
                continue
            block = rel + window
            cx[i, block * feat_dim:(block + 1) * feat_dim] = x[j]
    return cx


def topk_cols(k):
    return [layer * EXPERTS_PER_LAYER + i for layer in range(NUM_LAYERS) for i in range(k)]


def slice_topk_window(X_window, k):
    """X_window is context matrix over full 96 feats; slice top-k within each block."""
    per_block = NUM_LAYERS * EXPERTS_PER_LAYER
    cols = topk_cols(k)
    blocks = X_window.shape[1] // per_block
    out = []
    for b in range(blocks):
        base = b * per_block
        out.append(X_window[:, [base + c for c in cols]])
    return np.concatenate(out, axis=1)


def metrics(y_true, y_pred):
    d = classification_report(y_true, y_pred, digits=4, zero_division=0, output_dict=True)
    return {
        "accuracy": d["accuracy"],
        "macro_f1": d["macro avg"]["f1-score"],
        "weighted_f1": d["weighted avg"]["f1-score"],
    }, d


def save_run(name, report_dict, y_true, y_pred, elapsed, extra):
    out_dir = os.path.join(BASE, "phase_a", name)
    os.makedirs(out_dir, exist_ok=True)
    txt = classification_report(y_true, y_pred, digits=4, zero_division=0)
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt)
    with open(os.path.join(out_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)
    meta = {"variant": name, "elapsed_sec": round(elapsed, 1)}
    meta.update(extra)
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return out_dir


def stratified_split(y, test_size=0.1, seed=42):
    counts = Counter(y)
    proxy = np.array(["__rare__" if counts[c] < 20 else c for c in y])
    idx = np.arange(len(y))
    tr_idx, va_idx = train_test_split(idx, test_size=test_size, random_state=seed, stratify=proxy)
    return tr_idx, va_idx


def main():
    log("=== Load syntax data ===")
    x_train, y_train, meta_train = load_csv(TRAIN_CSV)
    x_test, y_test, meta_test = load_csv(TEST_CSV)

    tr_idx, va_idx = stratified_split(y_train)
    log(f"val split: train={len(tr_idx)} val={len(va_idx)}")

    summary_rows = []

    # A0 baseline reproduction
    log("=== A0 baseline (top-4, window=2, 480) ===")
    t0 = time.time()
    X_train_full = build_context(x_train, meta_train, window=2)
    X_test_full = build_context(x_test, meta_test, window=2)
    rf = RandomForestClassifier(**RF_KWARGS)
    rf.fit(X_train_full, y_train)
    y_pred = rf.predict(X_test_full)
    elapsed = time.time() - t0
    rep, repd = metrics(y_test, y_pred)
    save_run("baseline", repd, y_test, y_pred, elapsed, {"feature_dim": 480})
    log(f"  baseline acc={rep['accuracy']:.4f} macroF1={rep['macro_f1']:.4f} weightedF1={rep['weighted_f1']:.4f} ({elapsed:.1f}s)")
    summary_rows.append(("baseline", "baseline top-4 window2", 480, rep, elapsed))

    # A1 diagnostics
    log("=== A1 diagnostics ===")
    cm = confusion_matrix(y_test, y_pred, labels=sorted(set(y_test)))
    per_class = repd
    worst = sorted(
        ((k, v["recall"]) for k, v in per_class.items() if k not in ("accuracy", "macro avg", "weighted avg")),
        key=lambda kv: kv[1],
    )[:15]
    lines = [
        "# Phase A1 diagnostics (syntax/deprel)",
        "",
        "## Per-class recall (worst 15)",
        "| label | recall |",
        "|---|---|",
    ]
    for label, recall in worst:
        lines.append(f"| {label} | {recall:.4f} |")
    lines += ["", "## Overall", f"- accuracy: {rep['accuracy']:.4f}",
              f"- macro-F1: {rep['macro_f1']:.4f}", f"- weighted-F1: {rep['weighted_f1']:.4f}"]
    with open(os.path.join(BASE, "reports", "report_phase_a_diagnostics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(f"  worst classes: {[(l, round(r,3)) for l,r in worst[:5]]}")

    # A3 feature grid (top-k x window) on RF
    log("=== A3 feature grid (top-k x window, RF default) ===")
    X_val = None
    feature_specs = [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2)]
    best_spec = None
    best_val = -1.0
    for window in sorted({w for _, w in feature_specs}):
        log(f"  building context window={window} ...")
        Xw_train = build_context(x_train, meta_train, window=window)
        Xw_test = build_context(x_test, meta_test, window=window)
        Xw_tr = Xw_train[tr_idx]
        Xw_va = Xw_train[va_idx]
        for k in [kk for kk, ww in feature_specs if ww == window]:
            Xtr = slice_topk_window(Xw_tr, k)
            Xva = slice_topk_window(Xw_va, k)
            name = f"top{k}_w{window}"
            t0 = time.time()
            m = RandomForestClassifier(**RF_KWARGS)
            m.fit(Xtr, y_train[tr_idx])
            yp = m.predict(Xva)
            elapsed = time.time() - t0
            r, rd = metrics(y_train[va_idx], yp)
            save_run(f"feature_grid/{name}", rd, y_train[va_idx], yp, elapsed, {"feature_dim": int(Xtr.shape[1])})
            log(f"  {name} dim={Xtr.shape[1]} val acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} weightedF1={r['weighted_f1']:.4f} ({elapsed:.1f}s)")
            summary_rows.append((f"feature_{name}", f"top-{k} window={window}", int(Xtr.shape[1]), r, elapsed))
            if r["weighted_f1"] > best_val:
                best_val = r["weighted_f1"]
                best_spec = (k, window, name)
        del Xw_train, Xw_test, Xw_tr, Xw_va

    log(f"  best feature spec on val: {best_spec} weightedF1={best_val:.4f}")

    # A2 classifier comparison on best feature spec
    log("=== A2 classifier comparison on best spec ===")
    k, window, spec_name = best_spec
    Xw_train = build_context(x_train, meta_train, window=window)
    Xw_test = build_context(x_test, meta_test, window=window)
    Xtr = slice_topk_window(Xw_train[tr_idx], k)
    Xva = slice_topk_window(Xw_train[va_idx], k)

    models = {
        "rf_default": RandomForestClassifier(**RF_KWARGS),
        "rf_leaf2": RandomForestClassifier(**{**RF_KWARGS, "min_samples_leaf": 2}),
        "rf_depth32": RandomForestClassifier(**{**RF_KWARGS, "max_depth": 32}),
        "histgb": HistGradientBoostingClassifier(max_iter=200, random_state=42),
    }
    model_grid = []
    for mname, model in models.items():
        t0 = time.time()
        model.fit(Xtr, y_train[tr_idx])
        yp = model.predict(Xva)
        elapsed = time.time() - t0
        r, rd = metrics(y_train[va_idx], yp)
        save_run(f"model_grid/{mname}", rd, y_train[va_idx], yp, elapsed, {"feature_dim": int(Xtr.shape[1])})
        log(f"  {mname} val acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} weightedF1={r['weighted_f1']:.4f} ({elapsed:.1f}s)")
        model_grid.append((mname, r, elapsed))
        summary_rows.append((f"model_{mname}", f"model {mname} on {spec_name}", int(Xtr.shape[1]), r, elapsed))

    # LogReg on a stratified subsample of train_90 for tractability
    log("=== A2 logistic regression (subsample 250k) ===")
    try:
        sub_idx, _ = train_test_split(np.arange(len(tr_idx)), train_size=250000, random_state=42,
                                      stratify=y_train[tr_idx])
    except ValueError:
        sub_idx = np.random.default_rng(42).choice(len(tr_idx), size=250000, replace=False)
    t0 = time.time()
    lr = LogisticRegression(solver="saga", max_iter=100, class_weight="balanced", n_jobs=-1, random_state=42)
    lr.fit(Xtr[sub_idx], y_train[tr_idx][sub_idx])
    yp = lr.predict(Xva)
    elapsed = time.time() - t0
    r, rd = metrics(y_train[va_idx], yp)
    save_run("model_grid/logreg_saga_250k", rd, y_train[va_idx], yp, elapsed, {"feature_dim": int(Xtr.shape[1]), "train_rows": 250000})
    log(f"  logreg_saga_250k val acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} weightedF1={r['weighted_f1']:.4f} ({elapsed:.1f}s)")
    summary_rows.append(("model_logreg_saga_250k", "LogReg saga on 250k", int(Xtr.shape[1]), r, elapsed))

    # A4 champion on test
    log("=== A4 champion on test ===")
    best_model_name = max(model_grid, key=lambda t: t[1]["weighted_f1"])[0]
    champion = models[best_model_name]
    t0 = time.time()
    champion.fit(Xtr, y_train[tr_idx])  # refit on train_90
    # actually use full train for final champion
    champion.fit(slice_topk_window(Xw_train, k), y_train)
    Xte = slice_topk_window(Xw_test, k)
    yp = champion.predict(Xte)
    elapsed = time.time() - t0
    r, rd = metrics(y_test, yp)
    save_run("champion", rd, y_test, yp, elapsed, {"feature_dim": int(Xte.shape[1]), "model": best_model_name, "spec": spec_name})
    log(f"  champion {best_model_name}/{spec_name} test acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} weightedF1={r['weighted_f1']:.4f} ({elapsed:.1f}s)")

    with open(os.path.join(BASE, "summaries", "phase_a_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "description", "feature_dim", "accuracy", "macro_f1", "weighted_f1", "elapsed_sec"])
        for name, desc, dim, r, el in summary_rows:
            w.writerow([name, desc, dim, round(r["accuracy"], 4), round(r["macro_f1"], 4), round(r["weighted_f1"], 4), round(el, 1)])
    log("Phase A finished.")


if __name__ == "__main__":
    main()
