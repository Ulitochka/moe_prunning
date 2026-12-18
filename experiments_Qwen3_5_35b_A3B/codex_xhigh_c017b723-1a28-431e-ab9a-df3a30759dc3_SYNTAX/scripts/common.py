import ast, csv, os, sys, time
import numpy as np

REPO = "/Users/mikhail_d/projects/moe_prunning"
DATA_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/syntax/2026_12_16-04_04_5528e3bbd3_Qwen_Qwen3.5-35B-A3B"
OUT_DIR = f"{REPO}/experiments_Qwen3_5_35b_A3B/codex_xhigh_c017b723-1a28-431e-ab9a-df3a30759dc3_SYNTAX"
TRAIN_CSV = f"{DATA_DIR}/word_routes_train.csv"
CACHE_DIR = "/private/tmp/moe_qwen35_syntax_cache"

FEATURE_COL = "topk_expert_ids"
LABEL_COL = "word_deprel"
EXPERTS_PER_LAYER = 8
NUM_LAYERS = 40
WINDOW = 2
BASE_DIM = EXPERTS_PER_LAYER * NUM_LAYERS
FULL_DIM = (2 * WINDOW + 1) * BASE_DIM
RARE_THRESHOLD = 20

CHAMPION_PARAMS = dict(
    n_estimators=362,
    learning_rate=0.12895996591928752,
    max_depth=12,
    min_child_weight=14,
    subsample=0.9975999943243773,
    colsample_bytree=0.6197760004937094,
    reg_lambda=0.0015029519357500516,
    reg_alpha=0.16976903458606804,
)


def log(msg):
    print(msg, flush=True)


def parse_feature_vector(raw):
    if isinstance(raw, list):
        return [float(x) for x in raw]
    return [float(x) for x in ast.literal_eval(raw)]


def _parse_train_csv():
    x, y, sids, wids = [], [], [], []
    t0 = time.time()
    with open(TRAIN_CSV, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rf = row.get(FEATURE_COL)
            rl = row.get(LABEL_COL)
            if rf in (None, "") or rl in (None, ""):
                continue
            x.append(parse_feature_vector(rf))
            y.append(str(rl))
            sid = row.get("sample_id", "")
            wid = row.get("word_idx", "")
            sids.append(int(sid) if str(sid).lstrip('-').isdigit() else -1)
            wids.append(int(wid) if str(wid).lstrip('-').isdigit() else -1)
    log(f"parsed {len(x)} rows in {time.time()-t0:.1f}s")
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=str)
    sids = np.asarray(sids, dtype=np.int64)
    wids = np.asarray(wids, dtype=np.int64)
    return x, y, sids, wids


def load_train(force_reload=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    xp = os.path.join(CACHE_DIR, "x_train.npy")
    yp = os.path.join(CACHE_DIR, "y_train.npy")
    sp = os.path.join(CACHE_DIR, "sids.npy")
    wp = os.path.join(CACHE_DIR, "wids.npy")
    if (not force_reload) and all(os.path.exists(p) for p in (xp, yp, sp, wp)):
        t0 = time.time()
        x = np.load(xp, mmap_mode=None)
        y = np.load(yp)
        sids = np.load(sp)
        wids = np.load(wp)
        log(f"loaded train cache in {time.time()-t0:.1f}s ({len(x)} rows)")
        return x, y, sids, wids
    x, y, sids, wids = _parse_train_csv()
    t0 = time.time()
    np.save(xp, x)
    np.save(yp, y)
    np.save(sp, sids)
    np.save(wp, wids)
    log(f"cache written in {time.time()-t0:.1f}s")
    return x, y, sids, wids


def build_context_for_rows(x, sids, wids, rows, window=WINDOW):
    fd = x.shape[1]
    out = np.zeros((len(rows), (2 * window + 1) * fd), dtype=np.float32)
    for k, i in enumerate(rows):
        si, wi = sids[i], wids[i]
        for rel in range(-window, window + 1):
            j = i + rel
            if j < 0 or j >= len(sids):
                continue
            if sids[j] != si or wids[j] != wi + rel:
                continue
            block = rel + window
            out[k, block * fd:(block + 1) * fd] = x[j]
    return out


def topk_columns(top_k):
    return np.asarray(
        [layer * EXPERTS_PER_LAYER + j for layer in range(NUM_LAYERS) for j in range(top_k)],
        dtype=np.int64,
    )
