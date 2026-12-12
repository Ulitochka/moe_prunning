import ast, csv, json, os, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(BASE), "pos", "2026_03_15-07_54_0818173868_Qwen_Qwen1.5-MoE-A2.7B")
TRAIN_CSV = os.path.join(DATA_DIR, "word_routes_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "word_routes_test.csv")
FEATURE_COL = "topk_expert_ids"; LABEL_COL = "word_upos"
RF_KWARGS = dict(n_estimators=100, criterion="gini", max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", class_weight="balanced",
                 n_jobs=-1, random_state=42, verbose=0)

def parse_feature_vector(raw):
    if isinstance(raw, list): return [float(x) for x in raw]
    return [float(x) for x in ast.literal_eval(raw)]

def load_csv(path):
    x,y,meta=[],[],[]
    t0=time.time()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rf, rl = row.get(FEATURE_COL), row.get(LABEL_COL)
            if rf in (None,"") or rl in (None,""): continue
            x.append(parse_feature_vector(rf)); y.append(str(rl))
            meta.append((row.get("sample_id",""), row.get("word_idx",""), row.get("word","")))
    print(f"  loaded {len(x)} rows from {os.path.basename(path)} in {time.time()-t0:.1f}s", flush=True)
    return np.asarray(x, dtype=np.float32), np.asarray(y, dtype=str), meta

def build_context(x, meta, window=2):
    nr, fd = x.shape; out = np.zeros((nr, (2*window+1)*fd), dtype=np.float32)
    sids=[]; wids=[]
    for s,w,_ in meta:
        sids.append(int(s) if str(s).lstrip('-').isdigit() else -1)
        wids.append(int(w) if str(w).lstrip('-').isdigit() else -1)
    for i in range(nr):
        for rel in range(-window, window+1):
            j=i+rel
            if j<0 or j>=nr: continue
            if sids[j]!=sids[i] or wids[j]!=wids[i]+rel: continue
            b=rel+window; out[i, b*fd:(b+1)*fd]=x[j]
    return out

def run(name, Xtr, Xte, ytr, yte, desc):
    out_dir=os.path.join(BASE,"phase_ef",name); os.makedirs(out_dir, exist_ok=True)
    t0=time.time(); m=RandomForestClassifier(**RF_KWARGS); m.fit(Xtr,ytr); yp=m.predict(Xte); el=time.time()-t0
    js=classification_report(yte,yp,digits=4,zero_division=0,output_dict=True)
    txt=classification_report(yte,yp,digits=4,zero_division=0)
    open(os.path.join(out_dir,"classification_report.txt"),"w").write(txt)
    json.dump(js, open(os.path.join(out_dir,"classification_report.json"),"w"), ensure_ascii=False, indent=2)
    acc=js["accuracy"]; mf1=js["macro avg"]["f1-score"]; wf1=js["weighted avg"]["f1-score"]
    json.dump({"variant":desc,"feature_dim":int(Xtr.shape[1]),"elapsed_sec":round(el,1),
               "accuracy":acc,"macro_f1":mf1,"weighted_f1":wf1}, open(os.path.join(out_dir,"meta.json"),"w"), indent=2)
    print(f"  -> {name} acc={acc:.4f} macroF1={mf1:.4f} weightedF1={wf1:.4f} dim={Xtr.shape[1]} ({el:.1f}s)", flush=True)
    return acc,mf1,wf1

def main():
    x_train,y_train,meta_train=load_csv(TRAIN_CSV); x_test,y_test,meta_test=load_csv(TEST_CSV)
    print("Building full context window=2...", flush=True)
    Xtr=build_context(x_train,meta_train,2); Xte=build_context(x_test,meta_test,2)
    print("Fitting baseline RF for importances...", flush=True)
    rf=RandomForestClassifier(**RF_KWARGS); rf.fit(Xtr,y_train)
    order=np.argsort(rf.feature_importances_)[::-1]
    np.save(os.path.join(BASE, "summaries", "f_importance_order.npy"), order)
    print("top20 indices:", order[:20].tolist(), flush=True)
    for n in (5,6,7):
        cols=order[:n]
        run(f"f_top{n:02d}", Xtr[:,cols], Xte[:,cols], y_train, y_test, f"RF importance top-{n} (full 480)")
    print("done.", flush=True)

if __name__=="__main__": main()
