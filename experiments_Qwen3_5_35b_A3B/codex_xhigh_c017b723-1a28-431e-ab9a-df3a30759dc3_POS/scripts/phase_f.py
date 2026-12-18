import csv, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, 'phase_f'); os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE=200_000
TOPN=[20,40,80,120,200,300]

def metrics(y_true,y_pred):
    d=classification_report(y_true,y_pred,digits=4,zero_division=0,output_dict=True)
    return d['accuracy'], d['macro avg']['f1-score'], d['weighted avg']['f1-score'], d

def split(x,y):
    idx=np.arange(len(y)); tr,va=train_test_split(idx,test_size=0.1,random_state=42,stratify=y)
    sub,_=train_test_split(np.arange(len(tr)),train_size=FIT_SUBSAMPLE,random_state=42,stratify=y[tr]); fit=np.sort(tr[sub])
    present=set(y[fit].tolist())
    for c in np.unique(y):
        if c in present: continue
        cand=np.where(y==c)[0]; cand=cand[~np.isin(cand,fit)]
        if len(cand)==0: continue
        fit=np.append(fit,cand[0]); va=va[va!=cand[0]]; present.add(c)
    return np.unique(fit), va

def main():
    common.log('loading...'); x,y,s,w=common.load_train(); fit,va=split(x,y); common.log(f'fit={len(fit)} val={len(va)}')
    common.log('building full context window=2 (8000 dims)...')
    t=time.time(); Xfit=common.build_context_for_rows(x,s,w,fit,window=2); common.log(f'Xfit built {Xfit.shape} in {time.time()-t:.1f}s')
    t=time.time(); Xva=common.build_context_for_rows(x,s,w,va,window=2); common.log(f'Xva built {Xva.shape} in {time.time()-t:.1f}s')
    imp_path=os.path.join(PHASE_DIR,'f1_rf_importance_order.npy')
    if not os.path.exists(imp_path):
        common.log('fitting RF on full 8000 dims for importance...')
        m=RandomForestClassifier(**common.RF_KWARGS); t=time.time(); m.fit(Xfit,y[fit]); common.log(f'importance fit done in {time.time()-t:.1f}s')
        order=np.argsort(m.feature_importances_)[::-1].astype(np.int64); np.save(imp_path,order)
    else:
        order=np.load(imp_path)
    common.log('importance order head '+','.join(str(int(v)) for v in order[:20]))
    summary=os.path.join(PHASE_DIR,'phase_f_summary.csv'); rows=[]
    for n in TOPN:
        meta=os.path.join(PHASE_DIR,f'f1_rf_top{n}','meta.json')
        if os.path.exists(meta): common.log(f'skip top{n}'); continue
        cols=order[:n]
        Xt=np.ascontiguousarray(Xfit[:,cols]); Xv=np.ascontiguousarray(Xva[:,cols])
        t=time.time(); m=RandomForestClassifier(**common.RF_KWARGS); m.fit(Xt,y[fit]); yp=m.predict(Xv); e=time.time()-t
        d=classification_report(y[va],yp,digits=4,zero_division=0,output_dict=True); acc=d['accuracy']; mf=d['macro avg']['f1-score']; wf=d['weighted avg']['f1-score']
        common.log(f'f1_rf_top{n}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={n} ({e:.1f}s)')
        out=os.path.join(PHASE_DIR,f'f1_rf_top{n}'); os.makedirs(out,exist_ok=True)
        with open(os.path.join(out,'classification_report.txt'),'w',encoding='utf-8') as f: f.write(classification_report(y[va],yp,digits=4,zero_division=0))
        with open(os.path.join(out,'classification_report.json'),'w',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2)
        with open(meta,'w',encoding='utf-8') as f: json.dump({'phase':'F','variant':f'f1_rf_top{n}','feature_dim':int(n),'window':2,'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1),'fit_rows':int(len(fit)),'val_rows':int(len(va))},f,indent=2)
        rows.append({'variant':f'f1_rf_top{n}','method':'rf_importance','feature_dim':n,'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1)})
    with open(summary,'w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['variant','method','feature_dim','val_accuracy','val_macro_f1','val_weighted_f1','elapsed_sec'])
        for r in rows: wr.writerow([r['variant'],r['method'],r['feature_dim'],round(r['val_accuracy'],4),round(r['val_macro_f1'],4),round(r['val_weighted_f1'],4),r['elapsed_sec']])
    common.log('phase F done')

if __name__=='__main__': main()
