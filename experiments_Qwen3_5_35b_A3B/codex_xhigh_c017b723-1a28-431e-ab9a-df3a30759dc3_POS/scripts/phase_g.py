import csv, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, 'phase_g'); TEST_DIR = os.path.join(PHASE_DIR, 'test')
os.makedirs(TEST_DIR, exist_ok=True)
FIT_SUBSAMPLE=200_000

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

def save_test(variant, y_test, yp, extra):
    out=os.path.join(TEST_DIR, variant); os.makedirs(out,exist_ok=True)
    with open(os.path.join(out,'classification_report.txt'),'w',encoding='utf-8') as f: f.write(classification_report(y_test,yp,digits=4,zero_division=0))
    d=classification_report(y_test,yp,digits=4,zero_division=0,output_dict=True)
    with open(os.path.join(out,'classification_report.json'),'w',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2)
    with open(os.path.join(out,'meta.json'),'w',encoding='utf-8') as f: json.dump(extra,f,ensure_ascii=False,indent=2)
    return d

def e2_layer_stats(x):
    x=x.astype(np.float32).reshape(len(x), common.NUM_LAYERS, common.EXPERTS_PER_LAYER)
    s=x.sum(axis=2); mn=x.min(axis=2); mx=x.max(axis=2); mean=x.mean(axis=2)
    return np.stack([s,mn,mx,mean],axis=2).reshape(len(x), common.NUM_LAYERS*4)

def run_test_200k(variant, raw_train, raw_test, s,w, sidst,widst, fit,yfit,y_test, extra_note='', cols=None):
    out=os.path.join(TEST_DIR, variant, 'meta.json')
    if os.path.exists(out):
        common.log(f'skip test {variant}'); return
    t=time.time()
    Xfit=common.build_context_for_rows(raw_train,s,w,fit,window=2)
    Xte=common.build_context_for_rows(raw_test,sidst,widst,np.arange(len(y_test)),window=2)
    if cols is not None:
        Xfit=np.ascontiguousarray(Xfit[:,cols]); Xte=np.ascontiguousarray(Xte[:,cols])
    m=RandomForestClassifier(**common.RF_KWARGS); m.fit(Xfit,yfit); yp=m.predict(Xte); e=time.time()-t
    d=save_test(variant,y_test,yp,{'phase':'G_test','variant':variant,'feature_dim':int(Xfit.shape[1]),'window':2,'test_accuracy':d['accuracy'] if False else 0, 'extra_placeholder':True})
    # recompute d after save for metrics
    d=classification_report(y_test,yp,digits=4,zero_division=0,output_dict=True)
    acc=d['accuracy']; mf=d['macro avg']['f1-score']; wf=d['weighted avg']['f1-score']
    common.log(f'TEST {variant}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xfit.shape[1]} ({e:.1f}s)')
    with open(out,'w',encoding='utf-8') as f: json.dump({'phase':'G_test','variant':variant,'feature_dim':int(Xfit.shape[1]),'window':2,'test_accuracy':acc,'test_macro_f1':mf,'test_weighted_f1':wf,'elapsed_sec':round(e,1),'train_rows':int(len(fit)),'test_rows':int(len(y_test)),'note':extra_note},f,ensure_ascii=False,indent=2)

def run_fulltrain_champion(variant, raw_train, raw_test, s,w, sidst,widst, y_train, y_test, cols):
    out=os.path.join(TEST_DIR, variant, 'meta.json')
    if os.path.exists(out):
        common.log(f'skip fulltrain {variant}'); return
    common.log(f'building full-train context for {variant}...')
    t=time.time(); Xtr=common.build_context_for_rows(raw_train,s,w,np.arange(len(y_train)),window=2); common.log(f'fulltrain context {Xtr.shape} in {time.time()-t:.1f}s')
    Xte=common.build_context_for_rows(raw_test,sidst,widst,np.arange(len(y_test)),window=2)
    Xtr=np.ascontiguousarray(Xtr[:,cols]); Xte=np.ascontiguousarray(Xte[:,cols])
    t=time.time(); m=RandomForestClassifier(**common.RF_KWARGS); m.fit(Xtr,y_train); yp=m.predict(Xte); e=time.time()-t
    d=save_test(variant,y_test,yp,{'phase':'G_fulltrain','variant':variant,'feature_dim':int(Xtr.shape[1]),'test_accuracy':0})
    d=classification_report(y_test,yp,digits=4,zero_division=0,output_dict=True)
    acc=d['accuracy']; mf=d['macro avg']['f1-score']; wf=d['weighted avg']['f1-score']
    common.log(f'FULLTRAIN TEST {variant}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xtr.shape[1]} ({e:.1f}s)')
    with open(out,'w',encoding='utf-8') as f: json.dump({'phase':'G_fulltrain','variant':variant,'feature_dim':int(Xtr.shape[1]),'test_accuracy':acc,'test_macro_f1':mf,'test_weighted_f1':wf,'elapsed_sec':round(e,1),'train_rows':int(len(y_train)),'test_rows':int(len(y_test))},f,ensure_ascii=False,indent=2)

def main():
    common.log('loading...'); x,y,s,w=common.load_train(); xte,yte,ste,wte=common.load_test(); fit,va=split(x,y); common.log(f'fit={len(fit)} val={len(va)}')
    yfit=y[fit]
    # full1600 baseline (200k)
    run_test_200k('full1600', x, xte, s,w, ste,wte, fit,yfit,yte, extra_note='raw top-8 x window2, fit 200k')
    # E2 stats
    run_test_200k('e2_stats_w2_all', e2_layer_stats(x), e2_layer_stats(xte), s,w, ste,wte, fit,yfit,yte, extra_note='layer stats (sum/min/max/mean) x window2')
    # F top-N from RF importance
    order=np.load(os.path.join(common.OUT_DIR,'phase_f','f1_rf_importance_order.npy'))
    for n in (20,40,80):
        run_test_200k(f'f1_rf_top{n}', x, xte, s,w, ste,wte, fit,yfit,yte, cols=order[:n], extra_note=f'top-{n} features by RF importance')
    # Full-train champion: top-40 features
    run_fulltrain_champion('f1_rf_top40_fulltrain', x, xte, s,w, ste,wte, y, yte, order[:40])
    common.log('phase G done')

if __name__=='__main__': main()
