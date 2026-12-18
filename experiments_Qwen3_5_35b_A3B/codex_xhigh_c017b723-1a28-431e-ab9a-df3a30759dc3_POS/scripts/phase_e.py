import csv, json, os, sys, time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, 'phase_e'); os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE=200_000
WINDOW=2

def metrics(y_true,y_pred):
    d=classification_report(y_true,y_pred,digits=4,zero_division=0,output_dict=True)
    return d['accuracy'], d['macro avg']['f1-score'], d['weighted avg']['f1-score'], d

def fit_eval(Xfit,yfit,Xva,yva):
    m=RandomForestClassifier(**common.RF_KWARGS); t=time.time(); m.fit(Xfit,yfit); yp=m.predict(Xva); e=time.time()-t
    acc,mf,wf,d=metrics(yva,yp); return yp,d,e,acc,mf,wf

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

def e1_layer_hash(x):
    # [n, 320] -> [n, 40]; stable additive hash per layer over top-8 ids.
    x=x.astype(np.int64).reshape(len(x), common.NUM_LAYERS, common.EXPERTS_PER_LAYER)
    primes=np.arange(1, common.EXPERTS_PER_LAYER*2+1, 2, dtype=np.int64)
    h=(x * primes).sum(axis=2) % 1_000_003
    return h.astype(np.float32)

def e2_layer_stats(x):
    x=x.astype(np.float32).reshape(len(x), common.NUM_LAYERS, common.EXPERTS_PER_LAYER)
    s=x.sum(axis=2); mn=x.min(axis=2); mx=x.max(axis=2); mean=x.mean(axis=2)
    return np.stack([s,mn,mx,mean],axis=2).reshape(len(x), common.NUM_LAYERS*4)

def pca_transform(x_train,x_test,n):
    pca=PCA(n_components=n,random_state=42)
    pca.fit(x_train[:200000])
    return pca.transform(x_train).astype(np.float32), pca.transform(x_test).astype(np.float32)

def run_variant(name, raw_train, raw_test, s,w, sids_test,wids_test, fit,va,y):
    out=os.path.join(PHASE_DIR,name); meta=os.path.join(out,'meta.json')
    if os.path.exists(meta): common.log(f'skip {name}'); return
    Xfit=common.build_context_for_rows(raw_train,s,w,fit,window=WINDOW)
    Xva=common.build_context_for_rows(raw_train,s,w,va,window=WINDOW)
    yp,d,e,acc,mf,wf=fit_eval(Xfit,y[fit],Xva,y[va])
    common.log(f'{name}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xfit.shape[1]} ({e:.1f}s)')
    os.makedirs(out,exist_ok=True)
    with open(os.path.join(out,'classification_report.txt'),'w',encoding='utf-8') as f: f.write(classification_report(y[va],yp,digits=4,zero_division=0))
    with open(os.path.join(out,'classification_report.json'),'w',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2)
    with open(meta,'w',encoding='utf-8') as f: json.dump({'phase':'E','variant':name,'feature_dim':int(Xfit.shape[1]),'window':WINDOW,'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1),'fit_rows':int(len(fit)),'val_rows':int(len(va))},f,indent=2)

def main():
    common.log('loading...'); x,y,s,w=common.load_train(); xte,yte,ste,wte=common.load_test(); fit,va=split(x,y); common.log(f'fit={len(fit)} val={len(va)}')
    run_variant('e1_hash_layer', e1_layer_hash(x), e1_layer_hash(xte), s,w,ste,wte,fit,va,y)
    run_variant('e2_layer_stats', e2_layer_stats(x), e2_layer_stats(xte), s,w,ste,wte,fit,va,y)
    for n in (8,16,32):
        name=f'e5_pca{n}'
        if os.path.exists(os.path.join(PHASE_DIR,name,'meta.json')): common.log(f'skip {name}'); continue
        t=time.time(); tr,te=pca_transform(x,xte,n); common.log(f'{name} transform in {time.time()-t:.1f}s')
        run_variant(name, tr, te, s,w,ste,wte,fit,va,y)
    common.log('phase E done')

if __name__=='__main__': main()
