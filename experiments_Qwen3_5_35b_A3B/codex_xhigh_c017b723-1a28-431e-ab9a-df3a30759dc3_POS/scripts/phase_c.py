import csv, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, 'phase_c'); os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE=200_000
K_LIST=[1,2,3,4,6,8,12,16]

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

def layer_rank():
    p=os.path.join(common.OUT_DIR,'phase_a','phase_a1_summary.csv')
    rows=[]
    with open(p,newline='') as f:
        for r in csv.DictReader(f):
            rows.append((int(r['layer']), float(r['accuracy'])))
    rows.sort(key=lambda t:(-t[1], t[0]))
    return [layer for layer,_ in rows]

def main():
    common.log('loading...'); x,y,s,w=common.load_train(); fit,va=split(x,y); common.log(f'fit={len(fit)} val={len(va)}')
    ranked=layer_rank(); common.log('layer ranking 0-based: '+','.join(str(v) for v in ranked))
    summary_path=os.path.join(PHASE_DIR,'phase_c_summary.csv'); rows=[]
    for k in K_LIST:
        meta=os.path.join(PHASE_DIR,f'layers_top{k}','meta.json')
        if os.path.exists(meta):
            common.log(f'skip top{k} layers'); continue
        layers=ranked[:k]
        cols=np.concatenate([common.layer_expert_columns(l) for l in layers])
        xr=x[:,cols]
        Xfit=common.build_context_for_rows(xr,s,w,fit,window=1)
        Xva=common.build_context_for_rows(xr,s,w,va,window=1)
        yp,d,e,acc,mf,wf=fit_eval(Xfit,y[fit],Xva,y[va])
        common.log(f'layers_top{k}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xfit.shape[1]} layers={[l+1 for l in layers]} ({e:.1f}s)')
        out=os.path.join(PHASE_DIR,f'layers_top{k}'); os.makedirs(out,exist_ok=True)
        with open(os.path.join(out,'classification_report.txt'),'w',encoding='utf-8') as f: f.write(classification_report(y[va],yp,digits=4,zero_division=0))
        with open(os.path.join(out,'classification_report.json'),'w',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2)
        with open(meta,'w',encoding='utf-8') as f: json.dump({'phase':'C','variant':f'layers_top{k}','feature_dim':int(Xfit.shape[1]),'window':1,'layers_1based':[l+1 for l in layers],'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1),'fit_rows':int(len(fit)),'val_rows':int(len(va))},f,indent=2)
        rows.append({'variant':f'layers_top{k}','n_layers':k,'feature_dim':int(Xfit.shape[1]),'layers_1based':';'.join(str(l+1) for l in layers),'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1)})
    with open(summary_path,'w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['variant','n_layers','feature_dim','layers_1based','val_accuracy','val_macro_f1','val_weighted_f1','elapsed_sec'])
        for r in rows: wr.writerow([r['variant'],r['n_layers'],r['feature_dim'],r['layers_1based'],round(r['val_accuracy'],4),round(r['val_macro_f1'],4),round(r['val_weighted_f1'],4),r['elapsed_sec']])
    common.log('phase C done')

if __name__=='__main__': main()
