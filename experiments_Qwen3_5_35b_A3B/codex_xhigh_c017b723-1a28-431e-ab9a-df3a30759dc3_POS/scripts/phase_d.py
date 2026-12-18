import csv, json, os, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, SCRIPT_DIR)
import common

PHASE_DIR = os.path.join(common.OUT_DIR, 'phase_d'); os.makedirs(PHASE_DIR, exist_ok=True)
FIT_SUBSAMPLE=200_000
VARIANTS=[('window0',0,0),('left0_right2',0,2),('left2_right0',2,0)]

def metrics(y_true,y_pred):
    d=classification_report(y_true,y_pred,digits=4,zero_division=0,output_dict=True)
    return d['accuracy'], d['macro avg']['f1-score'], d['weighted avg']['f1-score'], d

def build_context_lr(x,sids,wids,rows,left,right):
    blocks=left+right+1; fd=x.shape[1]
    out=np.zeros((len(rows),blocks*fd),dtype=np.float32)
    for k,i in enumerate(rows):
        si,wi=sids[i],wids[i]
        for rel in range(-left,right+1):
            j=i+rel
            if j<0 or j>=len(sids): continue
            if sids[j]!=si or wids[j]!=wi+rel: continue
            block=rel+left
            out[k,block*fd:(block+1)*fd]=x[j]
    return out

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

def main():
    common.log('loading...'); x,y,s,w=common.load_train(); fit,va=split(x,y); common.log(f'fit={len(fit)} val={len(va)}')
    cols=common.topk_columns(1); xr=x[:,cols]
    summary=os.path.join(PHASE_DIR,'phase_d_summary.csv'); rows=[]
    for name,left,right in VARIANTS:
        meta=os.path.join(PHASE_DIR,name,'meta.json')
        if os.path.exists(meta): common.log(f'skip {name}'); continue
        Xfit=build_context_lr(xr,s,w,fit,left,right); Xva=build_context_lr(xr,s,w,va,left,right)
        yp,d,e,acc,mf,wf=fit_eval(Xfit,y[fit],Xva,y[va])
        common.log(f'{name}: acc={acc:.4f} macro={mf:.4f} weighted={wf:.4f} dim={Xfit.shape[1]} ({e:.1f}s)')
        out=os.path.join(PHASE_DIR,name); os.makedirs(out,exist_ok=True)
        with open(os.path.join(out,'classification_report.txt'),'w',encoding='utf-8') as f: f.write(classification_report(y[va],yp,digits=4,zero_division=0))
        with open(os.path.join(out,'classification_report.json'),'w',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2)
        with open(meta,'w',encoding='utf-8') as f: json.dump({'phase':'D','variant':name,'left':left,'right':right,'feature_dim':int(Xfit.shape[1]),'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1),'fit_rows':int(len(fit)),'val_rows':int(len(va))},f,indent=2)
        rows.append({'variant':name,'left':left,'right':right,'feature_dim':int(Xfit.shape[1]),'val_accuracy':acc,'val_macro_f1':mf,'val_weighted_f1':wf,'elapsed_sec':round(e,1)})
    with open(summary,'w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['variant','left','right','feature_dim','val_accuracy','val_macro_f1','val_weighted_f1','elapsed_sec'])
        for r in rows: wr.writerow([r['variant'],r['left'],r['right'],r['feature_dim'],round(r['val_accuracy'],4),round(r['val_macro_f1'],4),round(r['val_weighted_f1'],4),r['elapsed_sec']])
    common.log('phase D done')

if __name__=='__main__': main()
