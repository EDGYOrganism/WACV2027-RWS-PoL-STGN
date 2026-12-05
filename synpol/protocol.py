from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
HERE=Path(__file__).resolve().parent
SCENARIOS=[f'T{i}' for i in range(1,7)]+['Sp1','Sp2','Sp4','Sp5','Sp6','Sp7','Sp8','Sp10']+[f'ST{i}' for i in range(1,15)]+['ST17','ST18','ST19']

def partitions(rows):
    clips=sorted({r['clip'] for r in rows});prefix=clips[:3 if len(clips)>=10 else 1]
    ids=np.flatnonzero([r['clip'] in prefix for r in rows])
    fit=np.zeros(len(rows),bool);cal=fit.copy()
    if len(prefix)>1:
        fit=np.array([r['clip'] in prefix[:-1] for r in rows]);cal=np.array([r['clip']==prefix[-1] for r in rows])
    else:
        split=max(1,int(.6*len(ids)));fit[ids[:split]]=True;cal[ids[split:]]=True
    return fit,cal

def threshold(scores,alpha=.05):
    s=np.sort(np.asarray(scores,dtype=float))
    if not len(s):return None
    # Upper empirical quantile with strict tie handling; no test labels.
    k=min(len(s)-1,int(np.ceil((len(s)+1)*(1-alpha)))-1)
    return float(np.nextafter(s[max(k,0)],np.inf))

def metrics(y,s,threshold_value):
    y=np.asarray(y);s=np.asarray(s);pos=y==1;neg=y==0
    out=dict(n=len(y),positive=int(pos.sum()),negative=int(neg.sum()),AUROC=None,AP=None)
    if pos.any() and neg.any():out.update(AUROC=float(roc_auc_score(y,s)),AP=float(average_precision_score(y,s)))
    if threshold_value is None:return dict(out,threshold=None,FPR=None,recall=None,precision=None,F1=None,BalAcc=None,TP=None,FP=None)
    pred=s>=threshold_value;tp=int((pred&pos).sum());fp=int((pred&neg).sum());fn=int((~pred&pos).sum())
    recall=tp/pos.sum() if pos.any() else None;fpr=fp/neg.sum() if neg.any() else None
    return dict(out,threshold=threshold_value,FPR=fpr,recall=recall,precision=tp/(tp+fp) if tp+fp else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,BalAcc=(recall+1-fpr)/2 if recall is not None and fpr is not None else None,TP=tp,FP=fp)
