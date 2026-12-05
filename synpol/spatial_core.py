"""Spatial neighbourhood features and the frozen class-conditional reference bank.

Used online by spatial_memory.SpatialMemory. Labels are never read here.
"""
from collections import defaultdict
import numpy as np
from sklearn.neighbors import NearestNeighbors

def clean(nodes):
    kept=[]
    for n in nodes:
        duplicate=False
        for m in kept:
            a=np.asarray(n['bbox']);b=np.asarray(m['bbox'])
            inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
            union=np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter
            e=np.asarray(n['emb']);f=np.asarray(m['emb'])
            if n['cls']==m['cls'] and inter/max(union,1e-9)>.95 and e@f/max(np.linalg.norm(e)*np.linalg.norm(f),1e-9)>.995:
                duplicate=True;break
        if not duplicate:kept.append(n)
    return kept

def geometry(n):
    b=np.asarray(n['bbox'],float)/[1920,1080,1920,1080]
    return np.r_[(b[:2]+b[2:])/2,b[2:]-b[:2]]

def relation(a,b):
    ca,cb=geometry(a),geometry(b)
    aa=np.asarray(a['bbox'],float);bb=np.asarray(b['bbox'],float)
    inter=np.prod(np.maximum(0,np.minimum(aa[2:],bb[2:])-np.maximum(aa[:2],bb[:2])))
    area_a=max(np.prod(aa[2:]-aa[:2]),1);area_b=max(np.prod(bb[2:]-bb[:2]),1)
    # Translation-invariant geometry, directed containment and scale ratios.
    return np.r_[(cb[:2]-ca[:2])/np.maximum(ca[2:],.03),
                 np.log(np.maximum(cb[2:],.005)/np.maximum(ca[2:],.005)),
                 inter/area_a,inter/area_b,inter/(area_a+area_b-inter)]

def features(rows):
    projection=np.random.default_rng(20260909).normal(size=(512,16))/4
    streams={k:[] for k in ['position','appearance','ego','edges','contact','shuffled']}
    contact=[];visible=[]
    for row in rows:
        nd=clean(row['nodes']);visible.append(bool(nd))
        own=[];apps=[]
        for n in nd:
            e=np.asarray(n['emb'],float);e=e/max(np.linalg.norm(e),1e-8)
            own.append(geometry(n));apps.append(np.r_[geometry(n),.3*(e@projection)])
        pos=[];app=[];ego=[];edge=[];shuffled=[];strength=0
        for i,n in enumerate(nd):
            pos.append((n['cls'],own[i]));app.append((n['cls'],apps[i]))
            msgs=[]
            for j,m in enumerate(nd):
                if i==j:continue
                rel=relation(n,m)
                # Local graph includes overlap or <=120-pixel box separation.
                a=np.asarray(n['bbox']);b=np.asarray(m['bbox'])
                gap=np.maximum(0,np.maximum(a[:2]-b[2:],b[:2]-a[2:]))
                if np.linalg.norm(gap)>120:continue
                key=n['cls']+'>'+m['cls']
                edge.append((key,rel))
                # Control removes observed partner geometry, keeps class pair and own geometry.
                shuffled.append((key,np.r_[own[i],own[i][:3]]))
                onehot=[float(m['cls']==c) for c in ['person','vehicle','object']]
                msgs.append(np.r_[rel,onehot])
                strength=max(strength,float(max(rel[-3:])))
            if msgs:
                v=np.asarray(msgs)
                ego.append((n['cls'],np.r_[apps[i],v.mean(0),np.sqrt((v*v).mean(0)),len(v)/4]))
            else:ego.append((n['cls'],np.r_[apps[i],np.zeros(21)]))
        streams['position'].append(pos);streams['appearance'].append(app)
        streams['ego'].append(ego);streams['edges'].append(edge)
        streams['shuffled'].append(shuffled)
        streams['contact'].append([('scene',np.array([strength]))])
        contact.append(strength)
    return streams,np.asarray(contact),np.asarray(visible)

def bank_score(frames,fit):
    """Class-conditional normal kNN. Scaling and references use fitting only."""
    grouped=defaultdict(list);queries=defaultdict(list)
    for i,items in enumerate(frames):
        for key,v in items:
            queries[key].append((i,v))
            if fit[i]:grouped[key].append((i,v))
    out=np.zeros(len(frames));audit={}
    for key,items in queries.items():
        train=grouped.get(key,[])
        if len(train)<4:
            # Unsupported types provide no evidence, rather than arbitrary novelty.
            audit[key]={'support':len(train)};continue
        x=np.array([v for _,v in train]); idx=np.linspace(0,len(x)-1,min(1024,len(x)),dtype=int);x=x[idx]
        # A floor prevents tiny fitting jitter from dominating the metric.
        scale=np.maximum(np.std(x,axis=0),.05)
        x=x/scale
        nsplit=max(2,int(.8*len(x)))
        inner=x[:nsplit];held=x[nsplit:]
        model=NearestNeighbors(n_neighbors=1,n_jobs=1).fit(inner)
        d=model.kneighbors(held)[0][:,0] if len(held) else np.array([1.])
        normal_scale=max(float(np.quantile(d,.95)),.5)
        model.fit(x)
        q=np.array([v for _,v in items])/scale
        distance=model.kneighbors(q)[0][:,0]/normal_scale
        for (i,_),v in zip(items,distance):out[i]=max(out[i],float(v))
        audit[key]={'support':len(train),'reference':len(x),'normal_scale':normal_scale}
    return out,audit

def squash(x):return 1-np.exp(-np.maximum(x,0))
def rank_excess(s,reference):
    """Smooth upper-tail evidence, fit-only scale; no evaluation quantiles."""
    if not len(reference):return np.zeros(len(s))
    q=float(np.quantile(reference,.95));scale=max(float(np.quantile(reference,.95)-np.quantile(reference,.5)),.05)
    return squash(np.maximum(0,s-q)/scale)
