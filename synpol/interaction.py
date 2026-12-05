"""Appearance-conditioned interaction survival over a causal proximity graph.

Tracklets use motion and appearance with one-to-one assignment. Completed
visits store an appearance prototype, the mean appearance of actual graph
neighbours, and duration. Retrieval conditions expected duration on both
endpoints, avoiding hard cross-day gallery IDs. Ground truth is never read.
"""
from dataclasses import dataclass,field
import numpy as np
from scipy.optimize import linear_sum_assignment

@dataclass
class Visit:
    cls: str
    start: float
    last: float
    xy: np.ndarray
    velocity: np.ndarray
    appearance: np.ndarray
    n: int=1
    companion: np.ndarray=field(default_factory=lambda:np.zeros(512))
    ncomp: int=0
    maxdegree: int=0
    edge_start: float|None=None
    edge_last: float|None=None
    def proto(self):
        return self.appearance/max(np.linalg.norm(self.appearance),1e-8)
    def context(self):
        return self.companion/max(np.linalg.norm(self.companion),1e-8)

class InteractionSurvival:
    def __init__(self, mode='graph', gap=1800, bandwidth=.05):
        self.mode=mode
        self.gap=gap
        self.bandwidth=bandwidth
        self.active={}
        self.bank=[]
        self.nextid=0
        self.clip=None
        self.learn=True
        self.completed=[]
    def close(self,k):
        v=self.active.pop(k)
        duration=v.last-v.start
        if self.learn and duration>0:
            self.bank.append(dict(cls=v.cls,appearance=v.proto().copy(),
                companion=v.context().copy(),ncomp=v.ncomp,degree=v.maxdegree,
                clip=self.clip,duration=duration,edge_duration=0 if v.edge_start is None else v.last-v.edge_start))
        self.completed.append((duration,v.ncomp,v.cls))
    def boundary(self,clip,learn):
        if self.clip!=clip:
            for k in list(self.active):self.close(k)
            self.clip=clip
        self.learn=learn
    def step(self,ts,clip,nodes,edges,learn=True):
        self.boundary(clip,learn)
        for k in list(self.active):
            if ts-self.active[k].last>self.gap:self.close(k)
        keys=list(self.active)
        assigned={}
        if keys and nodes:
            cost=np.full((len(keys),len(nodes)),1e6)
            for a,k in enumerate(keys):
                v=self.active[k]
                dt=ts-v.last
                predicted=v.xy+v.velocity*dt
                for b,nd in enumerate(nodes):
                    if v.cls!=nd['cls']:continue
                    dist=np.linalg.norm(predicted-np.asarray(nd['xy']))
                    sim=float(v.proto()@nd['emb'])
                    if dist<.35:
                        cost[a,b]=dist+.12*(1-sim)
            aa,bb=linear_sum_assignment(cost)
            for a,b in zip(aa,bb):
                if cost[a,b]<.5:assigned[b]=keys[a]
        for i,nd in enumerate(nodes):
            xy=np.asarray(nd['xy'])
            if i not in assigned:
                k=self.nextid;self.nextid+=1
                assigned[i]=k
                self.active[k]=Visit(nd['cls'],ts,ts,xy,np.zeros(2),nd['emb'].copy())
            else:
                v=self.active[assigned[i]]
                dt=max(ts-v.last,1)
                v.velocity=.5*v.velocity+.5*(xy-v.xy)/dt
                v.xy=xy;v.last=ts
                # Exclude partial border crops from the running prototype;
                # they have little identity evidence and polluted the gallery.
                b=nd['bbox']
                if b[0]>1 and b[2]<1919 and b[1]>1 and b[3]<1079:
                    v.appearance=(v.appearance*v.n+nd['emb'])/(v.n+1)
                    v.n+=1
        neighbours=[[] for _ in nodes]
        if self.mode!='no_edges':
            for i,j in edges:
                neighbours[i].append(j);neighbours[j].append(i)
        for i,ns in enumerate(neighbours):
            v=self.active[assigned[i]]
            if ns:
                message=np.mean([self.active[assigned[j]].proto() for j in ns],axis=0)
                v.companion=(v.companion*v.ncomp+message)/(v.ncomp+1)
                v.ncomp+=1
                v.maxdegree=max(v.maxdegree,len(ns))
                if v.edge_start is None:v.edge_start=ts
                v.edge_last=ts
        scores=[]
        for i,nd in enumerate(nodes):
            v=self.active[assigned[i]]
            age=ts-v.start
            if self.mode!='node' and v.ncomp==0:
                scores.append(0.);continue
            refs=[b for b in self.bank if b['cls']==v.cls and
                  (self.mode=='node' or b['ncomp']>0)]
            if len(refs)<2 or age<=0:
                scores.append(0.);continue
            ds=np.array([1-np.dot(v.proto(),b['appearance']) for b in refs])
            if self.mode in ('graph','edge_age','edge_age_shuffled','edge_age_residual','edge_age_supported','edge_age_supported_shuffled'):
                context_refs=refs
                if self.mode.endswith('shuffled'):
                    order=np.random.default_rng(0).permutation(len(refs))
                    context_refs=[refs[j] for j in order]
                ds+=np.array([1-np.dot(v.context(),b['companion']) for b in context_refs])
            elif self.mode in ('count','edge_age_count'):
                ds+=np.array([abs(v.maxdegree-b['degree'])*.2 for b in refs])
            near=ds<=ds.min()+self.bandwidth
            if self.mode.startswith('edge_age_supported') and len({b['clip'] for b,keep in zip(refs,near) if keep})<2:
                scores.append(0.);continue
            durations=np.array([b['edge_duration'] if self.mode.startswith('edge_age') else b['duration'] for b in refs])[near]
            expected=np.quantile(durations,.9)
            observed=ts-v.edge_start if self.mode.startswith('edge_age') else age
            # One sampling-gap tolerance, followed by a smooth survival tail.
            excess=max(0.,observed-expected-300)
            score=float(1-np.exp(-excess/max(.25*expected,300)))
            if self.mode in ('edge_age_residual','edge_age_supported','edge_age_supported_shuffled'):
                own_ds=np.array([1-np.dot(v.proto(),b['appearance']) for b in refs])
                own_near=own_ds<=own_ds.min()+self.bandwidth
                own_expected=np.quantile(np.array([b['edge_duration'] for b in refs])[own_near],.9)
                own_excess=max(0.,observed-own_expected-300)
                own_score=1-np.exp(-own_excess/max(.25*own_expected,300))
                score=max(0.,score-own_score)
            scores.append(score)
        return scores,assigned
