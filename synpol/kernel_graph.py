"""Frozen-prefix graph-kernel novelty with matched node-only controls.

All features are computed from current/past predictions and boxes. Neither
labels nor ground-truth identity are accepted by the featurizer or memory.
The graph representation pools directed neighbour messages, including their
relative geometry, appearance, and visit ages, into an ego-graph signature.
"""
from collections import defaultdict
import math
import numpy as np
from sklearn.neighbors import NearestNeighbors

class GraphFeatures:
    def __init__(self, mode='graph', seed=0):
        self.mode = mode
        self.projection = np.random.default_rng(seed).normal(size=(512,32))/np.sqrt(32)
        self.visits = {}
        self.clip = None
        self.last_timestamp = None

    def step(self, ts, clip, nodes, edges):
        # Clip filenames do not define physical arrivals. Preserve history
        # across chronological clips; restart for an actual time reversal.
        if self.last_timestamp is not None and ts < self.last_timestamp:
            self.visits.clear()
        self.last_timestamp = ts
        self.clip = clip
        own, appearances, ages = [], [], []
        for nd in nodes:
            gid = (nd['cls'], nd['gid'])
            start, last = self.visits.get(gid, (ts, ts))
            if ts-last > 1800:
                start = ts
            self.visits[gid] = (start, ts)
            age = math.log1p((ts-start)/600)/3
            ages.append(age)
            appearance = nd['emb'] @ self.projection
            appearances.append(appearance)
            hour = 2*np.pi*(ts%86400)/86400
            x,y = nd['xy']
            own.append(np.r_[appearance, x,y,np.sin(hour)*.3,np.cos(hour)*.3,age*.3])
        neighbours = [[] for _ in nodes]
        for i,j in edges:
            neighbours[i].append(j)
            neighbours[j].append(i)
        result = []
        for i,nd in enumerate(nodes):
            if self.mode == 'node':
                result.append((nd['cls'], own[i]))
                continue
            if not neighbours[i]:
                result.append(None)
                continue
            msgs = []
            for j in neighbours[i]:
                rel = np.asarray(nodes[j]['xy'])-np.asarray(nd['xy'])
                msgs.append(np.r_[appearances[j], rel, ages[j]*.3])
            msgs = np.asarray(msgs)
            if self.mode == 'attn':
                v = np.r_[nd['attn']/4, own[i]]
            elif self.mode == 'pair':
                v = np.r_[own[i], msgs.mean(axis=0)]
            elif self.mode == 'count':
                v = np.r_[own[i], len(msgs)/4]
            else:
                # Second moments distinguish sets with the same mean. Local
                # degree records multiplicity otherwise erased by averaging.
                v = np.r_[own[i], msgs.mean(axis=0), np.sqrt((msgs**2).mean(axis=0)),len(msgs)/4]
            result.append((nd['cls'],v))
        return result

class KernelMemory:
    def __init__(self):
        self.models = {}
    def fit(self, observations):
        grouped = defaultdict(list)
        for item in observations:
            if item is not None:
                key,v = item
                grouped[key].append(v)
        for key,vs in grouped.items():
            x = np.asarray(vs)
            if len(x)<8:
                continue
            # Fixed deterministic thinning bounds runtime without using labels.
            x=x[np.linspace(0,len(x)-1,min(2048,len(x)),dtype=int)]
            model = NearestNeighbors(n_neighbors=2, algorithm='brute', n_jobs=1).fit(x)
            loo = model.kneighbors(x)[0][:,1]
            scale = max(float(np.quantile(loo,.95)), .03)
            self.models[key] = (model,scale)
    def score_many(self, observations):
        scores=np.zeros(len(observations))
        grouped=defaultdict(list)
        for i,item in enumerate(observations):
            if item is not None and item[0] in self.models:
                grouped[item[0]].append((i,item[1]))
        for key,items in grouped.items():
            model,scale=self.models[key]
            ds=model.kneighbors(np.asarray([v for _,v in items]), n_neighbors=1)[0][:,0]
            for (i,_),d in zip(items,ds):
                scores[i]=1-np.exp(-max(d/scale-1,0))
        return scores
