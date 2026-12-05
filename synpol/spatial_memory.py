"""Frozen spatial neighbourhood memory, as an online module.

Same features and bank as spatial_core.features / spatial_core.bank_score
(the 41-value ego description: own geometry and projected appearance plus
pooled directed relations to neighbours within a 120-pixel box gap), fitted
once on the fitting prefix and then used frame by frame. The frame score is
d/(1+d) for the largest scaled nearest-neighbour distance d.

`variant` selects the description: 'ego' (41 values, the framework),
'appearance' (the object's own 20 values: Table 3 own-feature control) or
'count' (own 20 values plus neighbour count / 4: neighbour-count control).
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
import spatial_core


class SpatialMemory:
    def __init__(self, variant='ego'):
        self.variant = variant
        self.fit_items = {}
        self.models = {}
        self.frozen = False

    def step(self, nodes, fitting):
        streams, _, _ = spatial_core.features([{'nodes': [{k: n[k] for k in ('cls', 'bbox', 'emb')} for n in nodes]}])
        if self.variant == 'appearance':
            items = streams['appearance'][0]
        elif self.variant == 'count':
            items = [(key, np.r_[v[:20], v[-1]]) for key, v in streams['ego'][0]]
        else:
            items = streams['ego'][0]
        if fitting:
            if self.frozen:
                raise ValueError('fitting cannot resume after scoring has started')
            for key, v in items:
                self.fit_items.setdefault(key, []).append(v)
            return 0.
        if not self.frozen:
            self._freeze()
        best = 0.
        for key, v in items:
            if key in self.models:
                model, scale, normal = self.models[key]
                best = max(best, float(model.kneighbors((np.asarray(v)/scale)[None])[0][0, 0]/normal))
        return best/(1+best)

    def _freeze(self):
        # spatial_core.bank_score, fitted once.
        for key, train in self.fit_items.items():
            if len(train) < 4:
                continue
            x = np.array(train)
            x = x[np.linspace(0, len(x)-1, min(1024, len(x)), dtype=int)]
            scale = np.maximum(np.std(x, axis=0), .05)
            x = x/scale
            nsplit = max(2, int(.8*len(x)))
            inner, held = x[:nsplit], x[nsplit:]
            model = NearestNeighbors(n_neighbors=1, n_jobs=1).fit(inner)
            d = model.kneighbors(held)[0][:, 0] if len(held) else np.array([1.])
            normal = max(float(np.quantile(d, .95)), .5)
            model.fit(x)
            self.models[key] = (model, scale, normal)
        self.frozen = True
