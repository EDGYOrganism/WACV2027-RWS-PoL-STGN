"""Reference distance scale estimated without adjacent-frame self-matches."""
from collections import defaultdict
import numpy as np
from sklearn.neighbors import NearestNeighbors
from kernel_graph import KernelMemory


class BlockCalibratedMemory(KernelMemory):
    def fit(self, observations, groups=None):
        super().fit(observations)
        self.scale_audit={}
        if groups is None:
            raise ValueError('Temporal block identifiers are required for reference-scale calibration')
        assert len(observations)==len(groups)
        by_class=defaultdict(list)
        for item,group in zip(observations,groups):
            if item is not None:by_class[item[0]].append((item[1],group))
        for cls,items in by_class.items():
            if cls not in self.models:continue
            x=np.asarray([v for v,g in items]);g=np.asarray([g for v,g in items])
            distances=[]
            for group in np.unique(g):
                train=x[g!=group];test=x[g==group]
                if len(train)<2:continue
                train=train[np.linspace(0,len(train)-1,min(2048,len(train)),dtype=int)]
                model=NearestNeighbors(n_neighbors=1,algorithm='brute',n_jobs=1).fit(train)
                distances.extend(model.kneighbors(test)[0][:,0].tolist())
            model,old=self.models[cls]
            # Keep the old scale as a lower bound; never become more sensitive
            # merely because temporal blocks happen to be unusually similar.
            scale=max(old,float(np.quantile(distances,.95))) if distances else old
            self.models[cls]=(model,scale)
            self.scale_audit[cls]=dict(original_scale=old,block_scale=scale,
                held_out_distances=len(distances),blocks=int(len(np.unique(g))))


def calibration_groups(rows,calibration_clips):
    if len(calibration_clips)>1:
        return [calibration_clips.index(r['clip']) for r in rows]
    # A single short capture has no second clip to hold out. Five chronological
    # blocks give non-adjacent reference comparisons without using labels.
    return [min(4,5*i//len(rows)) for i in range(len(rows))]
