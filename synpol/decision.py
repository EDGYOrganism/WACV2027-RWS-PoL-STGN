"""Separately calibrated stream decisions; no evaluation-label input."""
import numpy as np
from protocol import threshold

class StreamDecision:
    keys=('baseline','node_novelty','graph')
    def __init__(self,alpha=.05):
        if not 0<alpha<1:raise ValueError('alpha must be between zero and one')
        self.alpha=alpha;self.thresholds=None
    def calibrate(self,normal_prefix_scores):
        if self.thresholds is not None:raise RuntimeError('Thresholds already frozen')
        values=np.asarray([[r[k] for k in self.keys] for r in normal_prefix_scores],float)
        if values.ndim!=2 or not len(values) or not np.isfinite(values).all():raise ValueError('Need finite held-out normal calibration scores')
        self.thresholds={k:threshold(values[:,i],self.alpha/len(self.keys)) for i,k in enumerate(self.keys)}
    def predict(self,scores):
        if self.thresholds is None:raise RuntimeError('Calibrate before inference')
        return any(float(scores[k])>=self.thresholds[k] for k in self.keys)
    def state(self):return dict(alpha=self.alpha,thresholds=self.thresholds)
