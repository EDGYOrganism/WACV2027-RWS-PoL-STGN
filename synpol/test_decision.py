import numpy as np
from decision import StreamDecision
model=StreamDecision();model.calibrate([dict(baseline=.98,node_novelty=0,graph=0) for _ in range(100)])
assert not model.predict(dict(baseline=.98,node_novelty=0,graph=0))
assert model.predict(dict(baseline=.2,node_novelty=0,graph=.6))
try:model.calibrate([dict(baseline=0,node_novelty=0,graph=0)])
except RuntimeError:pass
else:raise AssertionError('Recalibration was not rejected')
print('PASS: graph cannot be masked by baseline scale; thresholds frozen.')
