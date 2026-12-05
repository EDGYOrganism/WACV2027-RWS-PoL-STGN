import numpy as np
import torch
from protocol import partitions,threshold
from graphfix.config import GraphFixConfig
from graphfix.model import GraphSTGN
from variants import configure
r=[{'clip':f'{i//10:02d}'} for i in range(120)]
f,c=partitions(r)
assert f.sum()==20 and c.sum()==10 and not (f&c).any()
r=[{'clip':'one'} for i in range(100)]+[{'clip':'two'} for i in range(100)]
f,c=partitions(r);assert f.sum()==60 and c.sum()==40
assert threshold(np.zeros(30))>0 and threshold([]) is None
cfg=GraphFixConfig();counts=[]
for arm in ['spiking_full','continuous_dynamics','continuous_population','raw_spiking','raw_continuous','no_neural_graph']:
    m=GraphSTGN(cfg);configure(m,arm);counts.append(sum(p.numel() for p in m.parameters()))
    from datetime import datetime
    r,s=m.encoder.encode_time(datetime(2026,1,1,9));x,_=m.encoder.encode_node(torch.ones(512),(.5,.4),(.01,.01),r,s)
    assert x.shape==(cfg.d_total,cfg.t_steps) and torch.isfinite(x).all()
assert len(set(counts))==1,counts
print('PASS: disjoint chronological partitions, threshold ties, parameter counts, encoder shapes.')
