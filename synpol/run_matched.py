"""Run one framework arm on one or more SynPoL scenarios, end to end.

Dataset locations come from results/cohort_inputs.json (sidecars and cached
appearance embeddings); nothing else reads paths. For every frame the model
is stepped, trained only on the fitting prefix and frozen afterwards, and the
online readout emits every stream and the fused scores. Output per scenario:
runs/<arm>/<seed>/<scenario>.npz with labels, the evaluation mask, the
fitting/calibration partitions and every readout field.

    PYTHONPATH=.:synpol python synpol/run_matched.py --arm spiking_full --seed 0
"""
import os
# One BLAS/OpenMP thread per process: runs are parallelised across processes.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
from pathlib import Path
import argparse
import contextlib
import json
import numpy as np
import torch

from protocol import SCENARIOS, partitions
from variants import configure
from graphfix.config import GraphFixConfig
from graphfix.model import GraphSTGN
from graphfix.attention import SplitSpikingGAT
from stgn.data import load_clip_jsonl
from stgn.trainer import Trainer
from cleanup import keep_detections
from readout import ScenarioGraphReadout

ROOT = Path(__file__).resolve().parent.parent
INPUTS = json.loads((ROOT/'results'/'cohort_inputs.json').read_text())
OUT = ROOT/'runs'


class Embedder:
    def __call__(self, image, bbox):
        return self.current[tuple(bbox)]


def protocol_arrays(name):
    """Partitions, evaluation mask and eligible calibration frames from the sidecars."""
    rows = [json.loads(line) for p in INPUTS[name]['sidecars'] for line in open(ROOT/p)]
    fit, cal = partitions([{'clip': r['clip_id']} for r in rows])
    labels = np.array([r['gt_anomaly'] for r in rows], int)
    # T4's anomaly is an absence, so it is evaluated on every frame.
    eligible = np.ones(len(rows), bool) if name == 'T4' else np.array([bool(r['detections']) for r in rows])
    assert not labels[fit | cal].any(), 'fitting/calibration prefix must be normal'
    return fit, cal, labels, eligible & ~(fit | cal), cal & eligible


def run(name, arm, seed):
    dest = OUT/arm/str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/f'{name}.npz').exists():
        return
    torch.set_num_threads(1)
    fit, cal, labels, mask, cal_eligible = protocol_arrays(name)
    cfg = GraphFixConfig(seed=seed, gallery_probe_frames=1)
    emb = Embedder()
    model = GraphSTGN(cfg, embedder=emb)
    state = torch.get_rng_state()
    gat = SplitSpikingGAT(cfg)
    gat.load_state_dict(model.gat.state_dict())
    model.gat = gat
    torch.set_rng_state(state)
    configure(model, arm)
    trainer = Trainer(model, cfg, use_bce=False)
    readout = ScenarioGraphReadout(seed=seed, controls=arm == 'spiking_full')
    cache = np.load(ROOT/INPUTS[name]['appearance_cache'])['embeddings']
    offset = idx = 0
    scores, frozen = [], None
    for path in INPUTS[name]['sidecars']:
        for frame in load_clip_jsonl(ROOT/path):
            n = len(frame.detections)
            current = cache[offset:offset+n]
            offset += n
            kept, _ = keep_detections(frame.detections, current)
            emb.current = {tuple(frame.detections[i].bbox): torch.from_numpy(current[i].copy()) for i in kept}
            frame.detections = [frame.detections[i] for i in kept]
            if idx and fit[idx-1] and not fit[idx]:
                trainer._pending.clear()
                model.pred.reset()
                model.eval()
                frozen = {k: v.detach().clone() for k, v in model.state_dict().items()}
            with contextlib.nullcontext() if fit[idx] else torch.no_grad():
                result = model.step(frame)
                if fit[idx]:
                    trainer.step(result)
            nodes, edges = [], []
            if model.trace:
                nd, ed, _ = model.trace
                nodes = [dict(gid=v['gid'], cls=v['det'].cls, bbox=v['det'].bbox, emb=v['emb'].numpy(),
                              xy=v['xy_norm'], velocity=v['vel_norm']) for v in nd]
                edges = [(e.i, e.j) for e in ed]
            scores.append(readout.step(frame.timestamp.timestamp(), frame.clip_id, nodes, edges,
                                       result.score, bool(fit[idx])))
            idx += 1
        model.end_clip(frame.clip_id)
    assert idx == len(labels) and offset == len(cache)
    assert frozen is not None and all(torch.equal(v, model.state_dict()[k]) for k, v in frozen.items()), \
        'neural weights changed after fitting'
    fields = {k: np.array([s[k] for s in scores]) for k in scores[0]}
    np.savez_compressed(dest/f'{name}.npz', labels=labels, mask=mask, fit=fit, calibration=cal,
                        calibration_eligible=cal_eligible, **fields)
    print('DONE', arm, seed, name, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', default='spiking_full')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', default='')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    names = a.only.split(',') if a.only else SCENARIOS
    if a.workers == 1:
        for name in names:
            run(name, a.arm, a.seed)
        return
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(run, names, [a.arm]*len(names), [a.seed]*len(names)))


if __name__ == '__main__':
    main()
