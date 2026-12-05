"""Run every framework arm and seed over all scenarios in parallel."""
import os
# One BLAS/OpenMP thread per process: runs are parallelised across processes.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')
import argparse
from concurrent.futures import ProcessPoolExecutor
from protocol import SCENARIOS
from run_matched import run

ARMS = ['spiking_full', 'no_neural_graph', 'continuous_dynamics', 'continuous_population', 'raw_spiking', 'raw_continuous']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    from run_matched import INPUTS
    size = {n: sum(os.path.getsize(p) for p in INPUTS[n]['sidecars']) for n in SCENARIOS}
    # Largest scenarios first so the pool finishes evenly.
    jobs = sorted([(n, arm, s) for arm in ARMS for s in range(3) for n in SCENARIOS], key=lambda j: -size[j[0]])
    with ProcessPoolExecutor(a.workers) as ex:
        list(ex.map(run, *zip(*jobs)))
