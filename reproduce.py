#!/usr/bin/env python3
"""Reproduce the paper's tables.

Two levels, depending on whether you have the dataset:

  python reproduce.py --tables     regenerate Tables 2 and 3 from the released
                                   per-scenario metrics, and check them against
                                   the values printed in the paper. Needs only
                                   this repository (a few seconds).

  python reproduce.py --run        re-run the framework end to end from the
                                   SynPoL captures, writing fresh metrics, then
                                   regenerate the tables from those. Needs the
                                   dataset (see DATA.md); about ten minutes on
                                   24 cores (synpol/run_all.py).

Exit status is non-zero if any regenerated value disagrees with the paper.
"""
import argparse
import csv
import os
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE/'results'

# Expected Table 3 values (macro AUROC: temporal, spatial, spatio-temporal,
# all 30). `without_history` is the framework without temporal attention; the
# other framework rows add temporal attention (synpol/history_attention.py).
PAPER_TABLE3 = {
    'full':                (0.832, 0.873, 0.692, 0.762),
    'without_history':     (0.732, 0.764, 0.671, 0.705),
    'uniform_history':     (0.800, 0.832, 0.673, 0.735),
    'own_features':        (0.832, 0.835, 0.685, 0.749),
    'neighbour_count':     (0.832, 0.870, 0.687, 0.759),
    'no_neural_graph':     (0.832, 0.873, 0.692, 0.762),
    'continuous_dynamics': (0.832, 0.873, 0.692, 0.762),
    'raw_spiking':         (0.827, 0.889, 0.692, 0.765),
    'baseline':            (0.689, 0.657, 0.615, 0.639),
    'IsolationForest':     (0.597, 0.664, 0.658, 0.647),
    'OneClassSVM':         (0.585, 0.685, 0.632, 0.635),
    'MNAD':                (0.600, 0.503, 0.610, 0.583),
}
ROW_LABEL = {
    'full': 'Full framework (ours)',
    'without_history': 'Without temporal attention',
    'uniform_history': 'History, uniform weights',
    'own_features': 'Own-feature spatial memory',
    'neighbour_count': 'Neighbour-count control',
    'no_neural_graph': 'No message passing / graph attention',
    'continuous_dynamics': 'Continuous cells',
    'raw_spiking': 'Raw inputs', 'baseline': 'Baseline',
    'IsolationForest': 'Isolation Forest', 'OneClassSVM': 'One-class SVM', 'MNAD': 'MNAD (adapted)',
}
CATEGORY = lambda s: ('Spatio-temporal' if s.startswith('ST')
                      else 'Spatial' if s.startswith('Sp') else 'Temporal')


def read_rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def mean(xs):
    xs = list(xs)
    return sum(xs)/len(xs) if xs else float('nan')


def macro(rows, method):
    """Macro AUROC per category, averaged over seeds within each scenario."""
    per = defaultdict(list)
    for r in rows:
        if r['method'] == method and r['AUROC']:
            per[r['paper_scenario']].append(float(r['AUROC']))
    per = {s: mean(v) for s, v in per.items()}
    cats = tuple(mean(v for s, v in per.items() if CATEGORY(s) == c)
                 for c in ('Temporal', 'Spatial', 'Spatio-temporal'))
    return cats + (mean(per.values()),), len(per)


def table2(rows):
    """Per-scenario operating points for the full framework."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['method'] != 'full':
            continue
        for k in ('AUROC', 'F1', 'BalAcc', 'FPR', 'recall'):
            if r[k]:
                per[r['paper_scenario']][k].append(float(r[k]))
    order = sorted(per, key=lambda s: (CATEGORY(s), int(''.join(c for c in s if c.isdigit()) or 0)))
    print('\nTable 2: full framework, per scenario (mean over seeds)\n')
    print(f"{'scenario':10s} {'AUROC':>7s} {'F1':>6s} {'BalAcc':>7s} {'FPR':>6s} {'recall':>7s}")
    for s in order:
        d = per[s]
        cell = lambda k, w, p: (f"{mean(d[k]):{w}.{p}f}" if d[k] else 'n/c'.rjust(w))
        print(f"{s:10s} {cell('AUROC',7,3)} {cell('F1',6,2)} {cell('BalAcc',7,2)} "
              f"{cell('FPR',6,2)} {cell('recall',7,2)}")
    return len(order)


def table3(rows):
    print('\nTable 3: macro AUROC by method\n')
    print(f"{'Method / configuration':30s} {'Temp.':>7s} {'Spat.':>7s} "
          f"{'Sp.-temp.':>10s} {'All':>7s}   check")
    failures = []
    for method, expected in PAPER_TABLE3.items():
        got, n = macro(rows, method)
        if n == 0:
            print(f"{ROW_LABEL[method]:30s} {'(no rows)':>34s}")
            failures.append((method, 'missing'))
            continue
        ok = all(abs(g-e) < 5e-4 for g, e in zip(got, expected))
        mark = 'ok' if ok else 'MISMATCH'
        if not ok:
            failures.append((method, f'{tuple(round(g,3) for g in got)} != {expected}'))
        print(f"{ROW_LABEL[method]:30s} {got[0]:7.3f} {got[1]:7.3f} {got[2]:10.3f} "
              f"{got[3]:7.3f}   {mark}")
    return failures


def run_pipeline():
    """Re-run every framework arm and seed from the dataset, then aggregate."""
    import subprocess
    paths = json.loads((RESULTS/'cohort_inputs.json').read_text())
    missing = [v['paper_id'] for v in paths.values() if not (HERE/v['sidecars'][0]).exists()]
    if missing:
        sys.exit('Dataset not found for: ' + ', '.join(sorted(missing)[:6])
                 + '\nSee DATA.md for how to obtain SynPoL and where to put it.')
    env = {**os.environ, 'PYTHONPATH': f"{HERE}:{HERE/'synpol'}"}
    for script in ('run_all.py', 'summarize.py'):
        r = subprocess.run([sys.executable, str(HERE/'synpol'/script)], cwd=HERE, env=env)
        if r.returncode:
            sys.exit(f'{script} failed with code {r.returncode}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tables', action='store_true',
                    help='regenerate the tables from released metrics (default)')
    ap.add_argument('--run', action='store_true',
                    help='re-run the framework from the dataset first')
    a = ap.parse_args()
    if a.run:
        run_pipeline()
    rows = read_rows(RESULTS/'per_scenario.csv')
    n2 = table2(rows)
    failures = table3(rows)
    print(f'\n{n2} scenarios with a defined two-class comparison.')
    if failures:
        print('\nMISMATCHES against the paper:')
        for m, why in failures:
            print(f'  {m}: {why}')
        return 1
    print('All regenerated values match the paper.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
