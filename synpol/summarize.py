"""Aggregate runs/<arm>/<seed>/<scenario>.npz into results/per_scenario.csv.

Metrics follow the published rules: AUROC on the evaluation mask; the
operating point uses a threshold at the upper 95% empirical quantile of the
eligible calibration frames (no test labels). Feature-level baselines and
MNAD do not use the framework; their precomputed metrics are read from
results/per_scenario_baselines.csv.

Methods written:
    full                  framework with history attention (spiking_full)
    without_history       framework without temporal attention (spiking_full)
    uniform_history       history heads with uniform weights, no attention
    baseline              baseline stream alone
    own_features          full, spatial memory reduced to own features
    neighbour_count       full, neighbourhood features replaced by count
    <arm>                 full, for each other arm (no_neural_graph, ...)
"""
from pathlib import Path
import csv
import numpy as np
from protocol import SCENARIOS, threshold, metrics

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT/'runs'
PAPER_ID = {**dict(zip(['Sp1', 'Sp2', 'Sp4', 'Sp5', 'Sp6', 'Sp7', 'Sp8', 'Sp10'], [f'Sp{i}' for i in range(1, 9)])),
            'ST17': 'ST15', 'ST18': 'ST16', 'ST19': 'ST17'}
FIELDS = ['method', 'seed', 'scenario', 'paper_scenario', 'n', 'positive', 'negative', 'AUROC', 'AP',
          'FPR', 'recall', 'F1', 'BalAcc', 'threshold', 'TP', 'FP']
FROM_SPIKING = {'full': 'full', 'without_history': 'published', 'uniform_history': 'full_uniform',
                'baseline': 'baseline', 'own_features': 'full_own_features',
                'neighbour_count': 'full_neighbour_count'}
OTHER_ARMS = ['no_neural_graph', 'continuous_dynamics', 'continuous_population', 'raw_spiking', 'raw_continuous']
CARRIED = {'IsolationForest', 'OneClassSVM', 'MNAD'}


def record(method, seed, name, z, field):
    s = z[field]
    m, c = z['mask'].astype(bool), z['calibration_eligible'].astype(bool)
    assert np.isfinite(s[m | c]).all()
    r = metrics(z['labels'][m], s[m], threshold(s[c]))
    return dict(method=method, seed=seed, scenario=name, paper_scenario=PAPER_ID.get(name, name),
                **{k: r[k] for k in FIELDS if k in r})


def main():
    rows = []
    for seed in range(3):
        for name in SCENARIOS:
            z = np.load(RUNS/'spiking_full'/str(seed)/f'{name}.npz')
            for method, field in FROM_SPIKING.items():
                rows.append(record(method, seed, name, z, field))
            for arm in OTHER_ARMS:
                rows.append(record(arm, seed, name, np.load(RUNS/arm/str(seed)/f'{name}.npz'), 'full'))
    with open(ROOT/'results'/'per_scenario_baselines.csv') as fh:
        rows += [r for r in csv.DictReader(fh) if r['method'] in CARRIED]
    with open(ROOT/'results'/'per_scenario.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('wrote', len(rows), 'rows to results/per_scenario.csv')


if __name__ == '__main__':
    main()
