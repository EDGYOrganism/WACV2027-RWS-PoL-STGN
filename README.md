# Multi-Scale Temporal Attention over Entity Histories for Anomalous Patterns of Life

Reference implementation and reproduction package for the SynPoL benchmark and
the framework evaluated on it.

The framework detects departures from an entity's own long-term routine. A
population code represents identity, place, motion and calendar time;
persistent per-identity histories connect observations across clips and days;
reference memories score how unusual an observation is for that entity; and
temporal attention retrieves the entity's own past observations to ask when,
where, how and with whom it is usually seen.

## Quickstart

    pip install -r requirements.txt
    python reproduce.py --tables
    ./run_tests.sh

`reproduce.py --tables` regenerates Tables 2 and 3 from the released
per-scenario metrics and checks every value. It needs no dataset and exits
non-zero if anything disagrees.

    Method / configuration           Temp.   Spat.  Sp.-temp.     All   check
    Full framework (ours)            0.832   0.873      0.692   0.762   ok
    Without temporal attention        0.732   0.764      0.671   0.705   ok
    History, uniform weights         0.800   0.832      0.673   0.735   ok
    Own-feature spatial memory       0.832   0.835      0.685   0.749   ok
    Neighbour-count control          0.832   0.870      0.687   0.759   ok
    No message passing / graph attn  0.832   0.873      0.692   0.762   ok
    Continuous cells                 0.832   0.873      0.692   0.762   ok
    Raw inputs                       0.827   0.889      0.692   0.765   ok
    Baseline                         0.689   0.657      0.615   0.639   ok
    Isolation Forest                 0.597   0.664      0.658   0.647   ok
    One-class SVM                    0.585   0.685      0.632   0.635   ok
    MNAD (adapted)                   0.600   0.503      0.610   0.583   ok

`Without temporal attention` is the same framework with the history-attention
score removed from the fusion.

## Re-running from the dataset

    python reproduce.py --run

Place SynPoL where `results/cohort_inputs.json` expects it (see `DATA.md`).
The script runs `synpol/run_all.py` (six arms × three seeds × 31 scenarios,
one process per scenario, about ten minutes on 24 cores, no GPU) and then
`synpol/summarize.py`, which rewrites `results/per_scenario.csv`. Re-run
`--tables` to check the result.

## Temporal attention (`synpol/history_attention.py`)

For a current object q and the stored observations m of the same class,

    w_qm = softmax_m( 20 * cos(a_q, a_m) )

where a is the re-identification appearance vector. The weights retrieve the
entity's own history; four heads read it as conditional densities:

| head | question | value kernel |
|---|---|---|
| when | usual time of day and weekday? | von Mises on clock angle (κ 58) × weekday match |
| where | usual position? | Gaussian on normalised position (σ 0.05) |
| how | usual motion? | Gaussian on velocity (σ = class fitting spread) |
| with whom | usual company? | mean neighbour appearance, or the alone state |

Each head's −log p is scaled on the fitting prefix only; an object scores its
largest head, a frame its largest object. The stream enters the fusion as one
more noisy-or term at the paper's weight 0.6:

    full = 1 − (1−A)(1−0.6 Ñ)(1−0.6 G)(1−0.6 S)(1−0.6 H)

**Protocol.** The history starts as the fitting observations. Every later
frame is scored before any update, and a clip's observations join the history
only when that clip ends, so a visit is judged against earlier clips and never
against itself. Neural weights and all fitted scales are frozen after fitting.
No labels, identities or scenario names are read. `run_tests.sh` checks these
properties on synthetic data.

The attention temperature (20) is fixed; the similarity is pretrained OSNet
re-identification. Learned keys and a learned temperature were tried and did
not improve on it.

## What the ablations show

* Temporal attention raises macro AUROC from 0.705 to 0.762 (temporal 0.732 →
  0.832) and improves every calibrated operating-point average over 25
  scenarios: F1 0.410 → 0.442, balanced accuracy 0.645 → 0.708, FPR 0.209 →
  0.137, recall 0.500 → 0.554.
* Attention matters: the same heads with uniform weights over the class
  history reach 0.735.
* **Spatial Sp6 caveat.** Sp6's anomalous frames were captured at later hours
  than its fitting frames, so any clock-based stream separates them (0.250 →
  0.852 here). Excluding Sp6, Sp7 and Sp8 (the latter two retain 2 and 1 normal
  test frames), the framework rises from 0.703 to 0.741 and uniform history
  reaches 0.715.
* The node and spatial reference memories carry the remaining gains. Learned
  message passing, graph attention over current neighbours and spiking
  dynamics leave accuracy unchanged (`No message passing / graph attention` and
  `Continuous cells` match the full framework).
* Temporal attention helps T2, T3, T6, ST8, ST12, ST13 and Sp5 most and costs
  Sp4 (0.450 → 0.337) and ST7.

## Evaluation protocol

Fitting and threshold calibration use disjoint prefixes of normal clips, both
excluded from testing. For scenarios with at least ten clips, two normal clips
fit the model and a third calibrates thresholds; otherwise the first normal
clip is split 60:40. Thresholds target 5% false alarms on eligible normal
calibration frames. No test label is read at any point. Stochastic methods use
three seeds.

## Repository layout

    reproduce.py              regenerate and verify Tables 2 and 3
    run_tests.sh              behavioural tests, no dataset needed
    DATA.md                   obtaining SynPoL and the expected layout
    stgn/                     population encoders, spiking cells, memories
    graphfix/                 graph construction, spiking attention, messages
    synpol/
      run_all.py, run_matched.py   end-to-end runs (paths from results/cohort_inputs.json)
      readout.py                   online readout: every stream and the fused score
      history_attention.py         temporal attention
      spatial_memory.py            spatial neighbourhood memory (online)
      summarize.py                 runs/ -> results/per_scenario.csv
    results/
      per_scenario.csv        every method, seed and scenario
      per_scenario_baselines.csv  precomputed metrics of the comparison baselines
      scenario_summary.csv, validated_cohort.json, cohort_inputs.json

Isolation Forest, one-class SVM and MNAD do not use the framework; their
per-scenario metrics are provided precomputed in `results/per_scenario_baselines.csv`
and are not recomputed by this package.

Scenario identifiers differ between the paper and the capture folders:
`scenario` is the capture name, `paper_scenario` the identifier in the paper.

## Citation

    @inproceedings{synpol2027,
      title     = {Multi-Scale Temporal Attention over Entity Histories
                   for Anomalous Patterns of Life},
      author    = {Ali, Teymoor and Gheorghiu, Elena and Rhodes, Oliver and
                   Middleton, Michael and Sen Bhattacharya, Basabdatta and
                   Kayan, Hakan and Baikas, Epifanios and Perera, Charith and
                   Vousden, Mark and Trefzer, Martin A.},
      booktitle = {Proceedings of the IEEE/CVF Winter Conference on
                   Applications of Computer Vision (WACV) Workshops},
      year      = {2027}
    }
