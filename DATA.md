# Getting SynPoL

The released code in this repository runs without the dataset if you only
want to regenerate the tables (`python reproduce.py --tables`), because the
per-scenario metrics are included under `results/`. The dataset is needed
only to re-run the framework end to end.

## Contents

SynPoL is generated in Unreal Engine and observes recurring identities across
weeks of simulated time. The evaluated release contains 173,162 frames across
433 clips, with 48,599 object boxes and 6.7% anomalous frames, at
1920x1080. There are 31 evaluated scenarios: six temporal (T1-T6), eight
spatial (Sp1-Sp8) and seventeen spatio-temporal (ST1-ST17).

Scenario identifiers in the paper differ from the capture folder names. The
mapping is recorded for every scenario in `results/cohort_inputs.json` under
`paper_id`, and the released metrics carry both (`scenario` is the capture
name, `paper_scenario` the identifier used in the paper).

## Layout expected by the code

Paths in `results/cohort_inputs.json` are relative to the repository root.
Download the release and place (or link) it there. Each scenario needs:

    data/<capture>/day01.jsonl, day02.jsonl, ...   per-frame boxes, identities,
                                                   timestamps and labels
    cache/<capture>.npz                            cached OSNet appearance
                                                   embeddings, key `embeddings`

The sidecars carry supplied detections; the framework and the feature
baselines consume those rather than running a detector, so results do not
depend on a detector you would have to match. Only the image baseline reads
frames.

If you keep the dataset elsewhere, link `data/` and `cache/` to it or edit the
paths in `results/cohort_inputs.json` (absolute paths also work); nothing else
reads dataset locations.

## Regenerating the appearance cache

If you have the frames but not the cache, rebuild it with

    PYTHONPATH=.:synpol python synpol/cache_features.py

This is the only step that benefits from a GPU.
