"""Embedder selection.

The scenario benchmarks are scored with OSNet (`tools/eval_scenario_v2.py`
does the same), because the graph-context stream keyed per identity is only
meaningful if the gallery actually resolves identity. The random-projection
fallback is fine for Ped2 smoke tests and useless here -- so `--osnet` fails
loudly rather than silently degrading a run whose conclusion depends on it.

OSNet needs torchreid, which lives in the `ML` conda env:

    conda run -n ML python -m graphfix.eval --osnet ...
"""

from __future__ import annotations

from stgn.identity import OSNetEmbedder
from stgn.model import RandomProjectionEmbedder


def make_embedder(cfg, osnet: bool):
    if not osnet:
        return RandomProjectionEmbedder(cfg.reid_dim, cfg.seed)
    return OSNetEmbedder()
