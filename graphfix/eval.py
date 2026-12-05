"""Ablation grid over the three graph repairs.

    python -m graphfix.eval real_jsonl/ped2_flat/*.jsonl

Every row is scored twice -- once as configured and once with every edge
removed (proximity_px = 0) -- so each row reports both its AUROC and the
`graph delta`: how much of that AUROC the graph is responsible for. A fix
that raises AUROC without raising the graph delta has not repaired the graph,
it has just added a stream.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.data import load_clip_jsonl
from stgn.trainer import Trainer

from .config import GraphFixConfig
from .diagnose_util import auroc
from .embedder import make_embedder
from .model import GraphSTGN


def _image_for(frame, path: Path):
    if not (frame.image_path and frame.detections):
        return None
    try:
        from PIL import Image
        return Image.open(path.parent / frame.image_path)
    except Exception:
        return None


def _pass(model, clips: list[Path], trainer=None):
    """One chronological sweep. Collects scores; optimises when `trainer` is
    given. Never call with a trainer on the evaluation split.
    """
    scores, labels = [], []
    for path in clips:
        clip_id = None
        for frame in load_clip_jsonl(path):
            clip_id = frame.clip_id
            res = model.step(frame, image=_image_for(frame, path))
            if trainer is not None:
                trainer.step(res, None)     # self-supervised: no labels
            scores.append(res.score)
            labels.append(int(frame.gt_anomaly or 0))
        if clip_id is not None:
            model.end_clip(clip_id)
    return scores, labels


def run(clips: list[Path], cfg: GraphFixConfig, train: bool = False,
        osnet: bool = False):
    """Score `clips`. With train=True the a_train_* clips are first used to
    optimise L_pred self-supervised, then the whole set is scored with the
    parameters frozen -- the readout is randomly initialised otherwise, and a
    stream that reports its prediction error is then reporting noise.
    """
    emb = make_embedder(cfg, osnet)
    model = GraphSTGN(cfg, embedder=emb)
    if train:
        fit = [p for p in clips if p.stem.startswith("a_train")] or clips
        _pass(model, fit, trainer=Trainer(model, cfg))
        # Score with a FRESH model carrying the trained weights: the gallery,
        # phase memory and co-occurrence log are plain state, not parameters,
        # and reusing the fitted instance would score the training clips
        # against statistics that already contain them.
        weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model = GraphSTGN(cfg, embedder=emb)
        model.load_state_dict(weights)
    with torch.no_grad():
        return _pass(model, clips)


ROWS = [
    ("baseline (all fixes off)", {}),
    ("fix1: pred-error z-score", {"pred_z_stream": True}),
    ("fix2: graph-context stream", {"ctx_stream": True}),
    ("fix3a: centred messages", {"centred_messages": True}),
    ("fix3b: message gain control", {"msg_normalise": True}),
    ("fix3: centred + gain", {"centred_messages": True, "msg_normalise": True}),
    ("fix1+fix2", {"pred_z_stream": True, "ctx_stream": True}),
    ("fix1+fix2+fix3", {"pred_z_stream": True, "ctx_stream": True,
                        "centred_messages": True, "msg_normalise": True}),
    # -- second pass: fix 2 is the repair, so vary it ----------------------
    ("fix2+fix3", {"ctx_stream": True, "centred_messages": True,
                   "msg_normalise": True}),
    ("fix2 w=0.3", {"ctx_stream": True, "ctx_weight": 0.3}),
    ("fix2 w=0.9", {"ctx_stream": True, "ctx_weight": 0.9}),
    ("fix2 key=gid", {"ctx_stream": True, "ctx_key": "gid"}),
    ("fix2 thresh=1.5", {"ctx_stream": True, "ctx_thresh": 1.5}),
    ("fix2 thresh=3.5", {"ctx_stream": True, "ctx_thresh": 3.5}),
    # -- third pass: every knob pointed the same way (more ctx signal), so
    #    combine the winning settings. Rows 14+ are selected on the same 8
    #    clips they are scored on -- confirm the winner on the held-out 20.
    ("fix2 gid,w=.9", {"ctx_stream": True, "ctx_key": "gid",
                       "ctx_weight": 0.9}),
    ("fix2 gid,th=1.5", {"ctx_stream": True, "ctx_key": "gid",
                         "ctx_thresh": 1.5}),
    ("fix2 gid,w=.9,th=1.5", {"ctx_stream": True, "ctx_key": "gid",
                              "ctx_weight": 0.9, "ctx_thresh": 1.5}),
    ("fix2 gid,w=.9,th=1.5 +fix3", {"ctx_stream": True, "ctx_key": "gid",
                                    "ctx_weight": 0.9, "ctx_thresh": 1.5,
                                    "centred_messages": True,
                                    "msg_normalise": True}),
    # -- Fix 4: the neural graph's own representation, scored directly -----
    ("fix4: attn-novelty", {"h_stream": True}),                       # 18
    ("fix4 key=gid", {"h_stream": True, "h_key": "gid"}),             # 19
    ("fix4 source=h", {"h_stream": True, "h_stream_source": "h"}),    # 20
    ("fix4 w=0.9", {"h_stream": True, "h_weight": 0.9}),              # 21
    ("fix4 th=1.5", {"h_stream": True, "h_thresh": 1.5}),             # 22
    ("fix4+fix3", {"h_stream": True, "centred_messages": True,        # 23
                   "msg_normalise": True}),
    ("fix4+fix2", {"h_stream": True, "ctx_stream": True}),            # 24
    # -- calibrated: deadband on, keyed per identity (measured separation on
    #    ST17 is +1.12 z for gid vs +0.73 for cls) ------------------------
    ("fix4 gid", {"h_stream": True, "h_key": "gid"}),                  # 25
    ("fix4 gid z0=1.5", {"h_stream": True, "h_key": "gid",             # 26
                         "h_z0": 1.5}),
    ("fix4 gid z0=1.0", {"h_stream": True, "h_key": "gid",             # 27
                         "h_z0": 1.0}),
    ("fix4 gid z0=1.25 w=.9", {"h_stream": True, "h_key": "gid",       # 28
                               "h_weight": 0.9}),
    ("fix4 gid + fix3", {"h_stream": True, "h_key": "gid",             # 29
                         "centred_messages": True, "msg_normalise": True}),
    # Row 30 is the winner so far: per-identity key, NO deadband. h_z0 must be
    # given explicitly because the field defaults to 1.25, and measured on the
    # dev subset the deadband costs 0.19 AUROC on Sp8 to recover 0.025 on
    # Sp10 -- it suppresses real signal at the low end of the z range.
    ("fix4 gid z0=0", {"h_stream": True, "h_key": "gid", "h_z0": 0.0}),  # 30
    # -- Fix 5: dwell duration, the missing elapsed-presence term ----------
    ("fix5: dwell (companions)", {"dwell_stream": True}),                # 31
    ("fix5 dwell key=gid", {"dwell_stream": True, "dwell_key": "gid"}),  # 32
    ("fix5+fix4", {"dwell_stream": True, "h_stream": True,               # 33
                   "h_key": "gid", "h_z0": 0.0}),
    # -- Identity fixes: the largest measured effect in the benchmark ------
    ("G2 exclusion", {"robust_gallery": True}),                          # 34
    ("G1 time-aware tracker", {"time_aware_tracker": True}),             # 35
    ("G1+G2", {"robust_gallery": True, "time_aware_tracker": True}),     # 36
    ("G1+G2+G3 reverify", {"robust_gallery": True,                       # 37
                           "time_aware_tracker": True,
                           "gal_reverify_every": 5}),
    ("G1+G2+G3+G4 ratio", {"robust_gallery": True,                       # 38
                           "time_aware_tracker": True,
                           "gal_reverify_every": 5, "gal_ratio": 0.05}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--rows", default="", help="comma-separated row indices")
    ap.add_argument("--out", default="graphfix/results.json")
    ap.add_argument("--osnet", action="store_true",
                    help="use the OSNet ReID embedder (needs the ML env)")
    ap.add_argument("--train", action="store_true",
                    help="fit L_pred on the a_train_* clips first")
    args = ap.parse_args()

    clips = [Path(p) for p in args.clips]
    rows = ROWS
    if args.rows:
        rows = [ROWS[int(i)] for i in args.rows.split(",")]

    print(f"{'row':32s} {'AUROC':>8s} {'no-edge':>9s} {'graph delta':>12s} "
          f"{'score range':>12s}")
    print("-" * 78)
    out = []
    for name, flags in rows:
        cfg = GraphFixConfig(**flags)
        s_on, labels = run(clips, cfg, train=args.train, osnet=args.osnet)
        cfg_off = GraphFixConfig(**flags)
        cfg_off.proximity_px = 0.0
        cfg_off.cooc_rules = False
        s_off, _ = run(clips, cfg_off, train=args.train, osnet=args.osnet)
        a_on, a_off = auroc(s_on, labels), auroc(s_off, labels)
        rng = max(abs(a - b) for a, b in zip(s_on, s_off))
        print(f"{name:32s} {a_on:8.4f} {a_off:9.4f} {a_on - a_off:+12.4f} "
              f"{rng:12.5f}")
        out.append({"row": name, "flags": flags, "auroc": a_on,
                    "auroc_no_edges": a_off, "graph_delta": a_on - a_off,
                    "max_abs_score_delta": rng})
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
