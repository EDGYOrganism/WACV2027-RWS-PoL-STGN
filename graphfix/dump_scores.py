"""Dump per-frame model scores for one scenario, with enough context to ask
where a scenario is failing rather than only how much.

Written for ST19, whose anomaly is a DURATION property: Dwl_B outstays the
normal two-hour visit on a two-person day. Every visible frame of the
anomalous day carries the positive label, including the ~38% that occur
before the anomaly is observable at all and are pixel-identical to normal
days. Splitting the AUROC at the onset separates "the model cannot see the
anomaly" from "the label covers frames where there is nothing to see".

    conda run -n ML python -m graphfix.dump_scores ST19 jsonl_st --onset 09:35
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.data import load_clip_jsonl
from stgn.trainer import Trainer

from .config import GraphFixConfig
from .embedder import make_embedder
from .eval import ROWS
from .model import GraphSTGN
from .scenarios import auroc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("root", nargs="?", default="jsonl_st")
    ap.add_argument("--onset", default="",
                    help="HH:MM after which the anomaly is observable")
    ap.add_argument("--out", default="")
    ap.add_argument("--row", type=int, default=0,
                    help="index into eval.ROWS -- which configuration to dump")
    ap.add_argument("--no-osnet", dest="osnet", action="store_false")
    ap.set_defaults(osnet=True)
    args = ap.parse_args()

    name, flags = ROWS[args.row]
    print(f"row {args.row}: {name}  flags={flags or '{}'}")
    cfg = GraphFixConfig(**flags)
    cfg.gallery_probe_frames = 1
    model = GraphSTGN(cfg, embedder=make_embedder(cfg, args.osnet))
    trainer = Trainer(model, cfg, use_bce=False)

    rows = []
    for clip in sorted((Path(args.root) / args.scenario).glob("*.jsonl")):
        clip_id = None
        for frame in load_clip_jsonl(clip):
            clip_id = frame.clip_id
            image = None
            if frame.image_path and frame.detections:
                try:
                    from PIL import Image
                    image = Image.open(frame.image_path)
                except Exception:
                    image = None
            res = model.step(frame, image=image)
            trainer.step(res, frame.gt_anomaly)
            rows.append({
                "clip": frame.clip_id,
                "frame_id": frame.frame_id,
                "ts": frame.timestamp.isoformat(),
                "hhmm": frame.timestamp.strftime("%H:%M"),
                "gt": int(frame.gt_anomaly or 0),
                "score": res.score,
                "n_nodes": res.n_nodes,
                "n_edges": res.n_edges,
                "z": max((n.z for n in res.nodes), default=0.0),
                "scene": max((n.scene for n in res.nodes), default=0.0),
                "gids": sorted({n.gid for n in res.nodes}),
            })
        if clip_id is not None:
            model.end_clip(clip_id)

    out = Path(args.out or f"graphfix/scores_{args.scenario}.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    vis = [r for r in rows if r["n_nodes"] > 0]
    pos = [r["score"] for r in vis if r["gt"] == 1]
    neg = [r["score"] for r in vis if r["gt"] == 0]
    print(f"{args.scenario}: {len(rows)} frames, {len(vis)} visible, "
          f"{len(pos)} positive")
    print(f"  AUROC (visible, all positives) = {auroc(pos, neg):.4f}")

    if args.onset:
        late = [r["score"] for r in vis if r["gt"] == 1 and r["hhmm"] >= args.onset]
        early = [r["score"] for r in vis if r["gt"] == 1 and r["hhmm"] < args.onset]
        print(f"  positives after {args.onset} (anomaly observable): {len(late)}")
        print(f"    AUROC = {auroc(late, neg):.4f}")
        print(f"  positives before {args.onset} (nothing to see): {len(early)}")
        print(f"    AUROC = {auroc(early, neg):.4f}   "
              f"(0.5 is the CORRECT answer here)")
        # what a perfect onset-aware detector would score against these labels
        n = len(late) + len(early)
        if n:
            ceiling = (len(late) * 1.0 + len(early) * 0.5) / n
            print(f"  ceiling for a perfect detector vs shipped labels "
                  f"= {ceiling:.4f}")
        print(f"  mean score: early={sum(early)/max(len(early),1):.4f} "
              f"late={sum(late)/max(len(late),1):.4f} "
              f"normal={sum(neg)/max(len(neg),1):.4f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
