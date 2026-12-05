"""Run the STGN over one or more Unreal-generated clips.

    python -m stgn.run clip1.jsonl clip2.jsonl --train --out scores.jsonl

Each input is a per-clip JSONL sidecar following the data contract (§2).
Images are loaded from `image_path` (relative to the sidecar) when present;
without images the fallback embedder degrades to bbox-hash embeddings, which
is fine for smoke-testing but useless for real identity resolution — plug in
a real ReID model for actual runs.

Outputs one JSON line per frame: frame score, per-node (gid, z, score), and
— when gt fields are present — enough to compute AUC offline. Gallery purity
and ID-switch rate are printed at the end whenever gt_id is available (§3).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from .config import STGNConfig
from .data import load_clip_jsonl
from .identity import gallery_purity, id_switch_rate
from .model import STGN
from .trainer import Trainer


def main() -> None:
    ap = argparse.ArgumentParser(description="Spiking Temporal Graph Network")
    ap.add_argument("clips", nargs="+", help="per-clip JSONL sidecars")
    ap.add_argument("--train", action="store_true",
                    help="optimise L_pred online (NEVER on the eval split)")
    ap.add_argument("--bce", action="store_true",
                    help="add supervised BCE term (requires gt_anomaly)")
    ap.add_argument("--out", default="stgn_scores.jsonl")
    ap.add_argument("--probe-frames", type=int, default=None,
                    help="override gallery_probe_frames — use 1 for sparsely "
                         "sampled clips where IoU tracks never span the "
                         "default probe window")
    args = ap.parse_args()

    cfg = STGNConfig()
    if args.probe_frames is not None:
        cfg.gallery_probe_frames = args.probe_frames
    model = STGN(cfg)
    trainer = Trainer(model, cfg, use_bce=args.bce) if args.train else None

    # Persistent state (gallery, phase memory, co-occurrence, scene priors)
    # assumes time moves forward: process clips in chronological order of
    # their first frame, whatever order they were passed on the CLI.
    def _first_ts(p):
        for fr in load_clip_jsonl(p):
            return fr.timestamp
        return None
    keyed = [(_first_ts(p) or datetime.max, p) for p in map(Path, args.clips)]
    clips = [p for _, p in sorted(keyed, key=lambda kp: kp[0])]

    id_assignments = []          # (gid, gt_id) for purity — eval only
    with open(args.out, "w") as out:
        for clip_path in clips:
            clip_id = None
            for frame in load_clip_jsonl(clip_path):
                clip_id = frame.clip_id
                image = None
                if frame.image_path and frame.detections:
                    try:
                        from PIL import Image
                        image = Image.open(clip_path.parent / frame.image_path)
                    except Exception:
                        image = None
                res = model.step(frame, image=image)
                if trainer is not None:
                    trainer.step(res, frame.gt_anomaly)
                # eval bookkeeping only — gt never touches the model
                for n in res.nodes:
                    gt = next((d.gt_id for d in frame.detections
                               if tuple(d.bbox) == tuple(n.bbox)), None)
                    if gt is not None:
                        id_assignments.append((n.gid, gt))
                out.write(json.dumps({
                    "clip_id": frame.clip_id,
                    "frame_id": frame.frame_id,
                    "score": res.score,
                    "gt_anomaly": frame.gt_anomaly,
                    "events": res.events,
                    "nodes": [{"gid": n.gid, "cls": n.cls, "z": n.z,
                               "z_loc": n.z_loc, "scene": n.scene,
                               "score": n.score,
                               "warming_up": n.warming_up}
                              for n in res.nodes],
                }) + "\n")
            if clip_id is not None:
                model.end_clip(clip_id)

    print(f"wrote {args.out}; gallery size = {len(model.gallery)}")
    if id_assignments:
        print(f"gallery purity   = {gallery_purity(id_assignments):.3f}")
        print(f"ID-switch rate   = {id_switch_rate(id_assignments):.3f}")
        print("(evaluate these BEFORE trusting any temporal number — §3)")


if __name__ == "__main__":
    main()
