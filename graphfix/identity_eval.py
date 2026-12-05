"""Score the identity fixes on IDENTITY, not on AUROC.

AUROC runs take hours and mix the gallery's behaviour with everything
downstream. Gallery quality is directly measurable and cheap:

  gids/gt     ratio of resolved identities to true identities. 1.0 is
              perfect; 12.0 is ST7 shattering one person into twelve; 0.5 is
              ST17 collapsing two people into one.
  purity      fraction of observations whose gid maps to the majority gt_id
              for that gid (stgn.identity.gallery_purity).
  switches    ID-switch rate.
  impossible  observations where the assigned gid was ALSO assigned to a
              different gt_id in the same frame -- a provable error, since
              one identity cannot be in two places at once. This is what G2
              exists to drive to zero.

    conda run -n ML python -m graphfix.identity_eval --rows 0,34,35,36,37,38
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.data import load_clip_jsonl
from stgn.identity import gallery_purity, id_switch_rate

from .config import GraphFixConfig
from .embedder import make_embedder
from .eval import ROWS
from .model import GraphSTGN

DEFAULT = ["Sp7", "ST17", "ST7", "ST6", "ST10", "ST13", "ST18"]


def find(scen: str):
    for root in ("jsonl_st", "jsonl", "jsonl_tc"):
        d = Path(root) / scen
        if d.is_dir():
            return sorted(d.glob("*.jsonl"))
    return []


def run(scen: str, flags: dict, osnet: bool) -> dict:
    cfg = GraphFixConfig(**flags)
    cfg.gallery_probe_frames = 1
    model = GraphSTGN(cfg, embedder=make_embedder(cfg, osnet))
    assign, gts = [], set()
    impossible = 0
    with torch.no_grad():
        for clip in find(scen):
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
                for d in frame.detections:
                    if d.gt_id:
                        gts.add(d.gt_id)
                # per-frame: did one gid cover two different gt_ids?
                seen = defaultdict(set)
                for n in res.nodes:
                    gt = next((d.gt_id for d in frame.detections
                               if tuple(d.bbox) == tuple(n.bbox)), None)
                    if gt is None:
                        continue
                    assign.append((n.gid, gt))
                    seen[n.gid].add(gt)
                impossible += sum(len(v) - 1 for v in seen.values()
                                  if len(v) > 1)
            if clip_id is not None:
                model.end_clip(clip_id)
    n_gt = max(len(gts), 1)
    return {
        "gt_ids": len(gts),
        "gids": len(model.gallery),
        "ratio": len(model.gallery) / n_gt,
        "purity": gallery_purity(assign) if assign else float("nan"),
        "switches": id_switch_rate(assign) if assign else float("nan"),
        "impossible": impossible,
        "obs": len(assign),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="0,34,35,36,37,38")
    ap.add_argument("--scenarios", default=",".join(DEFAULT))
    ap.add_argument("--no-osnet", dest="osnet", action="store_false")
    ap.set_defaults(osnet=True)
    ap.add_argument("--out", default="graphfix/identity_eval.json")
    args = ap.parse_args()

    rows = [int(r) for r in args.rows.split(",")]
    scens = args.scenarios.split(",")
    out = {}
    for r in rows:
        name, flags = ROWS[r]
        print(f"\n=== row {r}: {name}  {flags or '{}'} ===")
        print(f"{'scen':7s} {'gt':>3s} {'gids':>5s} {'ratio':>6s} "
              f"{'purity':>7s} {'switch':>7s} {'impossible':>11s}")
        agg = []
        for s in scens:
            res = run(s, flags, args.osnet)
            out.setdefault(str(r), {})[s] = res
            agg.append(res)
            print(f"{s:7s} {res['gt_ids']:3d} {res['gids']:5d} "
                  f"{res['ratio']:6.2f} {res['purity']:7.3f} "
                  f"{res['switches']:7.3f} {res['impossible']:11d}", flush=True)
        n = len(agg)
        print(f"{'MEAN':7s} {'':3s} {'':5s} "
              f"{sum(a['ratio'] for a in agg)/n:6.2f} "
              f"{sum(a['purity'] for a in agg)/n:7.3f} "
              f"{sum(a['switches'] for a in agg)/n:7.3f} "
              f"{sum(a['impossible'] for a in agg):11d}")
        Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
