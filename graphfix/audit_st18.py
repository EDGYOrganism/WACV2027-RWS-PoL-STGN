"""Audit the ST18 result before it is trusted.

ST18's anomaly is a missing group member: Grp_A/B/C/D appear together on 16
normal days, and on day15 Grp_C is absent. Fix 4 raises AUROC 0.6662 -> 0.7095
with a graph delta of +0.0552, which is the only clean positive result in the
benchmark. Three things have to hold before that means anything.

  1. SEED STABILITY. Everything so far is a single seed. A +0.043 that moves
     +/-0.04 across seeds is noise.
  2. NOT A COUNTING EFFECT. The anomaly is "one fewer entity", so a detector
     that merely counts detections is legitimate but is NOT a graph
     contribution. If the model's score is explained by n_det, the graph is
     not reading the group relation -- it is reading the headcount. This is
     the check Sp8 failed.
  3. ATTRIBUTION. Does the score rise on the anomalous day specifically, and
     on the frames where the group is actually incomplete?

Usage:
    conda run -n ML python -m graphfix.audit_st18 --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.data import load_clip_jsonl
from stgn.trainer import Trainer

from .config import GraphFixConfig
from .embedder import make_embedder
from .model import GraphSTGN
from .eval import ROWS
from .scenarios import auroc

CLIPS = []
FIX4 = {"h_stream": True, "h_key": "gid", "h_z0": 0.0}
FLAGS = dict(FIX4)   # overridden by --row


def run(flags: dict, seed: int, no_edges: bool, osnet: bool):
    cfg = GraphFixConfig(**flags)
    cfg.gallery_probe_frames = 1
    cfg.seed = seed
    if no_edges:
        cfg.proximity_px = 0.0
    model = GraphSTGN(cfg, embedder=make_embedder(cfg, osnet))
    trainer = Trainer(model, cfg, use_bce=False)
    rows = []
    for clip in CLIPS:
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
                "clip": frame.clip_id, "hhmm": frame.timestamp.strftime("%H:%M"),
                "gt": int(frame.gt_anomaly or 0), "score": res.score,
                "n_nodes": res.n_nodes, "n_edges": res.n_edges,
                "n_det": len(frame.detections),
                "ids": sorted({d.gt_id for d in frame.detections if d.gt_id}),
            })
        if clip_id is not None:
            model.end_clip(clip_id)
    return rows


def score(rows):
    vis = [r for r in rows if r["n_nodes"] > 0]
    pos = [r["score"] for r in vis if r["gt"] == 1]
    neg = [r["score"] for r in vis if r["gt"] == 0]
    return auroc(pos, neg), vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--row", type=int, default=-1,
                    help="index into eval.ROWS; default is the Fix-4 config")
    ap.add_argument("--scenario", default="ST18")
    ap.add_argument("--no-osnet", dest="osnet", action="store_false")
    ap.set_defaults(osnet=True)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    global CLIPS, FIX4
    CLIPS = sorted(Path("jsonl_st") / args.scenario for _ in [0])[0].glob("*.jsonl")
    CLIPS = sorted(CLIPS)
    if args.row >= 0:
        FIX4 = ROWS[args.row][1]
    print(f"scenario={args.scenario}  config={FIX4}")

    # ---- 2. counting baselines, computed once (label-free) ----------------
    rows0 = run({}, seeds[0], False, args.osnet)
    _, vis = score(rows0)
    print("== counting baselines on the scored subset ==")
    for nm, fn in [("n_det", lambda r: float(r["n_det"])),
                   ("n_nodes", lambda r: float(r["n_nodes"])),
                   ("n_edges", lambda r: float(r["n_edges"])),
                   ("n_ids", lambda r: float(len(r["ids"]))),
                   ("Grp_C_absent",
                    lambda r: 0.0 if "Grp_C" in r["ids"] else 1.0)]:
        p = [fn(r) for r in vis if r["gt"] == 1]
        n = [fn(r) for r in vis if r["gt"] == 0]
        print(f"  {nm:14s} AUROC = {auroc(p, n):.4f}")

    # ---- 1. seed stability ------------------------------------------------
    print("\n== seed sweep ==")
    print(f"{'seed':>5s} {'base':>8s} {'fix4':>8s} {'delta':>8s} "
          f"{'fix4 noedge':>12s} {'graphD':>8s}")
    base_a, fix_a, gd = [], [], []
    per_seed = {}
    for s in seeds:
        rb = rows0 if s == seeds[0] else run({}, s, False, args.osnet)
        ab, _ = score(rb)
        rf = run(FIX4, s, False, args.osnet)
        af, visf = score(rf)
        rn = run(FIX4, s, True, args.osnet)
        an, _ = score(rn)
        base_a.append(ab); fix_a.append(af); gd.append(af - an)
        per_seed[s] = {"base": ab, "fix4": af, "fix4_no_edges": an}
        if s == seeds[0]:
            per_seed["_rows_fix4"] = visf
        print(f"{s:5d} {ab:8.4f} {af:8.4f} {af-ab:+8.4f} {an:12.4f} "
              f"{af-an:+8.4f}", flush=True)

    def ms(v):
        return (statistics.mean(v),
                statistics.stdev(v) if len(v) > 1 else 0.0)
    mb, sb = ms(base_a); mf, sf = ms(fix_a); mg, sg = ms(gd)
    print(f"{'mean':>5s} {mb:8.4f} {mf:8.4f} {mf-mb:+8.4f} {'':12s} {mg:+8.4f}")
    print(f"{'sd':>5s} {sb:8.4f} {sf:8.4f} {'':8s} {'':12s} {sg:8.4f}")
    verdict = ("STABLE" if abs(mf - mb) > 2 * max(sf, sb, 1e-9)
               else "WITHIN NOISE")
    print(f"  gain {mf-mb:+.4f} vs seed sd {max(sf, sb):.4f}  -> {verdict}")

    # ---- 3. attribution ---------------------------------------------------
    visf = per_seed["_rows_fix4"]
    print("\n== per-day mean score (fix4, seed %d) ==" % seeds[0])
    days = {}
    for r in visf:
        days.setdefault(r["clip"], []).append(r["score"])
    for d in sorted(days):
        mark = "  <-- ANOMALOUS DAY" if any(
            r["gt"] for r in visf if r["clip"] == d) else ""
        print(f"  {d:10s} n={len(days[d]):4d} mean={statistics.mean(days[d]):.4f}"
              f"{mark}")
    anom = [r for r in visf if r["gt"] == 1]
    norm = [r for r in visf if r["gt"] == 0]
    withC = [r for r in anom if "Grp_C" in r["ids"]]
    print(f"\n  anomalous frames: {len(anom)} "
          f"(of which {len(withC)} still contain Grp_C)")
    print(f"  mean score  anom={statistics.mean([r['score'] for r in anom]):.4f}"
          f"  normal={statistics.mean([r['score'] for r in norm]):.4f}")

    Path(f"graphfix/audit_{args.scenario}.json").write_text(json.dumps(
        {str(k): v for k, v in per_seed.items()
         if not str(k).startswith("_")}, indent=2))
    print("\nwrote graphfix/audit_st18.json")


if __name__ == "__main__":
    main()
