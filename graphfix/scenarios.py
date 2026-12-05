"""Scenario-level graph ablation — the benchmark that actually matters.

Matches the protocol in `tools/eval_scenario_v2.py`: OSNet embedder,
`gallery_probe_frames = 1`, one chronological pass per scenario with the
self-supervised trainer running online, and the visible-frames AUROC as the
headline except where the anomaly is an absence or the visible set has no
normal frames.

Three arms per configuration, because on the scenarios the graph has two
distinct routes to the score and lumping them hides which one is dead:

  full      as configured
  no_edges  proximity_px = 0. No edge forms, so there are no messages, no
            GAT neighbourhood, and nothing is ever written to the
            co-occurrence log. Kills the graph entirely.
  no_cooc   cooc_rules = False with edges intact. The symbolic relational
            rules in scene.py (ST6/ST9/ST17 pair novelty, ST1 habitual
            partner) are switched off but message passing and attention still
            run. `full - no_cooc` is what the NEURAL graph contributes;
            `no_cooc - no_edges` is what the symbolic rules contribute.

    conda run -n ML python -m graphfix.scenarios --row 0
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

SCENARIO_ROOTS = ["jsonl", "jsonl_st", "jsonl_tc"]

# The anomaly IS the subject's absence, so every positive frame is off-screen
# by construction and a visible-only metric is undefined (see eval_scenario).
ABSENCE = {"T4"}


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    allv = sorted(pos + neg)
    ranks, i = {}, 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[allv[i]] = (i + j) / 2.0 + 1
        i = j + 1
    s = sum(ranks[v] for v in pos)
    return (s - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def discover(only: list[str] | None = None) -> dict[str, list[Path]]:
    out = {}
    for root in SCENARIO_ROOTS:
        rp = Path(root)
        if not rp.is_dir():
            continue
        for d in sorted(rp.iterdir()):
            if d.is_dir():
                clips = sorted(d.glob("*.jsonl"))
                if clips and (not only or d.name in only):
                    out[d.name] = clips
    return out


def score_scenario(clips: list[Path], cfg: GraphFixConfig, osnet: bool):
    """One chronological pass with the trainer online, as eval_scenario does.
    Returns (scores, labels, n_nodes) per frame.
    """
    model = GraphSTGN(cfg, embedder=make_embedder(cfg, osnet))
    trainer = Trainer(model, cfg, use_bce=False)
    rows = []
    for clip in clips:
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
            rows.append((res.score, int(frame.gt_anomaly or 0), res.n_nodes,
                         res.n_edges))
        if clip_id is not None:
            model.end_clip(clip_id)
    return rows


def headline(name: str, rows) -> tuple[float, str]:
    """Visible-frames AUROC, except for absence scenarios and those whose
    visible set contains no normal frames (then it is undefined).
    """
    vis = [r for r in rows if r[2] > 0]
    pos_v = [r[0] for r in vis if r[1] == 1]
    neg_v = [r[0] for r in vis if r[1] == 0]
    if name in ABSENCE or not neg_v or not pos_v:
        pos = [r[0] for r in rows if r[1] == 1]
        neg = [r[0] for r in rows if r[1] == 0]
        return auroc(pos, neg), "all"
    return auroc(pos_v, neg_v), "visible"


ARMS = {
    "full": {},
    "oracle": {"oracle_identity": True},
    "oracle_no_edges": {"oracle_identity": True, "proximity_px": 0.0},
    "no_edges": {"proximity_px": 0.0},
    "no_cooc": {"cooc_rules": False},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int, default=0, help="index into eval.ROWS")
    ap.add_argument("--arms", default="full,no_edges,no_cooc")
    ap.add_argument("--only", default="", help="comma-separated scenario names")
    ap.add_argument("--osnet", action="store_true", default=True)
    ap.add_argument("--no-osnet", dest="osnet", action="store_false")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    name, flags = ROWS[args.row]
    arms = args.arms.split(",")
    scenarios = discover(args.only.split(",") if args.only else None)
    print(f"row {args.row}: {name}   flags={flags or '{}'}")
    print(f"{len(scenarios)} scenarios, arms={arms}, osnet={args.osnet}\n")

    hdr = f"{'scenario':12s} {'metric':8s} {'edges':>7s} " + \
        " ".join(f"{a:>9s}" for a in arms)
    print(hdr)
    print("-" * len(hdr))

    results, means = {}, {a: [] for a in arms}
    for sname, clips in scenarios.items():
        row_out, metric, n_edge = {}, "", 0
        for arm in arms:
            cfg = GraphFixConfig(**flags)
            cfg.gallery_probe_frames = 1        # sparse clips (eval_scenario)
            for k, v in ARMS[arm].items():
                setattr(cfg, k, v)
            rows = score_scenario(clips, cfg, args.osnet)
            a, metric = headline(sname, rows)
            row_out[arm] = a
            if arm == "full":
                n_edge = sum(r[3] for r in rows)
            if a == a:                          # not nan
                means[arm].append(a)
        results[sname] = row_out
        cells = " ".join(f"{row_out[a]:9.4f}" for a in arms)
        print(f"{sname:12s} {metric:8s} {n_edge:7d} {cells}", flush=True)
        # written after every scenario: these runs take hours and a crash or
        # a timeout must not cost the scenarios already scored
        if args.out:
            Path(args.out).write_text(json.dumps(
                {"row": name, "flags": flags, "arms": arms,
                 "results": results}, indent=2))

    print("-" * len(hdr))
    cells = " ".join(
        f"{sum(means[a]) / len(means[a]) if means[a] else float('nan'):9.4f}"
        for a in arms)
    print(f"{'MEAN':12s} {'':8s} {'':>7s} {cells}")
    if "full" in arms and "no_edges" in arms:
        d = [results[s]["full"] - results[s]["no_edges"] for s in results
             if results[s]["full"] == results[s]["full"]]
        nz = [x for x in d if abs(x) > 1e-9]
        print(f"\ngraph delta (full - no_edges): mean {sum(d)/len(d):+.4f}, "
              f"nonzero on {len(nz)}/{len(d)} scenarios")
    if "no_cooc" in arms and "no_edges" in arms:
        d = [results[s]["no_cooc"] - results[s]["no_edges"] for s in results
             if results[s]["no_cooc"] == results[s]["no_cooc"]]
        nz = [x for x in d if abs(x) > 1e-9]
        print(f"neural graph only (no_cooc - no_edges): mean "
              f"{sum(d)/len(d):+.4f}, nonzero on {len(nz)}/{len(d)}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"row": name, "flags": flags, "results": results}, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
