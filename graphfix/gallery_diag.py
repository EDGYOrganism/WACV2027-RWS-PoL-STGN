"""Localise the identity failure: tracker, or gallery matcher?

They need opposite fixes, so guessing is expensive. Three quantities, all
computed against gt_id:

  track impurity   one track_id covering several gt_ids. The IoU tracker has
                   linked two different people. The gallery cannot recover
                   from this: `resolve` binds a track to a gid on its probe
                   window and then returns that gid for the track's lifetime
                   without re-checking the embedding, so a tracker swap is
                   permanent.
  track splitting  one gt_id spread over many track_ids. Normal when clips
                   are sampled minutes apart -- IoU across a 5-minute gap is
                   meaningless -- and harmless IF the gallery re-matches each
                   fragment to the same gid.
  match failure    two probes of the SAME gt_id whose cosine similarity falls
                   below the threshold (-> spurious new identity), and two
                   probes of DIFFERENT gt_ids above it (-> merge).

The last one is measured on the probe embeddings the gallery actually sees,
not on raw per-frame crops, because `resolve` matches the mean of the probe
window.

    conda run -n ML python -m graphfix.gallery_diag ST7 ST17 ST6 Sp7 ST10
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.config import STGNConfig
from stgn.data import IoUTracker, load_clip_jsonl
from stgn.identity import OSNetEmbedder


def find(scen: str) -> list[Path]:
    for root in ("jsonl_st", "jsonl", "jsonl_tc"):
        d = Path(root) / scen
        if d.is_dir():
            return sorted(d.glob("*.jsonl"))
    raise SystemExit(f"no such scenario: {scen}")


def diagnose(scen: str, emb, thresh: float) -> dict:
    cfg = STGNConfig()
    tracker = IoUTracker()
    # track key -> gt_ids seen on it; gt_id -> track keys
    track_gts: dict[str, Counter] = defaultdict(Counter)
    gt_tracks: dict[str, set] = defaultdict(set)
    # one mean embedding per (clip, track) -- what resolve() matches on
    track_emb: dict[str, list] = defaultdict(list)
    track_gt: dict[str, str] = {}
    n_frames = 0

    for clip in find(scen):
        tracker.reset()
        for frame in load_clip_jsonl(clip):
            n_frames += 1
            image = None
            if frame.image_path and frame.detections:
                try:
                    from PIL import Image
                    image = Image.open(frame.image_path)
                except Exception:
                    image = None
            for track_id, det, _ in tracker.update(list(frame.detections)):
                if not det.gt_id:
                    continue
                key = f"{frame.clip_id}::{track_id}"
                track_gts[key][det.gt_id] += 1
                gt_tracks[det.gt_id].add(key)
                v = emb(image, det.bbox)
                track_emb[key].append(v / (v.norm() + 1e-8))
                track_gt[key] = track_gts[key].most_common(1)[0][0]

    impure = {k: dict(c) for k, c in track_gts.items() if len(c) > 1}
    means = {k: torch.stack(v).mean(dim=0) for k, v in track_emb.items()}
    means = {k: v / (v.norm() + 1e-8) for k, v in means.items()}

    same_below, same_tot, diff_above, diff_tot = 0, 0, 0, 0
    same_sims, diff_sims = [], []
    keys = list(means)
    for a, b in itertools.combinations(keys, 2):
        s = float(torch.dot(means[a], means[b]))
        if track_gt[a] == track_gt[b]:
            same_tot += 1
            same_sims.append(s)
            if s < thresh:
                same_below += 1
        else:
            diff_tot += 1
            diff_sims.append(s)
            if s >= thresh:
                diff_above += 1

    def med(x):
        return sorted(x)[len(x) // 2] if x else float("nan")

    return {
        "scenario": scen,
        "frames": n_frames,
        "gt_ids": len(gt_tracks),
        "tracks": len(track_gts),
        "impure_tracks": len(impure),
        "impure_examples": dict(list(impure.items())[:3]),
        "tracks_per_gt": {g: len(t) for g, t in gt_tracks.items()},
        "same_pairs": same_tot,
        "same_below_thresh": same_below,
        "same_split_rate": same_below / max(same_tot, 1),
        "diff_pairs": diff_tot,
        "diff_above_thresh": diff_above,
        "diff_merge_rate": diff_above / max(diff_tot, 1),
        "same_sim_median": med(same_sims),
        "diff_sim_median": med(diff_sims),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="+")
    ap.add_argument("--thresh", type=float, default=0.70)
    ap.add_argument("--out", default="graphfix/gallery_diag.json")
    args = ap.parse_args()

    emb = OSNetEmbedder()
    out = {}
    print(f"{'scen':6s} {'gts':>4s} {'trks':>5s} {'impure':>7s} "
          f"{'split%':>7s} {'merge%':>7s} {'same_md':>8s} {'diff_md':>8s}  verdict")
    print("-" * 82)
    for s in args.scenarios:
        r = diagnose(s, emb, args.thresh)
        out[s] = r
        v = []
        if r["impure_tracks"]:
            v.append("TRACKER")
        if r["same_split_rate"] > 0.2:
            v.append("SPLIT")
        if r["diff_merge_rate"] > 0.05:
            v.append("MERGE")
        print(f"{s:6s} {r['gt_ids']:4d} {r['tracks']:5d} {r['impure_tracks']:7d} "
              f"{100*r['same_split_rate']:6.1f}% {100*r['diff_merge_rate']:6.1f}% "
              f"{r['same_sim_median']:8.3f} {r['diff_sim_median']:8.3f}  "
              f"{','.join(v) or 'ok'}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
