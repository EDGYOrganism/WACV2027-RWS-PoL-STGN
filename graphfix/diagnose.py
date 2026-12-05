"""Measure how much the graph mechanism actually contributes.

Runs the unmodified `stgn` model over a set of clips twice -- once as-is and
once with every edge removed (proximity_px = 0) -- and reports:

  * edge density (frames that have any edge at all)
  * message magnitude relative to the encoder input it is added to
  * how many LIF spikes the messages actually flip
  * how far the GAT embedding moves when neighbours are present
  * the frame-score delta and the AUROC delta between the two runs

The last number is the one that matters: if AUROC is identical with and
without edges, the graph is inert regardless of what happens inside it.

    python -m graphfix.diagnose real_jsonl/ped2_flat/*.jsonl
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn import graph as graph_mod
from stgn.config import STGNConfig
from stgn.data import load_clip_jsonl
from stgn.model import STGN
from graphfix.embedder import make_embedder


class Probe:
    """Collects the internal magnitudes by wrapping the graph functions."""

    def __init__(self):
        self.msg_norm: list[float] = []
        self.x_norm: list[float] = []
        self.edges_per_frame: list[int] = []
        self.nodes_per_frame: list[int] = []
        self.spikes_flipped: list[float] = []
        self.h_shift: list[float] = []
        self.active = True

    def summary(self) -> dict:
        def m(v):
            return statistics.mean(v) if v else float("nan")
        frames = len(self.edges_per_frame)
        with_edge = sum(1 for e in self.edges_per_frame if e > 0)
        multi = sum(1 for n in self.nodes_per_frame if n > 1)
        return {
            "frames": frames,
            "frames_with_edge": with_edge,
            "frac_frames_with_edge": with_edge / max(frames, 1),
            "frac_multinode_frames_with_edge": with_edge / max(multi, 1),
            "mean_edges_per_frame": m(self.edges_per_frame),
            "mean_msg_l2": m(self.msg_norm),
            "mean_x_l2": m(self.x_norm),
            "msg_to_x_ratio": m(self.msg_norm) / max(m(self.x_norm), 1e-9),
            "mean_frac_spikes_flipped_by_msg": m(self.spikes_flipped),
            "mean_h_relative_shift": m(self.h_shift),
        }


def instrument(model: STGN, probe: Probe) -> None:
    """Monkeypatch model.step's internals via hooks on the pieces we care
    about. Done by wrapping aggregate_messages / the LIF / the GAT rather
    than duplicating step(), so the measured path is the real one.
    """
    orig_agg = graph_mod.aggregate_messages
    orig_lif = model.lif.forward
    orig_gat = model.gat.forward

    state = {"msgs": {}, "inputs": []}

    def agg(edges, spikes, d_total, t_steps, lam):
        out = orig_agg(edges, spikes, d_total, t_steps, lam)
        if not probe.active:
            return out
        state["msgs"] = out
        probe.edges_per_frame.append(len(edges))
        for m in out.values():
            probe.msg_norm.append(float(m.norm()))
        return out

    def lif(inp, v=None):
        s, v_out = orig_lif(inp, v)
        # what would this node have done with no incoming message?
        msgs = state["msgs"]
        for m in msgs.values():
            if m.shape == inp.shape and torch.allclose(inp - m, (inp - m).round()):
                base = inp - m
                s0, _ = orig_lif(base, v)
                probe.x_norm.append(float(base.norm()))
                probe.spikes_flipped.append(
                    float((s != s0).float().mean()))
                break
        return s, v_out

    def gat(spikes, edges):
        h = orig_gat(spikes, edges)
        if edges:
            h0 = orig_gat(spikes, [])
            for a, b in zip(h, h0):
                probe.h_shift.append(
                    float((a - b).norm() / (b.norm() + 1e-8)))
        return h

    graph_mod.aggregate_messages = agg
    # model.py imported the symbol directly, so patch there too
    import stgn.model as model_mod
    model_mod.aggregate_messages = agg
    model.lif.forward = lif
    model.gat.forward = gat


def auroc(scores: list[float], labels: list[int]) -> float:
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    # rank-based (handles ties by average rank)
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r_pos = sum(r for r, (_, l) in zip(ranks, pairs) if l)
    return (r_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def run(clips: list[Path], cfg: STGNConfig, probe: Probe | None = None,
        osnet: bool = False):
    model = STGN(cfg, embedder=make_embedder(cfg, osnet))
    if probe is not None:
        instrument(model, probe)
    scores, labels, nodes_pf = [], [], []
    with torch.no_grad():
        for path in clips:
            clip_id = None
            for frame in load_clip_jsonl(path):
                clip_id = frame.clip_id
                image = None
                if frame.image_path and frame.detections:
                    try:
                        from PIL import Image
                        image = Image.open(path.parent / frame.image_path)
                    except Exception:
                        image = None
                res = model.step(frame, image=image)
                scores.append(res.score)
                labels.append(int(frame.gt_anomaly or 0))
                nodes_pf.append(res.n_nodes)
                if probe is not None:
                    probe.nodes_per_frame.append(res.n_nodes)
            if clip_id is not None:
                model.end_clip(clip_id)
    return scores, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--osnet", action="store_true")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only the first N clips (speed)")
    args = ap.parse_args()

    clips = [Path(p) for p in args.clips]
    if args.limit:
        clips = clips[:args.limit]

    probe = Probe()
    cfg_on = STGNConfig()
    s_on, labels = run(clips, cfg_on, probe, osnet=args.osnet)

    probe.active = False
    cfg_off = STGNConfig()
    cfg_off.proximity_px = 0.0        # no edge can ever form
    cfg_off.cooc_rules = False        # and no relational scene rule either
    s_off, _ = run(clips, cfg_off, osnet=args.osnet)

    print("== graph internals ==")
    for k, v in probe.summary().items():
        print(f"  {k:38s} {v}")

    d = [abs(a - b) for a, b in zip(s_on, s_off)]
    changed = sum(1 for x in d if x > 1e-9)
    print("\n== effect on the frame score ==")
    print(f"  frames                                 {len(d)}")
    print(f"  frames whose score changed at all      {changed} "
          f"({changed / max(len(d), 1):.3%})")
    print(f"  max |delta score|                      {max(d) if d else 0:.6f}")
    print(f"  mean |delta score|                     "
          f"{statistics.mean(d) if d else 0:.8f}")
    print("\n== effect on AUROC ==")
    a_on, a_off = auroc(s_on, labels), auroc(s_off, labels)
    print(f"  AUROC with graph                       {a_on:.4f}")
    print(f"  AUROC with every edge removed          {a_off:.4f}")
    print(f"  delta                                  {a_on - a_off:+.4f}")


if __name__ == "__main__":
    main()
