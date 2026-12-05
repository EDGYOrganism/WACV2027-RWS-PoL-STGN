"""The full Spiking Temporal Graph Network, one frame at a time.

Pipeline per frame (spec §12 order):
  0. track -> ReID embed -> IdentityGallery.resolve -> global_id
  2. population encoding (identity, place, shared time, motion) -> x_i [D,T]
  4. proximity edges, real-dt time-decayed xcorr messages, per-node
     aggregation, ONE LIF update per node (state keyed by global_id)
  5. Spiking-GAT -> h_i
  6. dual-stream readout: phase z-score (gated EMA) + next-frame predictive
     loss -> joint score; frame score = max_i

All persistent state (v, s_history, mu, sigma, co-occurrence, h buffer) is
keyed by global_id. v and s are detached before storage (TBPTT = 1 frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import nn

from .attention import SpikingGAT
from .config import LAYERS, STGNConfig
from .data import Detection, Frame, IoUTracker
from .encoders import PopulationEncoder
from .graph import CooccurrenceLog, aggregate_messages, build_edges
from .identity import IdentityGallery
from .memory import LIFMemoryCell, PhaseMemory
from .readout import PredictiveReadout, frame_score, joint_score
from .scene import NodeObs, SceneContext, cell_of
from .sync import SynchronyMemory


class RandomProjectionEmbedder:
    """Fallback ReID embedder for pipelines without a trained ReID model:
    deterministic random projection of a downsampled grayscale crop.
    Swap in a real ReID network via STGN(embedder=...) for production —
    gallery purity (§3) should be measured for whichever embedder is used.
    """

    def __init__(self, dim: int = 512, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.proj = torch.randn(dim, 32 * 32, generator=g) / 32.0

    def __call__(self, image, bbox) -> torch.Tensor:
        if image is None:                       # no pixels available
            g = torch.Generator().manual_seed(hash(tuple(bbox)) % (2**31))
            return torch.randn(self.proj.shape[0], generator=g)
        crop = image.convert("L").crop([int(v) for v in bbox]).resize((32, 32))
        x = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8)
        # NOTE: do NOT photometrically normalise (x - mean) / std here. This
        # projection is random, not learned, so its cosine structure rests on
        # the brightness component; removing it drops same-identity crop
        # similarity from a median of 0.96 to 0.33 and shatters the gallery
        # (measured on T6: 2 identities -> 41). A real ReID backbone should
        # be used if illumination invariance is needed.
        return self.proj @ (x.float() / 255.0)


@dataclass
class NodeResult:
    gid: int
    track_id: int
    cls: str
    bbox: tuple
    z: float
    warming_up: bool
    l_pred: torch.Tensor | None      # LIVE tensor (or None)
    score: float
    z_loc: float = 0.0
    scene: float = 0.0               # scene-prior score (relations, place, ...)
    sync: float = 0.0                # spike-synchrony novelty (§7.1)


@dataclass
class FrameResult:
    frame_id: int
    score: float                     # max_i A_i (and frame-level events)
    nodes: list[NodeResult]
    pred_losses: list[torch.Tensor]  # live tensors for the trainer
    n_nodes: int = 0
    n_edges: int = 0                 # frames the pairwise streams can act on
    events: dict = field(default_factory=dict)  # absence/count/tailgate/partner


class STGN(nn.Module):
    def __init__(self, cfg: STGNConfig | None = None,
                 embedder: Callable | None = None):
        super().__init__()
        self.cfg = cfg or STGNConfig()
        c = self.cfg
        # Seed BEFORE any submodule is constructed. Without this every run
        # draws different weights, and an ablation row differs from the full
        # model on frames the ablated component cannot even touch: the six
        # temporal scenarios contain no multi-entity frame, so the synchrony
        # code never executes there, yet the no-sync run moved 278-1147 frames
        # per scenario and the temporal column by +0.012 -- entirely noise.
        torch.manual_seed(c.seed)
        self.encoder = PopulationEncoder(c)
        self.gallery = IdentityGallery(c.gallery_match_thresh,
                                       c.gallery_momentum,
                                       c.gallery_probe_frames)
        self.tracker = IoUTracker()
        self.embedder = embedder or RandomProjectionEmbedder(c.reid_dim, c.seed)
        self.lif = LIFMemoryCell(c.d_total, c, stateful=True)
        self.gat = SpikingGAT(c)
        self.pred = PredictiveReadout(c)
        self.phase_hour = PhaseMemory(c.k_hour, c)
        self.phase_loc = PhaseMemory(c.k_loc, c) if c.place_phase else None
        self.cooc = CooccurrenceLog()
        self.scene = SceneContext(c) if c.scene_enabled else None
        self.sync = SynchronyMemory(c) if (c.use_sync and c.sync_stream) else None
        # persistent per-identity SNN state (detached across frames)
        self._v: dict[int, torch.Tensor] = {}
        self._s: dict[int, torch.Tensor] = {}
        self._layers = c.layers

    # -- helpers -------------------------------------------------------------
    def _slice_rate(self, x: torch.Tensor, name: str) -> torch.Tensor:
        a, b = self._layers[name]
        return x[a:b].mean(dim=-1)

    def end_clip(self, clip_id: str) -> None:
        self.tracker.reset()
        self.gallery.end_clip(clip_id)
        # Fold identity fragments back together at the clip boundary and
        # carry the merged identity's persistent state with it, so a split
        # that happened while the gallery was cold does not permanently
        # halve an identity's timing history (§3).
        merged = self.gallery.consolidate()
        for old, keep in merged.items():
            for store in (self._v, self._s):
                if old in store:
                    store.setdefault(keep, store[old])
                    del store[old]
            self.phase_hour.merge(old, keep)
            if self.phase_loc is not None:
                self.phase_loc.merge(old, keep)
            self.pred.forget(old)
            if self.scene is not None:
                self.scene.merge(old, keep)
            self.cooc.merge(old, keep)

    # -- one frame -----------------------------------------------------------
    def step(self, frame: Frame, image=None) -> FrameResult:
        c = self.cfg
        W, H = frame.frame_size
        diag = (W ** 2 + H ** 2) ** 0.5

        # Stage 0: track + resolve global identity
        dets = [d for d in frame.detections if d.score >= c.det_min_score]
        nodes = []
        for track_id, det, track in self.tracker.update(dets):
            emb = self.embedder(image, det.bbox)
            gid = self.gallery.resolve(track_id, emb, frame.clip_id,
                                       frame.timestamp,
                                       thresh=c.gallery_match_thresh_cls.get(
                                           det.cls, c.gallery_match_thresh))
            if gid is None:          # probe window not yet closed (§3)
                continue
            vx, vy = track.velocity_px(c.vel_smooth_window)
            bc = det.bottom_center
            nodes.append({
                "gid": gid, "track_id": track_id, "det": det, "emb": emb,
                "center_px": det.center,
                "xy_norm": (bc[0] / W, bc[1] / H),
                "vel_norm": (vx / diag, vy / diag),
            })

        # Scene priors run every frame — including empty ones, since absence
        # (T4) and missing-partner (ST1) checks are about who is NOT there.
        # Must run before cooc.record so pair novelty (ST6/17) sees the
        # pre-frame co-occurrence counts.
        scene_scores, events = [0.0] * len(nodes), {}
        if self.scene is not None:
            obs = []
            for nd in nodes:
                vx, vy = nd["vel_norm"]
                speed = math.hypot(vx, vy)
                heading = None if speed < c.speed_eps \
                    else math.atan2(vy, vx) % (2 * math.pi)
                obs.append(NodeObs(
                    gid=nd["gid"], cls=nd["det"].cls, bbox=nd["det"].bbox,
                    center_px=nd["center_px"], xy=nd["xy_norm"],
                    cell=cell_of(nd["xy_norm"], c.loc_grid), speed=speed,
                    heading=heading, stationary=speed < c.speed_eps))
            scene_scores, events = self.scene.observe_frame(
                obs, frame.clip_id, frame.timestamp, self.cooc)

        if not nodes:
            ev = max(events.values()) if events else 0.0
            return FrameResult(frame.frame_id, ev, [], [], n_nodes=0,
                               n_edges=0, events=events)

        # Stage 2: population encoding (time computed ONCE, broadcast)
        t_rates, t_spikes = self.encoder.encode_time(frame.timestamp)
        for nd in nodes:
            nd["x"], nd["rates"] = self.encoder.encode_node(
                nd["emb"], nd["xy_norm"], nd["vel_norm"], t_rates, t_spikes)

        # Stage 4: edges, decayed messages, aggregation
        edges = build_edges(nodes, frame.timestamp, self.cooc, c.proximity_px)
        prev_s = {i: self._s.get(nd["gid"],
                                 torch.zeros(c.d_total, c.t_steps))
                  for i, nd in enumerate(nodes)}
        msgs = aggregate_messages(edges, prev_s, c.d_total, c.t_steps,
                                  c.lambda_decay)
        for e in edges:
            self.cooc.record(e.gid_i, e.gid_j, frame.timestamp)

        # single LIF update per node per frame (state keyed by global_id)
        cur_spikes: list[torch.Tensor] = []
        for i, nd in enumerate(nodes):
            inp = nd["x"] + msgs.get(i, 0.0)
            s, v = self.lif(inp, self._v.get(nd["gid"]))
            cur_spikes.append(s)
            self._v[nd["gid"]] = v.detach()          # TBPTT window = 1 frame
            self._s[nd["gid"]] = s.detach()

        # Stage 5: spiking graph attention
        h = self.gat(cur_spikes, edges)

        # Stage 5.1: pairwise synchrony novelty. Runs on the same spike trains
        # the attention reads, but scores them against a learned prior instead
        # of biasing a softmax, so it reaches the frame score directly.
        sync_scores = [0.0] * len(nodes)
        if self.sync is not None:
            sync_scores = self.sync.observe_frame(
                edges, cur_spikes, [nd["det"].cls for nd in nodes])

        # Stage 6: dual-stream readout
        results, pred_losses, scores = [], [], []
        for i, nd in enumerate(nodes):
            gid = nd["gid"]
            r_hour = nd["rates"]["hour"]
            z, warming = self.phase_hour.observe(gid, r_hour)
            z_loc = 0.0
            if self.phase_loc is not None:
                z_loc, warm_loc = self.phase_loc.observe(gid, nd["rates"]["loc"])
                if not warm_loc:
                    z = max(z, z_loc)      # unusual-time OR unusual-place
            l_pred = self.pred.step(gid, h[i], r_hour, nd["xy_norm"])
            if l_pred is not None:
                pred_losses.append(l_pred)
            a_i = joint_score(z, None if l_pred is None else float(l_pred.detach()),
                              c, warming)
            # noisy-or: a confident rule still lifts the score, but cannot
            # erase the joint score the way max() did (§8.3, scene_weight)
            a_i = 1.0 - (1.0 - a_i) * (1.0 - c.scene_weight * scene_scores[i])
            a_i = 1.0 - (1.0 - a_i) * (1.0 - c.sync_weight * sync_scores[i])
            scores.append(a_i)
            results.append(NodeResult(gid=gid, track_id=nd["track_id"],
                                      cls=nd["det"].cls, bbox=nd["det"].bbox,
                                      z=z, warming_up=warming, l_pred=l_pred,
                                      score=a_i, z_loc=z_loc,
                                      scene=scene_scores[i],
                                      sync=sync_scores[i]))

        f_score = frame_score(scores)
        if events:
            ev = max(events.values())
            f_score = 1.0 - (1.0 - f_score) * (1.0 - c.scene_weight * ev)
        return FrameResult(frame.frame_id, f_score, results, pred_losses,
                           n_nodes=len(nodes), n_edges=len(edges), events=events)
