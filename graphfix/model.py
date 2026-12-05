"""GraphSTGN — STGN with the three graph repairs, each independently gated.

With `GraphFixConfig()` at its defaults every flag is off and this class is
numerically identical to `stgn.model.STGN` (verified by
`graphfix.eval --check-baseline`), so any movement in the ablation grid is
attributable to the named flag and nothing else.

`step()` is overridden rather than hooked because the fixes change what is
fused into the node score, which is the part of the frame loop that has no
seam in the baseline.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.graph import aggregate_messages as baseline_aggregate, build_edges
from stgn.model import STGN, FrameResult, NodeResult
from stgn.readout import frame_score, joint_score
from stgn.scene import NodeObs, cell_of

from .config import GraphFixConfig
from .attention import SplitSpikingGAT
from .context import (EmbeddingNoveltyMemory, GraphContextMemory,
                      ScalarErrorMemory, context_vector)
from . import messages as msg_mod
from .dwell import DwellMemory
from .gallery import RobustGallery, TimeAwareIoUTracker


class GraphSTGN(STGN):
    def __init__(self, cfg: GraphFixConfig | None = None, embedder=None):
        cfg = cfg or GraphFixConfig()
        super().__init__(cfg, embedder=embedder)
        self.gcfg = cfg
        self.ctx = GraphContextMemory(cfg) if cfg.ctx_stream else None
        self.perr = ScalarErrorMemory(cfg) if cfg.pred_z_stream else None
        self._oracle_map: dict[str, int] = {}
        self.dwell = DwellMemory(cfg) if cfg.dwell_stream else None
        if cfg.robust_gallery:
            self.gallery = RobustGallery(
                cfg.gallery_match_thresh, cfg.gallery_momentum,
                cfg.gallery_probe_frames,
                exclusion=cfg.gal_exclusion, ratio=cfg.gal_ratio,
                reverify_every=cfg.gal_reverify_every,
                reverify_margin=cfg.gal_reverify_margin)
        if cfg.time_aware_tracker:
            self.tracker = TimeAwareIoUTracker(
                max_gap_secs=cfg.track_max_gap_secs)
        self.hmem = None
        if cfg.h_stream:
            # Swap in the GAT variant that exposes concat(heads) separately.
            # Same weights and same computation -- it only records more.
            self.gat = SplitSpikingGAT(cfg)
            self.hmem = EmbeddingNoveltyMemory(cfg, self.gat.out_dim)

    def _oracle_gid(self, key: str) -> int:
        """Stable small integer per ground-truth identity string."""
        if key not in self._oracle_map:
            self._oracle_map[key] = len(self._oracle_map) + 1
        return self._oracle_map[key]

    def end_clip(self, clip_id: str) -> None:
        # super().end_clip consumes the gallery's merge map internally, so
        # capture it on the way past to re-key our own per-identity memories.
        captured: dict[int, int] = {}
        orig = self.gallery.consolidate

        def spy():
            m = orig()
            captured.update(m)
            return m

        self.gallery.consolidate = spy
        try:
            super().end_clip(clip_id)
        finally:
            self.gallery.consolidate = orig
        for old, keep in captured.items():
            if self.ctx is not None and self.ctx.key_mode == "gid":
                self.ctx.merge(old, keep)
            if self.perr is not None and self.gcfg.pred_z_key == "gid":
                self.perr.merge(old, keep)
            if self.hmem is not None and self.hmem.key_mode == "gid":
                self.hmem.merge(old, keep)
            if self.dwell is not None:
                self.dwell.merge(old, keep)
        if self.dwell is not None:
            self.dwell.end_clip()

    # -- one frame -----------------------------------------------------------
    def step(self, frame, image=None) -> FrameResult:
        self.trace = None
        c = self.gcfg
        W, H = frame.frame_size
        diag = (W ** 2 + H ** 2) ** 0.5

        # Stage 0: track + resolve global identity
        dets = [d for d in frame.detections if d.score >= c.det_min_score]
        nodes = []
        updates = (self.tracker.update(dets, frame.timestamp)
                   if c.time_aware_tracker else self.tracker.update(dets))
        claimed: set[int] = set()      # gids already assigned in THIS frame
        for track_id, det, track in updates:
            emb = self.embedder(image, det.bbox)
            if c.oracle_identity:
                # Diagnostic arm: skip the gallery entirely. An unlabelled
                # detection gets a per-track id so it still forms a node
                # rather than silently vanishing from the frame.
                gid = self._oracle_gid(det.gt_id or f"__track{track_id}")
            elif c.robust_gallery:
                gid = self.gallery.resolve(
                    track_id, emb, frame.clip_id, frame.timestamp,
                    thresh=c.gallery_match_thresh_cls.get(
                        det.cls, c.gallery_match_thresh),
                    exclude=claimed)
            else:
                gid = self.gallery.resolve(
                    track_id, emb, frame.clip_id, frame.timestamp,
                    thresh=c.gallery_match_thresh_cls.get(
                        det.cls, c.gallery_match_thresh))
            if gid is None:
                continue
            claimed.add(gid)
            vx, vy = track.velocity_px(c.vel_smooth_window)
            bc = det.bottom_center
            nodes.append({
                "gid": gid, "track_id": track_id, "det": det, "emb": emb,
                "center_px": det.center,
                "xy_norm": (bc[0] / W, bc[1] / H),
                "vel_norm": (vx / diag, vy / diag),
            })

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

        # Dwell duration. Companions are the other identities present in this
        # frame, so the prior is conditioned on group composition.
        dwell_scores = [0.0] * len(nodes)
        if self.dwell is not None:
            present = {nd["gid"] for nd in nodes}
            for i, nd in enumerate(nodes):
                dwell_scores[i] = self.dwell.observe(
                    nd["gid"], frame.timestamp, present - {nd["gid"]})

        # Stage 2: population encoding
        t_rates, t_spikes = self.encoder.encode_time(frame.timestamp)
        for nd in nodes:
            nd["x"], nd["rates"] = self.encoder.encode_node(
                nd["emb"], nd["xy_norm"], nd["vel_norm"], t_rates, t_spikes)

        # Stage 4: edges and messages
        edges = build_edges(nodes, frame.timestamp, self.cooc, c.proximity_px)
        prev_s = {i: self._s.get(nd["gid"],
                                 torch.zeros(c.d_total, c.t_steps))
                  for i, nd in enumerate(nodes)}

        # Fix 2 reads the neighbourhood BEFORE cooc.record, so pair
        # familiarity is the count going into this frame, not including it.
        ctx_scores = [0.0] * len(nodes)
        if self.ctx is not None:
            for i, nd in enumerate(nodes):
                v = context_vector(i, nodes, edges, self.cooc, frame.timestamp)
                ctx_scores[i] = self.ctx.score(nd["gid"], nd["det"].cls, v)

        # Fix 3: centred kernel and/or gain control on the aggregated message
        if c.centred_messages:
            msgs = msg_mod.aggregate_messages(edges, prev_s, c.d_total,
                                              c.t_steps, c.lambda_decay,
                                              centred=True)
        else:
            msgs = baseline_aggregate(edges, prev_s, c.d_total, c.t_steps,
                                      c.lambda_decay)
        if c.msg_normalise:
            msgs = {i: msg_mod.rescale(m, nodes[i]["x"], c.msg_gain)
                    for i, m in msgs.items()}

        if getattr(self, 'disable_neural_graph', False):
            msgs = {}

        for e in edges:
            self.cooc.record(e.gid_i, e.gid_j, frame.timestamp)

        cur_spikes = []
        for i, nd in enumerate(nodes):
            inp = nd["x"] + msgs.get(i, 0.0)
            s, v = self.lif(inp, self._v.get(nd["gid"]))
            cur_spikes.append(s)
            self._v[nd["gid"]] = v.detach()
            self._s[nd["gid"]] = s.detach()

        # Stage 5: spiking graph attention
        h = self.gat(cur_spikes, [] if getattr(self, 'disable_neural_graph', False) else edges)
        self.trace = (nodes, edges, h)

        # Fix 4: score the graph's own representation. Reads concat(heads) --
        # the attention-weighted neighbour aggregation, zero for an isolated
        # node -- so this stream is silent off-graph by construction.
        h_scores = [0.0] * len(nodes)
        if self.hmem is not None:
            src = (self.gat.last_attn if c.h_stream_source == "attn" else h)
            for i, nd in enumerate(nodes):
                h_scores[i] = self.hmem.score(nd["gid"], nd["det"].cls,
                                              src[i].detach())

        sync_scores = [0.0] * len(nodes)
        if self.sync is not None:
            sync_scores = self.sync.observe_frame(
                edges, cur_spikes, [nd["det"].cls for nd in nodes])

        # Stage 6: readout
        results, pred_losses, scores = [], [], []
        for i, nd in enumerate(nodes):
            gid = nd["gid"]
            r_hour = nd["rates"]["hour"]
            z, warming = self.phase_hour.observe(gid, r_hour)
            z_loc = 0.0
            if self.phase_loc is not None:
                z_loc, warm_loc = self.phase_loc.observe(gid, nd["rates"]["loc"])
                if not warm_loc:
                    z = max(z, z_loc)
            l_pred = self.pred.step(gid, h[i], r_hour, nd["xy_norm"])
            if l_pred is not None:
                pred_losses.append(l_pred)

            if self.perr is not None:
                # Fix 1: the predictive stream keeps its (1 - beta) weight but
                # now spans [0, 1] instead of the sigmoid's [0.500, 0.555].
                z_hat = 0.0 if warming else min(z / (2.0 * c.z_thresh), 1.0)
                if l_pred is None:
                    a_i = c.beta * z_hat
                else:
                    key = (nd["det"].cls if c.pred_z_key == "cls" else gid)
                    p, _ = self.perr.score(key, float(l_pred.detach()))
                    a_i = c.beta * z_hat + (1.0 - c.beta) * p
            else:
                a_i = joint_score(
                    z, None if l_pred is None else float(l_pred.detach()),
                    c, warming)

            a_i = 1.0 - (1.0 - a_i) * (1.0 - c.scene_weight * scene_scores[i])
            a_i = 1.0 - (1.0 - a_i) * (1.0 - c.sync_weight * sync_scores[i])
            if self.ctx is not None:
                a_i = 1.0 - (1.0 - a_i) * (1.0 - c.ctx_weight * ctx_scores[i])
            if self.hmem is not None:
                a_i = 1.0 - (1.0 - a_i) * (1.0 - c.h_weight * h_scores[i])
            if self.dwell is not None:
                a_i = 1.0 - (1.0 - a_i) * (1.0 - c.dwell_weight * dwell_scores[i])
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
