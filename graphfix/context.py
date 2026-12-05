"""Fix 1 + Fix 2 — the two scored streams that let the graph reach the score.

`ScalarErrorMemory` (Fix 1) tracks the distribution of the predictive
readout's own error and reports how surprising the current error is, in place
of the baseline's saturating `sigmoid(L_pred)`.

`GraphContextMemory` (Fix 2) reads the neighbourhood directly. Both follow the
same gated-EMA / diagonal-Mahalanobis pattern as `stgn.memory.PhaseMemory`, so
they inherit its warm-up and its refusal to learn from an observation it has
just flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class _Entry:
    mu: torch.Tensor
    sigma: torch.Tensor
    n_obs: int = 0


class _GatedEMA:
    """Shared machinery: per-key EMA (mu, sigma) over a fixed-width vector,
    scored as the RMS of per-dimension standardised deviations.
    """

    def __init__(self, dim: int, alpha: float, thresh: float, warmup: int,
                 sigma_floor: float, sigma_init: float | None = None):
        self.dim = dim
        self.alpha = alpha
        self.thresh = thresh
        self.warmup = warmup
        self.sigma_floor = sigma_floor
        self.sigma_init = sigma_floor if sigma_init is None else sigma_init
        self._mem: dict = {}

    def merge(self, old, keep) -> None:
        a = self._mem.pop(old, None)
        if a is None:
            return
        b = self._mem.get(keep)
        if b is None:
            self._mem[keep] = a
            return
        tot = a.n_obs + b.n_obs
        if tot == 0:
            return
        wa, wb = a.n_obs / tot, b.n_obs / tot
        b.mu = wa * a.mu + wb * b.mu
        b.sigma = (wa * a.sigma ** 2 + wb * b.sigma ** 2).sqrt()
        b.n_obs = tot

    def observe(self, key, v: torch.Tensor) -> tuple[float, bool]:
        """Returns (z, warming_up). Update is gated on z < thresh once warm,
        so a flagged observation cannot absorb itself into the prior.
        """
        v = v.detach()
        e = self._mem.get(key)
        if e is None:
            self._mem[key] = _Entry(mu=v.clone(),
                                    sigma=torch.full_like(v, self.sigma_init),
                                    n_obs=1)
            return 0.0, True
        if e.n_obs < self.warmup:
            z, warming = 0.0, True
        else:
            zv = (v - e.mu) / (e.sigma + self.sigma_floor)
            z, warming = float(zv.norm() / math.sqrt(self.dim)), False
        if warming or z < self.thresh:
            e.mu = e.mu + self.alpha * (v - e.mu)
            e.sigma = e.sigma + self.alpha * ((v - e.mu).abs() - e.sigma)
            e.n_obs += 1
        return z, warming


class ScalarErrorMemory(_GatedEMA):
    """Fix 1. Distribution of the predictive readout's error, per key.

    The baseline squashes L_pred through sigmoid() and weights it 1 - beta.
    Because L_pred is a small MSE the sigmoid never leaves [0.500, 0.555], so
    however well or badly the graph predicts, the score barely moves. Scoring
    the error against its own history makes "the graph could not predict this
    node from its neighbourhood" a signal with the full [0, 1] range.

    A one-sided z: only an error LARGER than usual is anomalous. An unusually
    easy-to-predict node is not evidence of anything.
    """

    def __init__(self, cfg):
        super().__init__(dim=1, alpha=cfg.pred_z_alpha, thresh=cfg.pred_z_thresh,
                         warmup=cfg.pred_z_warmup,
                         sigma_floor=cfg.pred_z_sigma_floor)

    def score(self, key, l_pred: float) -> tuple[float, bool]:
        e = self._mem.get(key)
        signed = 0.0
        if e is not None and e.n_obs >= self.warmup:
            signed = float((l_pred - e.mu[0])
                           / (e.sigma[0] + self.sigma_floor))
        z, warming = self.observe(key, torch.tensor([float(l_pred)]))
        if warming:
            return 0.0, True
        return min(max(signed, 0.0) / (2.0 * self.thresh), 1.0), False


CTX_DIM = 8


def context_vector(i: int, nodes: list[dict], edges, cooc, now) -> torch.Tensor:
    """Fix 2. An 8-d description of node i's graph neighbourhood.

    Dimensions are chosen so that each is something the graph knows and the
    per-node streams do not:

      0  degree                     how many entities are near this one
      1  min box gap                how close the nearest one is
      2  mean box gap               how tight the group is
      3  mean relative speed        the discriminator for a fast entity
                                    moving through slow ones
      4  max relative speed
      5  mean pair familiarity      how often these identities co-occur
      6  same-class fraction        an entity among unlike neighbours
      7  mean heading agreement     moving with the group, or against it

    Scales are chosen to put every dimension in roughly [0, 1]; the gated EMA
    standardises them anyway, but comparable raw scales keep the sigma floor
    meaningful across dimensions.
    """
    inc = [e for e in edges if e.i == i or e.j == i]
    if not inc:
        return torch.zeros(CTX_DIM)

    me = nodes[i]
    mvx, mvy = me["vel_norm"]
    my_speed = math.hypot(mvx, mvy)

    gaps, rel_speeds, familiar, same_cls, head_agree = [], [], [], [], []
    for e in inc:
        j = e.j if e.i == i else e.i
        nb = nodes[j]
        ax1, ay1, ax2, ay2 = me["det"].bbox
        bx1, by1, bx2, by2 = nb["det"].bbox
        gaps.append(math.hypot(max(0.0, bx1 - ax2, ax1 - bx2),
                               max(0.0, by1 - ay2, ay1 - by2)))
        nvx, nvy = nb["vel_norm"]
        rel_speeds.append(math.hypot(mvx - nvx, mvy - nvy))
        familiar.append(math.log1p(cooc.count(me["gid"], nb["gid"])))
        same_cls.append(1.0 if nb["det"].cls == me["det"].cls else 0.0)
        nb_speed = math.hypot(nvx, nvy)
        if my_speed > 1e-6 and nb_speed > 1e-6:
            head_agree.append((mvx * nvx + mvy * nvy) / (my_speed * nb_speed))
        else:
            head_agree.append(0.0)

    n = len(inc)
    return torch.tensor([
        min(n / 8.0, 2.0),
        min(min(gaps) / 200.0, 1.0),
        min((sum(gaps) / n) / 200.0, 1.0),
        min((sum(rel_speeds) / n) / 0.05, 2.0),
        min(max(rel_speeds) / 0.05, 2.0),
        min((sum(familiar) / n) / 5.0, 1.0),
        sum(same_cls) / n,
        sum(head_agree) / n,
    ], dtype=torch.float32)


class GraphContextMemory(_GatedEMA):
    """Fix 2. Prior over `context_vector`, keyed by class or by identity.

    Keyed on class by default. On Ped2 an identity is visible for a few
    seconds, so a per-gid prior never reaches warm-up and the stream scores
    nothing; the class-level prior converges within one clip and asks the
    question the dataset is actually about -- is this pedestrian's
    neighbourhood like a pedestrian's neighbourhood.
    """

    def __init__(self, cfg):
        super().__init__(dim=CTX_DIM, alpha=cfg.ctx_alpha, thresh=cfg.ctx_thresh,
                         warmup=cfg.ctx_warmup, sigma_floor=cfg.ctx_sigma_floor,
                         sigma_init=cfg.ctx_sigma_floor)
        self.key_mode = cfg.ctx_key

    def key(self, gid: int, cls: str):
        return cls if self.key_mode == "cls" else gid

    def score(self, gid: int, cls: str, v: torch.Tensor) -> float:
        z, warming = self.observe(self.key(gid, cls), v)
        if warming:
            return 0.0
        return min(z / (2.0 * self.thresh), 1.0)


class EmbeddingNoveltyMemory(_GatedEMA):
    """Fix 4. Prior over the graph's own output representation.

    Scores the GAT's attention aggregation (or full embedding) against a
    running per-key prior, giving message passing and attention a route to
    the anomaly score that does not pass through the saturating predictive
    loss. With `h_stream_source="attn"` the scored vector is exactly zero
    whenever a node has no neighbours, so the stream is silent off-graph and
    its ablation delta is graph-attributable by construction.
    """

    def __init__(self, cfg, dim: int):
        super().__init__(dim=dim, alpha=cfg.h_alpha, thresh=cfg.h_thresh,
                         warmup=cfg.h_warmup, sigma_floor=cfg.h_sigma_floor,
                         sigma_init=cfg.h_sigma_floor)
        self.key_mode = cfg.h_key
        self.z0 = cfg.h_z0

    def key(self, gid: int, cls: str):
        return cls if self.key_mode == "cls" else gid

    def score(self, gid: int, cls: str, v) -> float:
        # An all-zero vector means "this node had no neighbours". Feeding it
        # to the prior would teach the prior that off-graph is normal and
        # then flag every node that HAS a neighbourhood, which measures
        # presence, not novelty. Skip it entirely.
        if float(v.abs().max()) == 0.0:
            return 0.0
        z, warming = self.observe(self.key(gid, cls), v)
        if warming:
            return 0.0
        # Deadband: silent below z0, ramping to 1 at 2*thresh. See h_z0.
        span = max(2.0 * self.thresh - self.z0, 1e-6)
        return min(max(z - self.z0, 0.0) / span, 1.0)
