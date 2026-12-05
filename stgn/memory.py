"""Stage 3 — persistent node memory (spec §5).

Fixes vs the prototype:
  * input is fed PER TIMESTEP (x_i[:, t] at step t) — a constant injected
    current destroys rank-order timing, which is the point of §4.1;
  * recurrent input uses the PREVIOUS timestep's spike, updated inside the
    T loop;
  * hard reset v <- v*(1-s) after each spike, then a single 0.97 decay per
    frame after the T loop;
  * v and s are detached across frames (TBPTT window = 1 frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import nn

from .config import STGNConfig


# ---------------------------------------------------------------------------
# ATan surrogate spike function (spec §5.1)
# ---------------------------------------------------------------------------

class _ATanSpike(torch.autograd.Function):
    ALPHA = 2.0

    @staticmethod
    def forward(ctx, v_minus_th):
        ctx.save_for_backward(v_minus_th)
        return (v_minus_th >= 0).float()

    @staticmethod
    def backward(ctx, grad_out):
        (v,) = ctx.saved_tensors
        a = _ATanSpike.ALPHA
        surrogate = a / (2.0 * (1.0 + (math.pi / 2.0 * a * v) ** 2))
        return grad_out * surrogate


def spike_fn(v_minus_th: torch.Tensor) -> torch.Tensor:
    return _ATanSpike.apply(v_minus_th)


# ---------------------------------------------------------------------------
# §5.1 LIF memory cell
# ---------------------------------------------------------------------------

class LIFMemoryCell(nn.Module):
    """One shared cell; per-identity state (v, s) lives outside the module,
    keyed by global_id, and is passed in each frame.
    """

    def __init__(self, dim: int, cfg: STGNConfig, stateful: bool = True):
        super().__init__()
        self.dim = dim
        self.v_th = cfg.lif_thresh
        self.leak = math.exp(-1.0 / cfg.lif_tau)      # tau_leak
        self.frame_decay = cfg.frame_decay
        self.stateful = stateful
        self.w_in = nn.Linear(dim, dim, bias=False)
        self.w_rec = nn.Linear(dim, dim, bias=False)
        # scale init so binary inputs actually cross threshold and spike
        with torch.no_grad():
            self.w_in.weight.mul_(3.0)
            self.w_in.weight.add_(torch.eye(dim) * 0.6)
            self.w_rec.weight.mul_(0.3)

    def forward(self, x: torch.Tensor, v: torch.Tensor | None = None):
        """x: [D, T] input spikes/currents. v: [D] membrane state (or None).

        Returns (s [D, T], v [D]) — caller must detach before storing across
        frames (TBPTT window = 1).
        """
        T = x.shape[-1]
        if v is None:
            v = torch.zeros(self.dim)
        s_prev = torch.zeros(self.dim)
        spikes = []
        for t in range(T):
            v = self.leak * v + self.w_in(x[:, t]) + self.w_rec(s_prev)
            s = spike_fn(v - self.v_th)
            v = v * (1.0 - s)                    # hard reset
            spikes.append(s)
            s_prev = s
        if self.stateful:
            v = self.frame_decay * v             # once per frame, after loop
        return torch.stack(spikes, dim=-1), v


# ---------------------------------------------------------------------------
# §5.2 Phase memory — the unsupervised core
# ---------------------------------------------------------------------------

@dataclass
class _PhaseEntry:
    mu: torch.Tensor
    sigma: torch.Tensor
    n_obs: int = 0


class PhaseMemory:
    """Per-global_id EMA (mu, sigma) over a population RATE vector.

    Instantiate once for the hour population and (optionally) once for the
    place population. Pure statistics: never receives gradients (§9), so it
    stores plain tensors and does .detach() defensively on input.

    Gating (§5.2): update only when z < z_thresh — EXCEPT during warmup
    (n_obs < warmup_n), when z is meaningless and updates are unconditional.
    """

    def __init__(self, dim: int, cfg: STGNConfig):
        self.dim = dim
        self.alpha = cfg.ema_alpha
        self.sigma_init = cfg.sigma_init
        self.sigma_floor = cfg.sigma_floor
        self.warmup_n = cfg.warmup_n
        self.z_thresh = cfg.z_thresh
        self._mem: dict[int, _PhaseEntry] = {}

    def merge(self, old_gid: int, keep_gid: int) -> None:
        """Fold `old_gid`'s statistics into `keep_gid` after the gallery
        decides the two were the same identity all along. Observation-count
        weighted, so the longer history dominates; the surviving entry keeps
        the combined n_obs and therefore does not restart its warm-up.
        """
        a = self._mem.pop(old_gid, None)
        if a is None:
            return
        b = self._mem.get(keep_gid)
        if b is None:
            self._mem[keep_gid] = a
            return
        tot = a.n_obs + b.n_obs
        if tot == 0:
            return
        wa, wb = a.n_obs / tot, b.n_obs / tot
        b.mu = wa * a.mu + wb * b.mu
        b.sigma = (wa * a.sigma ** 2 + wb * b.sigma ** 2).sqrt()
        b.n_obs = tot

    def z_score(self, gid: int, r_now: torch.Tensor) -> tuple[float, bool]:
        """Return (z, warming_up). z = 0 while warming up (§8.1) or unseen.

        z is the RMS of PER-NEURON standardised deviations (diagonal
        Mahalanobis) with a sigma floor. The global ratio ||r-mu||/||sigma||
        fails on realistic routines: a 90-minute arrival window inflates
        sigma on the routine-hour neurons and compresses every z toward 1,
        while the neurons that actually discriminate (near-zero sigma,
        active only at the anomalous hour) get drowned out. Per-neuron
        normalisation keeps exactly those neurons loud.
        """
        r_now = r_now.detach()
        e = self._mem.get(gid)
        if e is None or e.n_obs < self.warmup_n:
            return 0.0, True
        z_vec = (r_now - e.mu) / (e.sigma + self.sigma_floor)
        z = float(z_vec.norm() / math.sqrt(self.dim))
        return z, False

    def observe(self, gid: int, r_now: torch.Tensor) -> tuple[float, bool]:
        """Score, then apply the gated EMA update. Returns (z, warming_up)."""
        r_now = r_now.detach()
        e = self._mem.get(gid)
        if e is None:
            # init: mu = r_now, sigma = small non-zero (§5.2)
            self._mem[gid] = _PhaseEntry(
                mu=r_now.clone(),
                sigma=torch.full_like(r_now, self.sigma_init),
                n_obs=1,
            )
            return 0.0, True

        z, warming = self.z_score(gid, r_now)
        if warming or z < self.z_thresh:
            e.mu = e.mu + self.alpha * (r_now - e.mu)
            e.sigma = e.sigma + self.alpha * ((r_now - e.mu).abs() - e.sigma)
            e.n_obs += 1
        # anomalous observation while converged: statistics untouched (gated)
        return z, warming

    def n_obs(self, gid: int) -> int:
        e = self._mem.get(gid)
        return 0 if e is None else e.n_obs

    def mu(self, gid: int) -> torch.Tensor | None:
        e = self._mem.get(gid)
        return None if e is None else e.mu.clone()
