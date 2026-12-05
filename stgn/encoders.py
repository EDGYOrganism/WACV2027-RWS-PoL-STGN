"""Stage 2 — population encoding (spec §4).

Every encoder returns BOTH:
  rates  : analog firing rates in [0,1]           -> used by the phase memory
  spikes : {0,1} Bernoulli samples, shape [K, T]  -> fed to the SNN

Rates are what the EMA phase memory (§5.2) tracks; spikes are what the LIF /
GAT consume. Sampling is done with a torch.Generator so runs are repeatable.
"""

from __future__ import annotations

import math
from datetime import datetime

import torch

from .config import STGNConfig


def _bernoulli(rates: torch.Tensor, t_steps: int, gen: torch.Generator) -> torch.Tensor:
    """Independent Bernoulli(rate) per timestep -> [K, T] float {0,1}."""
    p = rates.clamp(0.0, 1.0).unsqueeze(-1).expand(-1, t_steps)
    return torch.bernoulli(p, generator=gen)


# ---------------------------------------------------------------------------
# §4.1 Identity — rank-order coding
# ---------------------------------------------------------------------------

class RankOrderEncoder:
    """Project ReID embedding -> N scalars; neuron with rank r fires once at
    t = floor(r * T / N). Deterministic, each neuron fires exactly once.

    The projection is a FIXED random matrix (a buffer, not a parameter):
    spike-time sorting is non-differentiable, so making it trainable would
    only produce dead parameters and fail acceptance test 1.
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        g = torch.Generator().manual_seed(cfg.seed)
        self.proj = torch.randn(cfg.n_reid, cfg.reid_dim, generator=g) / math.sqrt(cfg.reid_dim)

    def __call__(self, embedding: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        e = embedding / (embedding.norm() + 1e-8)
        scal = self.proj @ e                                   # [N]
        order = torch.argsort(scal, descending=True)           # rank 0 = largest
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(cfg.n_reid)
        t_fire = torch.div(ranks * cfg.t_steps, cfg.n_reid, rounding_mode="floor")
        t_fire = t_fire.clamp(0, cfg.t_steps - 1)
        spikes = torch.zeros(cfg.n_reid, cfg.t_steps)
        spikes[torch.arange(cfg.n_reid), t_fire] = 1.0
        return spikes


# ---------------------------------------------------------------------------
# §4.2 Location — place cells
# ---------------------------------------------------------------------------

class PlaceCellEncoder:
    """K_loc Gaussian receptive fields on a grid tiling the normalised frame.

    Input point is the bbox BOTTOM-CENTRE in [0,1]^2 (ground-contact proxy).
    sigma_loc = sigma_loc_mult * grid spacing so adjacent fields overlap.
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        n = cfg.loc_grid
        assert n * n == cfg.k_loc, "k_loc must be a square grid"
        centers = (torch.arange(n).float() + 0.5) / n
        gy, gx = torch.meshgrid(centers, centers, indexing="ij")
        self.mu = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # [K,2]
        spacing = 1.0 / n
        self.sigma = cfg.sigma_loc_mult * spacing

    def rates(self, xy_norm: tuple[float, float]) -> torch.Tensor:
        p = torch.tensor(xy_norm, dtype=torch.float32)
        d2 = ((self.mu - p) ** 2).sum(dim=1)
        return torch.exp(-d2 / (2 * self.sigma ** 2))

    def __call__(self, xy_norm, gen: torch.Generator):
        r = self.rates(xy_norm)
        return r, _bernoulli(r, self.cfg.t_steps, gen)


# ---------------------------------------------------------------------------
# §4.3 Time — von Mises populations over circular scales
# ---------------------------------------------------------------------------

def _von_mises_rates(theta: float, k: int, kappa: float) -> torch.Tensor:
    phi = 2 * math.pi * torch.arange(k).float() / k
    return torch.exp(kappa * (torch.cos(theta - phi) - 1.0))


class TimeEncoder:
    """hour-of-day (period 86400 s), day-of-week (7), day-of-month (31).

    Computed once per frame from the REAL timestamp and broadcast to every
    node (spec §4.3). Never derive the timestamp from frame_idx/fps.
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg

    def rates(self, ts: datetime) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        sec = ts.hour * 3600 + ts.minute * 60 + ts.second + ts.microsecond / 1e6
        return {
            "hour": _von_mises_rates(2 * math.pi * sec / 86400.0, cfg.k_hour, cfg.kappa_hour),
            "dow": _von_mises_rates(2 * math.pi * ts.weekday() / 7.0, cfg.k_dow, cfg.kappa),
            "dom": _von_mises_rates(2 * math.pi * (ts.day - 1) / 31.0, cfg.k_dom, cfg.kappa),
        }

    def __call__(self, ts: datetime, gen: torch.Generator):
        r = self.rates(ts)
        s = {k: _bernoulli(v, self.cfg.t_steps, gen) for k, v in r.items()}
        return r, s


# ---------------------------------------------------------------------------
# §4.4 Motion — speed (Gaussian tuning) + heading (von Mises), NEW
# ---------------------------------------------------------------------------

class MotionEncoder:
    """Speed over [0, v_max] (frame-diagonal-normalised px/frame) with
    Gaussian-tuned neurons; heading over [0, 2pi) with von Mises neurons.

    Velocity must be pre-smoothed by the tracker (~5 frames). Heading rates
    are gated to ~0 when speed < speed_eps (heading undefined at rest).
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        self.speed_mu = torch.linspace(0.0, cfg.v_max, cfg.k_speed)
        self.speed_sigma = 1.5 * (cfg.v_max / max(cfg.k_speed - 1, 1))

    def rates(self, velocity_norm: tuple[float, float]) -> torch.Tensor:
        cfg = self.cfg
        vx, vy = velocity_norm
        speed = min(math.hypot(vx, vy), cfg.v_max)
        r_speed = torch.exp(-((self.speed_mu - speed) ** 2) / (2 * self.speed_sigma ** 2))
        if speed < cfg.speed_eps:
            r_head = torch.zeros(cfg.k_head)
        else:
            theta = math.atan2(vy, vx) % (2 * math.pi)
            r_head = _von_mises_rates(theta, cfg.k_head, cfg.kappa_head)
        return torch.cat([r_speed, r_head])

    def __call__(self, velocity_norm, gen: torch.Generator):
        r = self.rates(velocity_norm)
        return r, _bernoulli(r, self.cfg.t_steps, gen)


# ---------------------------------------------------------------------------
# §4.5 Composite encoder
# ---------------------------------------------------------------------------

class PopulationEncoder:
    """Stacks all populations along the neuron axis in the fixed LAYERS order
    and returns the composite spike tensor x_i in {0,1}^(D x T) plus the
    analog rate vectors needed by the phase memories.
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        self.rank = RankOrderEncoder(cfg)
        self.place = PlaceCellEncoder(cfg)
        self.time = TimeEncoder(cfg)
        self.motion = MotionEncoder(cfg)
        self.gen = torch.Generator().manual_seed(cfg.seed + 1)

    def encode_time(self, ts: datetime):
        """Once per frame; broadcast to all nodes (spec §4.3)."""
        return self.time(ts, self.gen)

    def encode_node(self, embedding, xy_norm, velocity_norm, time_rates, time_spikes):
        loc_r, loc_s = self.place(xy_norm, self.gen)
        mot_r, mot_s = self.motion(velocity_norm, self.gen)
        x = torch.cat([
            self.rank(embedding),
            loc_s,
            time_spikes["hour"], time_spikes["dow"], time_spikes["dom"],
            mot_s,
        ], dim=0)
        assert x.shape == (self.cfg.d_total, self.cfg.t_steps)
        rates = {
            "loc": loc_r,
            "hour": time_rates["hour"],
            "dow": time_rates["dow"],
            "dom": time_rates["dom"],
            "motion": mot_r,
        }
        return x, rates
