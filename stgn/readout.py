"""Stage 6 — dual-stream readout (spec §8).

Temporal stream: phase z-score against the per-identity EMA (unsupervised);
z = 0 and warming_up = True while n_obs < WARMUP_N — never flag on an
unconverged prior.

Graph stream: a two-layer MLP forecasts the NEXT frame's hour-population
rate from the current GAT embedding. Scoring the current rate against the
current embedding would be trivially learnable, so h_i(t) is buffered per
global_id and scored against r_now(t+1) when that identity is next
observed. The one-frame-old graph is kept alive so
gradients reach the GAT/LIF/encoder path (TBPTT window is still one frame:
the retained graph spans only the frame that produced h).

Joint score (§8.3): A_i = beta * z_hat + (1-beta) * sigmoid(L_pred), with
z_hat = min(z / (2 * z_thresh), 1). Frame score = max_i A_i (documented
choice; mean is the ablation alternative).
"""

from __future__ import annotations

import torch
from torch import nn

from .config import STGNConfig


class PredictiveReadout(nn.Module):
    """f_theta: GAT embedding -> next-frame hour-population rate."""

    def __init__(self, cfg: STGNConfig):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(cfg.gat_heads * cfg.gat_dim, cfg.mlp_hidden),
            nn.ReLU(),
        )
        self.head_hour = nn.Sequential(
            nn.Linear(cfg.mlp_hidden, cfg.k_hour), nn.Sigmoid())
        self.head_pos = nn.Sequential(          # normalised (x, y) in [0, 1]
            nn.Linear(cfg.mlp_hidden, 2), nn.Sigmoid())
        self.pos_w = cfg.pred_pos_weight
        # buffer: gid -> live (non-detached) embedding from its last frame
        self._h_prev: dict[int, torch.Tensor] = {}

    def step(self, gid: int, h_now: torch.Tensor, r_now: torch.Tensor,
             xy_now: tuple[float, float] | None = None) -> torch.Tensor | None:
        """Consume the buffered h(t-1) for this identity, score it against
        what was actually observed, then buffer h(t). Returns the LIVE loss
        tensor (or None on the identity's first observation).

        Two targets: the next hour-population code and the entity's next
        normalised position. The hour code alone is close to deterministic
        here and left the graph stream with no usable gradient; position
        carries genuine uncertainty for a moving entity and none for a
        stationary one, so together they supply a signal across both.
        """
        loss = None
        h_prev = self._h_prev.get(gid)
        if h_prev is not None:
            z = self.trunk(h_prev)
            loss = torch.mean((self.head_hour(z) - r_now.detach()) ** 2)
            if xy_now is not None and self.pos_w:
                tgt = torch.tensor(xy_now, dtype=z.dtype, device=z.device)
                loss = loss + self.pos_w * torch.mean((self.head_pos(z) - tgt) ** 2)
        self._h_prev[gid] = h_now      # keep graph alive until next frame
        return loss

    def forget(self, gid: int) -> None:
        """Drop a merged-away identity's buffered embedding. It belongs to a
        stale graph, so it must not be scored against the surviving gid's
        next observation.
        """
        self._h_prev.pop(gid, None)

    def reset(self):
        self._h_prev.clear()


def joint_score(z: float, l_pred: float | None, cfg: STGNConfig,
                warming_up: bool) -> float:
    """A_i (§8.3). During warmup only the predictive term contributes;
    an identity with neither converged prior nor predictive loss scores 0.
    """
    z_hat = 0.0 if warming_up else min(z / (2.0 * cfg.z_thresh), 1.0)
    if l_pred is None:
        return cfg.beta * z_hat
    p = float(torch.sigmoid(torch.tensor(l_pred)))
    return cfg.beta * z_hat + (1.0 - cfg.beta) * p


def frame_score(node_scores: list[float]) -> float:
    """max over nodes (§8.3, documented; ablate against mean)."""
    return max(node_scores) if node_scores else 0.0
