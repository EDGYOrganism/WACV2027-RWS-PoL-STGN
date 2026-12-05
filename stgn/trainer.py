"""Stage 7 — training (spec §9). Fixes the prototype's severed graph.

The prototype did:

    score_tensor = torch.tensor(frame_score, requires_grad=True)  # fresh leaf
    loss.backward(); optimizer.step()                             # no-op

Here the loss is computed on the LIVE tensors returned by the readout
(FrameResult.pred_losses). L_pred is the primary, SELF-SUPERVISED objective;
BCE against frame labels is optional and, if used, attaches to a live score
tensor built from the live per-node losses.

TBPTT / step-boundary handling
------------------------------
The genuine next-frame predictive loss (§8.2) keeps the one-frame-old GAT
graph alive so gradients reach GAT -> LIF -> encoder-facing weights. A
parameter update between that graph's creation and its backward would
invalidate it (in-place version bump on saved weights). Therefore the
optimiser steps every `update_every` frames: losses accumulate across the
window, one backward + step happens at the boundary, and the embedding
buffer is cleared so no retained graph ever crosses a parameter update.
(v, s) are still detached every frame — the retained graph never spans more
than one frame; only the *step cadence* is windowed.

Other notes:
  * the phase-memory EMA is a statistic, not a parameter — it never sees
    gradients (PhaseMemory detaches all inputs);
  * NEVER call step() on the evaluation split. At evaluation, run the model
    only: the phase memory still fits online (that is the point), but no
    parameter updates happen.
"""

from __future__ import annotations

import torch
from torch import nn

from .config import STGNConfig
from .model import STGN, FrameResult


class Trainer:
    def __init__(self, model: STGN, cfg: STGNConfig | None = None,
                 use_bce: bool = False, update_every: int = 4):
        self.model = model
        self.cfg = cfg or model.cfg
        self.use_bce = use_bce
        self.update_every = max(2, update_every)
        self.opt = torch.optim.Adam(model.parameters(), lr=self.cfg.lr)
        self.bce = nn.BCELoss()
        self._pending: list[torch.Tensor] = []
        self._frames_seen = 0

    def _frame_loss(self, result: FrameResult, gt_anomaly: int | None
                    ) -> torch.Tensor | None:
        losses = list(result.pred_losses)
        if not losses:
            return None
        loss = torch.stack(losses).mean()
        if self.use_bce and gt_anomaly is not None:
            live = [self.cfg.beta * min(n.z / (2 * self.cfg.z_thresh), 1.0)
                    + (1 - self.cfg.beta) * torch.sigmoid(n.l_pred)
                    for n in result.nodes if n.l_pred is not None]
            if live:
                s = torch.stack(live).max().clamp(1e-6, 1 - 1e-6)
                loss = loss + self.bce(s, torch.tensor(float(gt_anomaly)))
        return loss

    def step(self, result: FrameResult, gt_anomaly: int | None = None
             ) -> float | None:
        """Accumulate this frame's live loss; optimise at window boundaries.
        Returns the window loss when an optimiser step ran, else None."""
        self._frames_seen += 1
        loss = self._frame_loss(result, gt_anomaly)
        if loss is not None:
            self._pending.append(loss)

        if self._frames_seen % self.update_every != 0 or not self._pending:
            return None

        total = torch.stack(self._pending).mean()
        self.opt.zero_grad()
        total.backward()
        self.opt.step()
        self._pending.clear()
        # drop retained graphs that would otherwise cross the param update
        self.model.pred.reset()
        return float(total.detach())
