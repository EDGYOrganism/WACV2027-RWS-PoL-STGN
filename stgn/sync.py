"""Stage 7.1 — pairwise spike-synchrony novelty.

The synchrony term was specified as an additive bias on the attention logits
(§7). Three measurements say it cannot do any work there:

  * it reaches the frame score only through sigmoid(L_pred), which spans
    [0.500, 0.555] and is weighted (1 - beta) = 0.1, capping its effect at
    0.0055 -- the measured maximum over 76072 frames is 0.0064;
  * softmax is shift-invariant, so only how synchrony VARIES across one
    neighbourhood matters, and it is skipped entirely for a single neighbour
    (2189 of 11820 frames have any neighbourhood at all, and none of the six
    temporal scenarios ever holds two entities);
  * given a free per-head weight, training drives it to ~0.005 and leaves it.

This module keeps the attention term and adds the reading that carries the
signal: coincidence is a MEASUREMENT of behavioural coupling between two
entities, so what is anomalous is coupling that departs from what this pair
of classes normally shows. Measured per-edge AUROC of raw coincidence against
the frame label, before any prior is applied:

    ST7 crowding      0.158        ST17 unfamiliar pair   0.284
    ST13 brief meet   0.236        ST1  group co-occur.   0.340
    ST2 loitering     0.825        ST3  wrong direction   0.413

The sign is not consistent, and that is the point. A crowd is a set of people
at unrelated phases, so crowding DESYNCHRONISES (0.158); two people loitering
together are both stationary in the same place, so loitering SYNCHRONISES
(0.825). A one-sided additive bias cannot express both. A two-sided deviation
from a learned prior expresses both, and is what the scene priors already do
for every other scalar statistic (`_EmaStat.z`).

Gating follows §5.2 as elsewhere: an observation that scores anomalous does
not update the statistic, so a sustained anomaly stays flagged instead of
normalising itself away.
"""

from __future__ import annotations

import torch

from .config import STGNConfig
from .graph import Edge
from .scene import _EmaStat


def correlogram(s_i: torch.Tensor, s_j: torch.Tensor,
                sl: tuple[int, int] | None = None) -> tuple[float, float]:
    """Return (c0, sharp) for two [D, T] spike trains.

    c0     normalised coincidence at zero lag -- how often the two fire in
           the SAME timestep. Summing over T before comparing collapses
           each train to a rate vector and discards
           exactly the timing this quantity is defined on; it also leaves
           cosine similarity on non-negative rates, which measured
           0.952 +/- 0.038 (ST4) to 0.966 +/- 0.015 (ST17). Near-constant,
           so it carried almost nothing. Multiplying before summing spreads
           it out to sd 0.06-0.13.
    sharp  peak of the cross-correlogram above its own mean over lags. A
           flat correlogram means the two trains are independent however
           densely they fire; a peaked one means the coupling is specific to
           an alignment. Unlike c0 this is invariant to overall firing rate,
           and it measures ANTI-correlated with c0 in practice, so the two
           are complementary rather than one refining the other:

               scenario   c0 AUROC   sharp AUROC
               ST7        0.158      0.657
               ST17       0.284      0.727
               ST2        0.825      0.207

    The lag at which the peak occurs was measured too and is NOT returned:
    |argmax| scored AUROC 0.494-0.618, i.e. noise. With T = 8 timesteps and
    a rate-like population code there is no usable "who leads whom" here, so
    no claim about temporal ordering is made.
    """
    if sl is not None:
        a, b = sl
        s_i, s_j = s_i[a:b], s_j[a:b]
    den = (s_i.sum() * s_j.sum()).clamp(min=1e-8).sqrt()
    T = s_i.shape[-1]
    cc = [float((s_i * torch.roll(s_j, -tau, dims=-1)).sum() / den)
          for tau in range(T)]
    return cc[0], max(cc) - sum(cc) / T


def coincidence(s_i: torch.Tensor, s_j: torch.Tensor,
                sl: tuple[int, int] | None = None) -> float:
    """Zero-lag term only (kept for the attention bias and for tests)."""
    return correlogram(s_i, s_j, sl)[0]


class SynchronyMemory:
    """Online two-sided novelty over pairwise coincidence.

    Two statistics, both class-conditioned and both gated:

    pair  (cls_i, cls_j) -> expected coincidence on an edge. Catches a single
          pair that is unusually coupled or uncoupled (ST2, ST13, ST17).
    crowd cls -> expected MEAN coincidence over a node's incident edges.
          Catches a node embedded in a set of mutually unrelated entities,
          which is what crowding looks like from inside it (ST7).

    Keyed by class rather than by identity on purpose: the scenarios that
    need this are exactly the ones where the pair has no history (a stranger
    tailgating, two people meeting once), so a per-pair prior would still be
    in warm-up at the moment it is needed. Familiarity is already carried by
    the co-occurrence log and consumed by the scene priors.
    """

    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        # one prior per (class pair, feature) and per (class, feature)
        self._pair: dict[tuple, _EmaStat] = {}
        self._crowd: dict[tuple, _EmaStat] = {}
        self.last_edges: list[tuple[int, int, float, float, float]] = []

    def _slice(self) -> tuple[int, int] | None:
        name = self.cfg.sync_slice
        return None if name == "full" else self.cfg.layers[name]

    def _score(self, stat: _EmaStat, x: float) -> float:
        """Two-sided z, graded, with the §5.2 gated update.

        GRADED, not `_squash`ed. The scene priors hard-zero anything below
        z_thresh because they are rules -- a relation either violates the
        prior or it does not. Coincidence is a measurement whose value is in
        its ORDERING, and AUROC scores ordering: hard-zeroing collapsed 218
        of 224 visible ST7 frames to exactly 0.0 and took the stream's AUROC
        from 0.842 (raw, measured per edge) to 0.531. This is the same map
        the phase stream already uses in `joint_score`, min(z / 2 z_thr, 1),
        which has no floor gate either. The UPDATE stays gated on z_thresh,
        so a sustained anomaly still does not normalise itself away.
        """
        if stat.n < self.cfg.sync_min_n:
            stat.observe(x)
            return 0.0
        z = stat.z(x, self.cfg.sync_sigma_floor)
        if z < self.cfg.sync_z_thresh:
            stat.observe(x)
        return min(z / (2.0 * self.cfg.sync_z_thresh), 1.0)

    def _stat(self, table: dict, key) -> _EmaStat:
        return table.setdefault(key, _EmaStat(self.cfg.stat_alpha))

    def observe_frame(self, edges: list[Edge], spikes: list[torch.Tensor],
                      node_cls: list[str]) -> list[float]:
        """Return a per-node synchrony-novelty score in [0, 1]."""
        out = [0.0] * len(spikes)
        self.last_edges = []
        if not edges:
            return out

        sl = self._slice()
        inc: list[list[tuple[float, float]]] = [[] for _ in range(len(spikes))]
        best: list[float] = [0.0] * len(spikes)
        for e in edges:
            c0, sharp = correlogram(spikes[e.i], spikes[e.j], sl)
            key = (node_cls[e.i], node_cls[e.j])
            if key[0] > key[1]:
                key = (key[1], key[0])
            s = self._score(self._stat(self._pair, key + ("c0",)), c0)
            if self.cfg.sync_sharp:
                s = max(s, self._score(
                    self._stat(self._pair, key + ("sharp",)), sharp))
            self.last_edges.append((e.i, e.j, c0, sharp, s))
            for idx in (e.i, e.j):
                inc[idx].append((c0, sharp))
                best[idx] = max(best[idx], s)

        for i in range(len(spikes)):
            if not inc[i]:
                continue
            out[i] = best[i]
            if self.cfg.sync_crowd:
                n = len(inc[i])
                cs = self._score(self._stat(self._crowd, (node_cls[i], "c0")),
                                 sum(c for c, _ in inc[i]) / n)
                if self.cfg.sync_sharp:
                    cs = max(cs, self._score(
                        self._stat(self._crowd, (node_cls[i], "sharp")),
                        sum(s for _, s in inc[i]) / n))
                # noisy-or, so an edge-level and a neighbourhood-level
                # departure reinforce rather than one masking the other
                out[i] = 1.0 - (1.0 - out[i]) * (1.0 - cs)
        return out
