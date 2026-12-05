"""Per-identity dwell duration — the term the architecture has no analogue for.

Measured motivation. ST19's anomaly is "Dwl_B stayed five hours on a
two-person day", where two-person days normally run two hours. On the 37
frames where that is fully observable the model scores AUROC 0.5003 — exact
chance — and the mean score on anomalous frames (0.5816) is indistinguishable
from normal (0.5793). The reason is structural rather than a tuning failure:
`PhaseMemory` scores the INSTANTANEOUS hour-of-day, and B at 11:00 is
perfectly ordinary on four-person days. No amount of training separates the
cases, because elapsed presence is nowhere in the state.

Two design points.

1. The score is on the visit IN PROGRESS, not on completed visits. `elapsed`
   is compared against the prior every frame, so the stream fires at the
   moment the subject outstays its routine rather than after it leaves. That
   matches how the anomaly becomes observable and is what makes onset-aligned
   evaluation meaningful.

2. The prior is conditioned on GROUP COMPOSITION (`dwell_key="companions"`).
   A per-identity duration prior alone cannot solve ST19: B's normal visits
   are bimodal (2 h on two-person days, 5 h on four-person days), so a single
   mu lands near 3.5 h with a wide sigma and the anomalous 5 h sits inside it
   — the same unimodality that costs the phase memory elsewhere. Keying on
   how many distinct companions have been seen during the visit splits the
   two routines apart, and it reads companionship off the co-occurrence
   structure, so the term is relational rather than merely temporal.

Durations are stored in log space: visit lengths span minutes to hours, and a
symmetric sigma on raw seconds makes the short-visit prior meaningless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class _Visit:
    start: datetime
    last: datetime
    companions: set = field(default_factory=set)


@dataclass
class _Stat:
    mu: float = 0.0          # EMA of log1p(duration_seconds)
    sigma: float = 0.0
    n: int = 0


class DwellMemory:
    """Per-key statistics over visit duration, scored while the visit runs."""

    def __init__(self, cfg):
        self.alpha = cfg.dwell_alpha
        self.thresh = cfg.dwell_thresh
        self.min_visits = cfg.dwell_min_visits
        self.gap = cfg.dwell_gap_secs
        self.sigma_floor = cfg.dwell_sigma_floor
        self.key_mode = cfg.dwell_key          # gid | companions
        self.bucket = cfg.dwell_companion_bucket
        self._open: dict[int, _Visit] = {}
        self._stat: dict = {}

    # -- keys ---------------------------------------------------------------
    def _key(self, gid: int, v: _Visit):
        if self.key_mode == "gid":
            return gid
        n = len(v.companions)
        if self.bucket > 1:
            n = min(n // self.bucket, 8) * self.bucket
        return (gid, n)

    # -- lifecycle ----------------------------------------------------------
    def _close(self, gid: int) -> None:
        v = self._open.pop(gid, None)
        if v is None:
            return
        dur = (v.last - v.start).total_seconds()
        if dur <= 0:
            return
        k = self._key(gid, v)
        s = self._stat.setdefault(k, _Stat())
        x = math.log1p(dur)
        if s.n == 0:
            s.mu, s.sigma = x, self.sigma_floor
        else:
            s.mu += self.alpha * (x - s.mu)
            s.sigma += self.alpha * (abs(x - s.mu) - s.sigma)
        s.n += 1

    def end_clip(self) -> None:
        """Close every open visit. A visit does not span clips: each clip is a
        day here, and carrying one across the boundary would fabricate a
        multi-day dwell that never happened.
        """
        for gid in list(self._open):
            self._close(gid)

    def merge(self, old: int, keep: int) -> None:
        v = self._open.pop(old, None)
        if v is not None and keep not in self._open:
            self._open[keep] = v

    # -- per frame ----------------------------------------------------------
    def observe(self, gid: int, now: datetime, companions: set) -> float:
        """Update this identity's visit and score its elapsed duration.

        Returns a score in [0, 1]: one-sided, because a SHORTER-than-usual
        visit is not evidence of anything, and an identity whose key has not
        completed `min_visits` yet scores 0 rather than guessing.
        """
        v = self._open.get(gid)
        if v is not None and (now - v.last).total_seconds() > self.gap:
            self._close(gid)                    # gap: previous visit ended
            v = None
        if v is None:
            v = _Visit(start=now, last=now)
            self._open[gid] = v
        v.last = now
        v.companions |= set(companions)

        s = self._stat.get(self._key(gid, v))
        if s is None or s.n < self.min_visits:
            return 0.0
        elapsed = (now - v.start).total_seconds()
        if elapsed <= 0:
            return 0.0
        z = (math.log1p(elapsed) - s.mu) / (s.sigma + self.sigma_floor)
        return min(max(z, 0.0) / (2.0 * self.thresh), 1.0)

    # -- introspection ------------------------------------------------------
    def stats(self) -> dict:
        return {str(k): (round(math.expm1(v.mu)), v.n)
                for k, v in self._stat.items()}
