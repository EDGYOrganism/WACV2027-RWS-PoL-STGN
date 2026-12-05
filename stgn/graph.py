"""Stage 4 — continuous-time message passing (spec §6).

Fixes vs the prototype:
  * dt_ij is REAL elapsed seconds since this pair of global_ids last
    interacted (from timestamps) — not a frame-index difference;
  * the time-decay kernel exp(-lambda * dt) is applied to every message;
  * messages incident on a node are AGGREGATED (mean) before a single LIF
    update per node per frame — no last-edge-wins overwrite.

Message definition: m_{j->i} = xcorr(s_i, s_j) is implemented as circular
cross-correlation per neuron over the T axis, normalised by T:

    m[d, tau] = (1/T) * sum_t s_i[d, t] * s_j[d, (t + tau) mod T]

which keeps the [D, T] shape expected by the LIF per-timestep input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

import torch


def circular_xcorr(s_i: torch.Tensor, s_j: torch.Tensor) -> torch.Tensor:
    """Per-neuron circular cross-correlation, [D,T] x [D,T] -> [D,T]."""
    T = s_i.shape[-1]
    cols = [(s_i * torch.roll(s_j, shifts=-tau, dims=-1)).sum(dim=-1)
            for tau in range(T)]
    return torch.stack(cols, dim=-1) / T


def time_decay(dt_seconds: float, lam: float) -> float:
    return math.exp(-lam * max(dt_seconds, 0.0))


@dataclass
class Edge:
    i: int                      # index into current frame's node list
    j: int
    gid_i: int
    gid_j: int
    dist: float                 # pixels
    dt: float                   # REAL seconds since pair last interacted
    deg_i: int
    deg_j: int

    def features(self) -> torch.Tensor:
        """e_ij = [dist, dt, deg(i), deg(j)] (§6), lightly normalised."""
        return torch.tensor([self.dist / 1000.0,
                             math.log1p(max(self.dt, 0.0)) / 10.0,
                             float(self.deg_i),
                             float(self.deg_j)])


EDGE_FEAT_DIM = 4


class CooccurrenceLog:
    """Persistent (gid_i, gid_j) -> {count, last_t}. Required for the
    "never seen together" scenarios ST6/ST17 and supplies dt_ij.
    """

    def __init__(self):
        self._log: dict[tuple[int, int], dict] = {}

    @staticmethod
    def _key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a <= b else (b, a)

    def seconds_since(self, a: int, b: int, now: datetime) -> float | None:
        e = self._log.get(self._key(a, b))
        return None if e is None else (now - e["last_t"]).total_seconds()

    def count(self, a: int, b: int) -> int:
        e = self._log.get(self._key(a, b))
        return 0 if e is None else e["count"]

    def merge(self, old: int, keep: int) -> None:
        """Re-key pair history when the gallery folds two fragments together."""
        for k in [k for k in self._log if old in k]:
            other = k[0] if k[1] == old else k[1]
            if other == keep:
                del self._log[k]
                continue
            nk = self._key(other, keep)
            src = self._log.pop(k)
            dst = self._log.get(nk)
            if dst is None:
                self._log[nk] = src
            else:
                # Both fragments met `other`, so the pair was seen the sum of
                # the two counts and last seen at the later of the two times.
                # Keeping one and discarding the other would lose exactly the
                # history consolidation exists to preserve, and ST6/ST17 score
                # off this count.
                dst["count"] += src["count"]
                dst["last_t"] = max(dst["last_t"], src["last_t"])

    def partners(self, gid: int, min_count: int) -> list[int]:
        """gids that have co-occurred with `gid` at least min_count times
        (habitual companions — ST1 missing-group-member checks)."""
        out = []
        for (a, b), e in self._log.items():
            if e["count"] >= min_count:
                if a == gid and b != gid:
                    out.append(b)
                elif b == gid and a != gid:
                    out.append(a)
        return out

    def record(self, a: int, b: int, now: datetime) -> None:
        k = self._key(a, b)
        e = self._log.get(k)
        if e is None:
            self._log[k] = {"count": 1, "last_t": now}
        else:
            e["count"] += 1
            e["last_t"] = now


def build_edges(nodes: list[dict], now: datetime, cooc: CooccurrenceLog,
                proximity_px: float) -> list[Edge]:
    """nodes: [{'gid', 'center_px', 'det'}]. Instantiates an edge for every
    pair closer than proximity_px. dt = seconds since the pair last
    co-occurred; a first-ever interaction gets dt = 0 (undecayed message).

    Proximity is the gap between the boxes, not between their centres.
    Centre distance scales with object size, so a person standing against a
    van sits 300-500 px from its centre and never connects: measured over
    SynPoL, only 1295 of the 3182 multi-node frames formed an edge under
    the centre rule, against 2189 under this one. `dist` keeps reporting the
    centre distance, which is what the edge feature encodes.
    """
    n = len(nodes)
    pairs, deg = [], [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            xi, yi = nodes[i]["center_px"]
            xj, yj = nodes[j]["center_px"]
            d = math.hypot(xi - xj, yi - yj)
            ax1, ay1, ax2, ay2 = nodes[i]["det"].bbox
            bx1, by1, bx2, by2 = nodes[j]["det"].bbox
            gap = math.hypot(max(0.0, bx1 - ax2, ax1 - bx2),
                             max(0.0, by1 - ay2, ay1 - by2))
            if gap < proximity_px:
                pairs.append((i, j, d))
                deg[i] += 1
                deg[j] += 1
    edges = []
    for i, j, d in pairs:
        gi, gj = nodes[i]["gid"], nodes[j]["gid"]
        dt = cooc.seconds_since(gi, gj, now)
        # dt < 0 happens when clips are processed out of chronological order
        # (e.g. overlapping cameras) — treat as "just interacted", not a crash
        edges.append(Edge(i=i, j=j, gid_i=gi, gid_j=gj, dist=d,
                          dt=0.0 if dt is None else max(dt, 0.0),
                          deg_i=deg[i], deg_j=deg[j]))
    return edges


def aggregate_messages(edges: list[Edge], spikes: dict[int, torch.Tensor],
                       d_total: int, t_steps: int, lam: float
                       ) -> dict[int, torch.Tensor]:
    """Return node_index -> MEAN of all decayed incident messages [D, T].

    `spikes[node_index]` are the spike trains used for correlation (the
    previous frame's persistent s_history for each endpoint's global_id;
    zeros for identities never seen before).
    """
    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    for e in edges:
        s_i, s_j = spikes[e.i], spikes[e.j]
        w = time_decay(e.dt, lam)
        m_to_i = w * circular_xcorr(s_i, s_j)
        m_to_j = w * circular_xcorr(s_j, s_i)
        for idx, m in ((e.i, m_to_i), (e.j, m_to_j)):
            if idx in sums:
                sums[idx] = sums[idx] + m
                counts[idx] += 1
            else:
                sums[idx] = m
                counts[idx] = 1
    return {idx: sums[idx] / counts[idx] for idx in sums}
