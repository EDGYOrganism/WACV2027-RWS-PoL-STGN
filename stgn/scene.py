"""Scene-level statistical priors — full scenario-file coverage.

The per-identity phase/predictive streams (§5/§8) cover the "known identity
at an unusual time/place" families. This module adds the mechanisms for
everything else in the scenario file:

  * presence / visit-frequency stats ..... T4 (absence), ST15, ST1 (partner)
  * class-conditioned place occupancy .... Sp2, Sp3, Sp6, ST14, ST16
  * class-conditioned flow (heading) ..... Sp9, ST3 (wrong way/side)
  * geometric relations + novelty log .... Sp1, Sp8 (on-top), Sp10 (chains)
  * sustained-proximity durations ........ Sp5
  * abandonment .......................... Sp7 (object left behind)
  * blocking (busy-cell stationarity) .... Sp4, ST10
  * dwell / loitering durations .......... ST2, ST5, ST11
  * sustained slow movement .............. ST8
  * concurrent-count prior ............... ST7 (crowding)
  * entry-gap prior ...................... ST4 (tailgating)
  * clip-start object appearance ......... ST13 (overnight)
  * never-seen-together pair novelty ..... ST6, ST9, ST17

Everything is an online statistic with phase-memory-style gating (§5.2):
during warmup all observations update the statistic; once converged, an
observation that scores anomalous does NOT update it, so a persistent
anomaly stays flagged instead of normalising itself away. All scores are
in [0, 1] and are combined with the joint score by max() in model.step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import torch

from .config import STGNConfig
from .data import DETECTION_CLASSES
from .graph import CooccurrenceLog

HOUR_BINS = 8                       # 3-hour bins condition occupancy/counts


def hour_bin(ts: datetime) -> int:
    return (ts.hour * HOUR_BINS) // 24


def cell_of(xy_norm: tuple[float, float], grid: int) -> int:
    x = min(max(xy_norm[0], 0.0), 1.0 - 1e-6)
    y = min(max(xy_norm[1], 0.0), 1.0 - 1e-6)
    return int(y * grid) * grid + int(x * grid)


def _squash(z: float, z_thresh: float) -> float:
    """z -> [0,1] score; silent below threshold (same scale as §8.3)."""
    return min(z / (2.0 * z_thresh), 1.0) if z >= z_thresh else 0.0


def _ang_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


class _EmaStat:
    """Scalar EMA (mu, sigma) — the scalar cousin of PhaseMemory."""

    __slots__ = ("alpha", "mu", "sigma", "n")

    def __init__(self, alpha: float):
        self.alpha, self.mu, self.sigma, self.n = alpha, 0.0, 0.0, 0

    def observe(self, x: float) -> None:
        if self.n == 0:
            self.mu, self.sigma = x, max(abs(x) * 0.25, 1e-3)
        else:
            self.mu += self.alpha * (x - self.mu)
            self.sigma += self.alpha * (abs(x - self.mu) - self.sigma)
        self.n += 1

    def z(self, x: float, floor: float = 0.0) -> float:
        """Two-sided z with a sigma floor (avoids exploding on degenerate
        near-zero variance from a perfectly regular simulation)."""
        if self.n == 0:
            return 0.0
        return abs(x - self.mu) / (self.sigma + max(floor, 1e-6))

    def signed_z(self, x: float, floor: float = 0.0) -> float:
        if self.n == 0:
            return 0.0
        return (x - self.mu) / (self.sigma + max(floor, 1e-6))


class _GapStat:
    """Inter-arrival statistics over LOG seconds with up to two modes.

    Real routines are multi-modal (within-day session gaps vs overnight
    gaps). A single gated EMA locks onto whichever mode it sees first and
    then flags the other one forever. Here a gap far from an immature mode
    silently spawns a second mode (learning the regime); once the nearest
    mode is mature, a far gap is scored as anomalous (T4 return, ST15
    frequency change) and gated out of the statistics.
    """

    __slots__ = ("alpha", "floor", "min_n", "z_thresh", "modes")

    def __init__(self, alpha: float, floor: float, min_n: int,
                 z_thresh: float):
        self.alpha, self.floor = alpha, floor
        self.min_n, self.z_thresh = min_n, z_thresh
        self.modes: list[_EmaStat] = []

    def _spawn(self, lg: float) -> None:
        m = _EmaStat(self.alpha)
        m.observe(lg)
        m.sigma = self.floor       # not |lg|/4 — log-gaps start tight
        self.modes.append(m)
        self.modes.sort(key=lambda m: m.mu)

    def score_and_observe(self, gap_secs: float) -> float:
        lg = math.log(max(gap_secs, 1.0))
        if not self.modes:
            self._spawn(lg)
            return 0.0
        m = min(self.modes, key=lambda m: abs(lg - m.mu))
        mature = m.n >= self.min_n
        z = abs(lg - m.mu) / (max(m.sigma, 0.0) + self.floor)
        if z < self.z_thresh or not mature:
            m.observe(lg)
            return z if mature else 0.0
        if len(self.modes) < 2:
            self._spawn(lg)        # new regime — flagged once, then learned
        return z

    def long_z(self, gap_secs: float) -> float:
        """Signed z of `gap` vs the LARGEST mode — absence detection."""
        if not self.modes or self.modes[-1].n < self.min_n:
            return 0.0
        m = self.modes[-1]
        lg = math.log(max(gap_secs, 1.0))
        return (lg - m.mu) / (max(m.sigma, 0.0) + self.floor)


@dataclass
class NodeObs:
    """What the scene layer needs to know about one resolved node."""
    gid: int
    cls: str
    bbox: tuple                     # px
    center_px: tuple[float, float]
    xy: tuple[float, float]        # normalised bottom-centre
    cell: int
    speed: float                    # frame-diagonal-normalised px/frame
    heading: float | None           # None when at rest
    stationary: bool


def _gap_n(g) -> int:
    """Total observations behind a _GapStat, across its modes."""
    return sum(m.n for m in g.modes)


@dataclass
class _Presence:
    cls: str
    first_seen: datetime
    last_seen: datetime
    visit_start: datetime
    n_visits: int = 1
    gap_stat: _GapStat = None       # inter-arrival stats between visits
    hb_hist: list = field(default_factory=lambda: [0.0] * HOUR_BINS)


@dataclass
class _Dwell:
    anchor: tuple[float, float]
    start: datetime
    last: datetime


class SceneContext:
    def __init__(self, cfg: STGNConfig):
        self.cfg = cfg
        self.frames_seen = 0
        # clip bookkeeping (ST13)
        self._cur_clip: str | None = None
        self._clips_seen = 0
        self._frames_into_clip = 0
        # presence / visits
        self._presence: dict[int, _Presence] = {}
        # class-conditioned occupancy: cls -> [HOUR_BINS, K] counts
        k = cfg.loc_grid * cfg.loc_grid
        self._occ = {c: torch.zeros(HOUR_BINS, k) for c in DETECTION_CLASSES}
        # class-conditioned flow: (cls, cell) -> [sum_cos, sum_sin, n]
        self._flow: dict[tuple[str, int], list[float]] = {}
        # relation novelty log: (cls_a, rel, cls_b) -> count
        self._rel: dict[tuple[str, str, str], int] = {}
        # sustained proximity streaks: (gid_a, gid_b) -> (start, last)
        self._near: dict[tuple[int, int], tuple[datetime, datetime]] = {}
        self._near_stat: dict[tuple[str, str], _EmaStat] = {}
        # dwell / loitering
        self._dwell: dict[int, _Dwell] = {}
        self._dwell_stat: dict[int, _EmaStat] = {}      # per gid
        self._dwell_cls: dict[str, _EmaStat] = {}       # class fallback
        # slow walk
        self._speed_stat: dict[str, _EmaStat] = {}
        self._slow: dict[int, int] = {}
        # abandonment
        self._last_near_person: dict[int, datetime] = {}
        # counts / entries
        self._count_stat: dict[tuple[str, int], _EmaStat] = {}
        self._last_entry: tuple[datetime, int] | None = None   # (ts, gid)
        self._entry_gap = _EmaStat(cfg.stat_alpha)
        # observed frame spacing — scales the visit-boundary threshold so
        # sparsely sampled clips don't turn every frame gap into a "visit"
        self._dt_ema: float | None = None
        self._last_frame_ts: datetime | None = None
        # partner checks (ST1)
        self._pending: list[tuple[int, datetime, list[int]]] = []

    def merge(self, old: int, keep: int) -> None:
        """Carry per-identity and per-pair state across a gallery merge.

        Every store below is keyed by global id. Without this the statistics
        belonging to a fragment are orphaned the moment the gallery folds it
        into another identity, so consolidation silently discards exactly the
        history it was meant to preserve.
        """
        src = self._presence.pop(old, None)
        if src is not None:
            dst = self._presence.get(keep)
            if dst is None:
                self._presence[keep] = src
            else:
                # Both halves are the same entity, so their visits add: the
                # counts sum, the hour histogram sums elementwise, and the
                # window spans both. Keeping one and dropping the other would
                # halve the visit history that absence detection scores on.
                dst.first_seen = min(dst.first_seen, src.first_seen)
                dst.last_seen = max(dst.last_seen, src.last_seen)
                dst.visit_start = max(dst.visit_start, src.visit_start)
                dst.n_visits += src.n_visits
                dst.hb_hist = [a + b for a, b in zip(dst.hb_hist, src.hb_hist)]
                # Gated EMAs cannot be pooled from summary statistics; take
                # whichever is better observed rather than whichever won the
                # race to be the surviving gid.
                if dst.gap_stat is None or (
                        src.gap_stat is not None
                        and _gap_n(src.gap_stat) > _gap_n(dst.gap_stat)):
                    dst.gap_stat = src.gap_stat

        for store in (self._dwell, self._dwell_stat, self._slow,
                      self._last_near_person):
            if old not in store:
                continue
            v = store.pop(old)
            cur = store.get(keep)
            if cur is None:
                store[keep] = v
            elif store is self._dwell_stat:
                store[keep] = v if v.n > cur.n else cur       # better observed
            elif store is self._slow:
                store[keep] = max(cur, v)                     # frame counter
            elif store is self._last_near_person:
                store[keep] = max(cur, v)                     # later sighting
            # _dwell is a live anchor//window: the surviving one is current

        for k in [k for k in self._near if old in k]:
            other = k[0] if k[1] == old else k[1]
            v = self._near.pop(k)
            if other == keep:                # a pair with itself: drop
                continue
            nk = (min(other, keep), max(other, keep))
            cur = self._near.get(nk)
            if cur is None:
                self._near[nk] = v
            else:
                self._near[nk] = (min(cur[0], v[0]), max(cur[1], v[1]))

    # -- small helpers -------------------------------------------------------
    def _stat(self, table: dict, key, alpha: float | None = None) -> _EmaStat:
        s = table.get(key)
        if s is None:
            s = table[key] = _EmaStat(alpha or self.cfg.stat_alpha)
        return s

    def _rel_novelty(self, key: tuple[str, str, str]) -> float:
        """1.0 for a relation configuration never seen after warmup.
        Gated: novel observations never enter the log."""
        if self.frames_seen < self.cfg.scene_warmup:
            self._rel[key] = self._rel.get(key, 0) + 1
            return 0.0
        c = self._rel.get(key, 0)
        if c == 0:
            return 1.0
        self._rel[key] = c + 1
        return 0.0

    @staticmethod
    def _on_top(a: NodeObs, b: NodeObs, min_overlap: float,
                min_contained: float = 0.8, max_area_frac: float = 0.5) -> bool:
        """Is a resting on b?  Two viewpoints, two signatures.

        Side-on, a sits ABOVE b: its top edge clears b's top edge and its
        base lands in b's upper half.  Looking DOWN, that never holds -- a
        bag on a bonnet projects INSIDE the vehicle's box -- so containment
        of a much smaller box counts as well.  Mere box overlap is
        deliberately not enough: under an overhead camera a pedestrian
        walking past a car overlaps it by projection alone, which is
        proximity (Sp5), not support (Sp1/Sp8).
        """
        ax1, ay1, ax2, ay2 = a.bbox
        bx1, by1, bx2, by2 = b.bbox
        aw, ah = max(ax2 - ax1, 1e-6), max(ay2 - ay1, 1e-6)

        ov = min(ax2, bx2) - max(ax1, bx1)
        if ov >= min_overlap * aw and by1 <= ay2 <= (by1 + by2) / 2.0 and ay1 < by1:
            return True

        ix = min(ax2, bx2) - max(ax1, bx1)
        iy = min(ay2, by2) - max(ay1, by1)
        if ix <= 0 or iy <= 0:
            return False
        return (ix * iy >= min_contained * aw * ah
                and aw * ah <= max_area_frac * max((bx2 - bx1) * (by2 - by1), 1e-6))

    @staticmethod
    def _edge_gap(a: NodeObs, b: NodeObs) -> float:
        """Shortest distance between two boxes; 0 when they touch or overlap.

        Centre-to-centre distance is meaningless when the boxes differ in
        size: a person pressed against a car is still 300-500 px from the
        car's centre, because that centre lies deep inside the vehicle.
        "Too close" is a statement about the gap between them, not their
        midpoints.
        """
        ax1, ay1, ax2, ay2 = a.bbox
        bx1, by1, bx2, by2 = b.bbox
        dx = max(0.0, bx1 - ax2, ax1 - bx2)
        dy = max(0.0, by1 - ay2, ay1 - by2)
        return math.hypot(dx, dy)

    @staticmethod
    def _adjacent(a: NodeObs, b: NodeObs) -> bool:
        """Boxes overlapping after 10% dilation — blocking/adjacency proxy."""
        def grow(bb):
            x1, y1, x2, y2 = bb
            gx, gy = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
            return x1 - gx, y1 - gy, x2 + gx, y2 + gy
        ax1, ay1, ax2, ay2 = grow(a.bbox)
        bx1, by1, bx2, by2 = grow(b.bbox)
        return min(ax2, bx2) > max(ax1, bx1) and min(ay2, by2) > max(ay1, by1)

    def _visit_thresh(self) -> float:
        """Gap that starts a new visit: at least visit_gap_secs, scaled to
        ~6x the observed frame spacing, capped at 3 h."""
        base = self.cfg.visit_gap_secs
        if self._dt_ema is not None:
            base = max(base, 6.0 * self._dt_ema)
        return min(base, 10800.0)

    def _activity_rarity(self, hb: int) -> float:
        """1 when the current hour-bin is historically quiet, 0 at peak."""
        totals = sum(o.sum(dim=1) for o in self._occ.values())
        mx = float(totals.max())
        return 1.0 - float(totals[hb]) / mx if mx > 0 else 0.0

    # -- the per-frame update ------------------------------------------------
    def observe_frame(self, obs: list[NodeObs], clip_id: str, ts: datetime,
                      cooc: CooccurrenceLog
                      ) -> tuple[list[float], dict[str, float]]:
        """Score this frame's nodes against every scene prior, then apply
        gated updates. Returns ([0,1] score per node, frame-level events)."""
        cfg = self.cfg
        self.frames_seen += 1
        if clip_id != self._cur_clip:
            if self._cur_clip is not None:
                self._clips_seen += 1
            self._cur_clip = clip_id
            self._frames_into_clip = 0
        self._frames_into_clip += 1

        if self._last_frame_ts is not None:
            dt = (ts - self._last_frame_ts).total_seconds()
            if dt > 0 and (self._dt_ema is None or dt < 20 * self._dt_ema):
                self._dt_ema = dt if self._dt_ema is None \
                    else self._dt_ema + 0.1 * (dt - self._dt_ema)
        self._last_frame_ts = ts

        hb = hour_bin(ts)
        scores = [0.0] * len(obs)
        events: dict[str, float] = {}

        def bump(i: int, s: float) -> None:
            # max() over ~15 rules loses every ranking distinction as soon as
            # any one rule saturates. On a crowded real scene that is always:
            # every one of Ped2's 2010 test frames scores scene exactly 1.0
            # (one distinct value), so the stream carries no information and
            # no additional rule can help -- the max is already at its
            # ceiling. Noisy-or keeps accumulating instead, so two rules
            # firing outranks one. Off by default: it changes every reported
            # SynPoL number, so it has to be re-run, not assumed.
            if cfg.scene_agg == "noisy_or":
                scores[i] = 1.0 - (1.0 - scores[i]) * (1.0 - s)
            elif s > scores[i]:
                scores[i] = s

        # --- presence, visits, reappearance (T4 return, ST15), ST4, ST1 ----
        entries_this_frame = []
        first_time: set[int] = set()
        for i, o in enumerate(obs):
            p = self._presence.get(o.gid)
            if p is None:
                first_time.add(o.gid)
                self._presence[o.gid] = p = _Presence(
                    cls=o.cls, first_seen=ts, last_seen=ts, visit_start=ts,
                    gap_stat=_GapStat(cfg.stat_alpha, cfg.gap_sigma_floor,
                                      cfg.gap_min_n, cfg.z_thresh))
                visit_started = True
            else:
                gap = (ts - p.last_seen).total_seconds()
                visit_started = gap > self._visit_thresh()
                if visit_started:
                    z = p.gap_stat.score_and_observe(gap)
                    bump(i, _squash(z, cfg.z_thresh))
                    p.n_visits += 1
                    p.visit_start = ts
                    self._slow.pop(o.gid, None)
                p.last_seen = ts
            p.hb_hist[hb] += 1.0

            if visit_started:
                if o.cls == "person":
                    entries_this_frame.append(i)
                if cfg.cooc_rules:
                    partners = cooc.partners(o.gid, cfg.partner_min_count)
                    if partners:
                        self._pending.append((o.gid, ts, partners))

        # --- ST4 tailgating: one person entering hard on another's heels ---
        for i in entries_this_frame:
            gid = obs[i].gid
            if self._last_entry is not None and self._last_entry[1] != gid:
                gap = (ts - self._last_entry[0]).total_seconds()
                flagged = (self._entry_gap.n >= cfg.stat_min_n
                           and gap < cfg.tailgate_frac * self._entry_gap.mu)
                if flagged:
                    bump(i, 1.0)
                    events["tailgate"] = 1.0
                else:
                    self._entry_gap.observe(gap)      # gated
            self._last_entry = (ts, gid)

        # --- per-node place, flow, dwell, slow-walk ------------------------
        for i, o in enumerate(obs):
            # class-conditioned occupancy (Sp2/3/6, ST14, ST16)
            occ = self._occ.get(o.cls)
            if occ is None:      # class outside DETECTION_CLASSES, e.g. "animal"
                occ = self._occ[o.cls] = torch.zeros_like(self._occ["person"])
            total = float(occ[hb].sum())
            c = float(occ[hb, o.cell])
            rare = total >= cfg.occ_min_obs and c < cfg.occ_rare
            if rare:
                bump(i, 1.0 - c / cfg.occ_rare)
            # Cross-class novelty: the gate above is per-class, so a class
            # that was never common during the normal period can never be
            # flagged -- its first observations come from the anomaly itself.
            # On SynPoL that was the right call (fixing it reproduces the
            # presence confound). On a real benchmark it is fatal: UCSD Ped2's
            # anomaly IS a non-pedestrian entity on a pedestrian walkway, and
            # the whole training split holds ~151 vehicle detections against
            # an occ_min_obs of 200, so the vehicle prior never matures and a
            # cyclist can never be scored. Counting vehicle detections alone
            # separates that benchmark at AUROC 0.908; the model scored 0.450.
            #
            # Gating on how well the CELL is observed rather than the class
            # keeps the mechanism honest: it fires only where a place has a
            # long, well-populated history under OTHER classes, which is a
            # statement about place composition, not about mere presence.
            if cfg.occ_cross_class and not rare:
                cell_tot = sum(float(t[hb, o.cell]) for t in self._occ.values())
                if cell_tot >= cfg.occ_cell_min_obs and c < cfg.occ_rare:
                    bump(i, 1.0 - c / cfg.occ_rare)
            if not rare or cfg.occ_always_learn:      # gated
                occ[hb, o.cell] += 1.0

            # class-conditioned flow (Sp9, ST3)
            if o.heading is not None:
                f = self._flow.setdefault((o.cls, o.cell), [0.0, 0.0, 0])
                wrong = False
                if f[2] >= cfg.flow_min_obs:
                    conc = math.hypot(f[0], f[1]) / f[2]
                    if conc >= cfg.flow_conc_min:
                        mean_ang = math.atan2(f[1], f[0])
                        if _ang_diff(o.heading, mean_ang) > 2.0 * math.pi / 3.0:
                            wrong = True
                            bump(i, conc)
                if not wrong:                          # gated
                    f[0] += math.cos(o.heading)
                    f[1] += math.sin(o.heading)
                    f[2] += 1

            # dwell / loitering (ST2, ST5, ST11)
            d = self._dwell.get(o.gid)
            if d is None or math.dist(o.xy, d.anchor) > cfg.region_radius:
                if d is not None:
                    self._complete_dwell(o.gid, o.cls, d)
                self._dwell[o.gid] = d = _Dwell(anchor=o.xy, start=ts, last=ts)
            d.last = ts
            dur = (ts - d.start).total_seconds()
            if dur > 5.0:
                st = self._dwell_stat.get(o.gid)
                if st is None or st.n < cfg.stat_min_n:
                    st = self._dwell_cls.get(o.cls)
                if st is not None and st.n >= cfg.stat_min_n:
                    z = st.signed_z(dur, floor=max(1.0, 0.2 * st.mu))
                    bump(i, _squash(z, cfg.z_thresh))

            # sustained slow movement (ST8)
            sp = self._stat(self._speed_stat, o.cls)
            if o.stationary:
                self._slow[o.gid] = 0
            elif sp.n >= cfg.stat_min_n and o.speed < cfg.slow_frac * sp.mu:
                self._slow[o.gid] = self._slow.get(o.gid, 0) + 1
                if self._slow[o.gid] >= cfg.slow_frames:
                    bump(i, 1.0)
            else:
                self._slow[o.gid] = 0
                sp.observe(o.speed)                   # gated

        # --- pairwise geometry ---------------------------------------------
        persons = [o for o in obs if o.cls == "person"]
        for i, a in enumerate(obs):
            for j in range(i + 1, len(obs)):
                b = obs[j]
                dist = math.dist(a.center_px, b.center_px)

                # on-top relations (Sp1, Sp8)
                for (p_, q_, pi, qi) in ((a, b, i, j), (b, a, j, i)):
                    if p_.gid != q_.gid and \
                            self._on_top(p_, q_, cfg.on_top_overlap):
                        s = self._rel_novelty((p_.cls, "on", q_.cls))
                        bump(pi, s)
                        bump(qi, s)

                # sustained person<->stationary-vehicle proximity (Sp5)
                pair = {a.cls, b.cls}
                if pair == {"person", "vehicle"} and \
                        self._edge_gap(a, b) < cfg.near_px:
                    veh = a if a.cls == "vehicle" else b
                    if veh.stationary:
                        key = (min(a.gid, b.gid), max(a.gid, b.gid))
                        start, _ = self._near.get(key, (ts, ts))
                        self._near[key] = (start, ts)
                        ndur = (ts - start).total_seconds()
                        st = self._stat(self._near_stat, ("person", "vehicle"))
                        if st.n >= cfg.stat_min_n and ndur > 5.0:
                            z = st.signed_z(ndur, floor=max(2.0, 0.2 * st.mu))
                            s = _squash(z, cfg.z_thresh)
                            bump(i, s)
                            bump(j, s)

                # never-seen-together pair novelty (ST6, ST9, ST17)
                if cfg.cooc_rules and dist < cfg.proximity_px and \
                        a.gid != b.gid and \
                        self.frames_seen >= cfg.scene_warmup:
                    pa, pb = self._presence[a.gid], self._presence[b.gid]
                    if pa.n_visits >= cfg.pair_min_visits and \
                            pb.n_visits >= cfg.pair_min_visits:
                        cnt = cooc.count(a.gid, b.gid)
                        if cnt < 5:
                            s = (0.7 + 0.3 * self._activity_rarity(hb)) \
                                * (1.0 - cnt / 5.0)
                            bump(i, s)
                            bump(j, s)

        # --- stationary-vehicle chains (Sp10) ------------------------------
        vehs = [(i, o) for i, o in enumerate(obs)
                if o.cls == "vehicle" and o.stationary]
        if len(vehs) >= 3:
            comp = {i: i for i, _ in vehs}

            def find(x):
                while comp[x] != x:
                    comp[x] = comp[comp[x]]
                    x = comp[x]
                return x
            for ii, (i, a) in enumerate(vehs):
                for j, b in vehs[ii + 1:]:
                    if self._adjacent(a, b):
                        comp[find(i)] = find(j)
            sizes: dict[int, list[int]] = {}
            for i, _ in vehs:
                sizes.setdefault(find(i), []).append(i)
            for members in sizes.values():
                if len(members) >= 3:
                    s = self._rel_novelty(("vehicle", "chain3", "vehicle"))
                    for i in members:
                        bump(i, s)

        # --- abandonment (Sp7) and blocking (Sp4, ST10) --------------------
        p_occ = self._occ["person"]
        for i, o in enumerate(obs):
            if o.cls == "person":
                continue
            # Abandonment is about carried items, not vehicles: a parked car
            # whose driver has walked off is not "left behind", it is parked.
            near_person = any(
                self._edge_gap(o, p) < cfg.near_px for p in persons)
            if near_person:
                self._last_near_person[o.gid] = ts
            elif o.cls == "object" and \
                    o.stationary and o.gid in self._last_near_person and \
                    (ts - self._last_near_person[o.gid]).total_seconds() \
                    > cfg.abandon_secs:
                bump(i, 1.0)                           # left behind

            if o.stationary and float(p_occ[hb].sum()) >= cfg.occ_min_obs:
                rank = float(p_occ[hb, o.cell]) / max(float(p_occ[hb].max()),
                                                      1e-6)
                d = self._dwell.get(o.gid)
                still = d is not None and \
                    (ts - d.start).total_seconds() >= cfg.block_secs
                if rank >= 0.5 and still:
                    bump(i, rank)                      # blocking a busy cell

            # ST13: unknown object materialises at the start of a clip
            if o.cls == "object" and o.stationary and \
                    o.gid in first_time and self._clips_seen >= 1 and \
                    self._frames_into_clip <= cfg.overnight_frames:
                bump(i, 1.0)

        # --- concurrent-count prior (ST7) ----------------------------------
        for cls in DETECTION_CLASSES:
            n_cls = sum(1 for o in obs if o.cls == cls)
            st = self._stat(self._count_stat, (cls, hb))
            if st.n >= cfg.stat_min_n:
                z = st.signed_z(n_cls, floor=1.0)
                if z >= cfg.z_thresh:
                    events["count"] = max(events.get("count", 0.0),
                                          _squash(z, cfg.z_thresh))
                    continue                           # gated
            st.observe(float(n_cls))

        # --- expected-but-absent sweep (T4 while absent) -------------------
        present = {o.gid for o in obs}
        best_absence = 0.0
        for gid, p in self._presence.items():
            if gid in present:
                continue
            hist_total = sum(p.hb_hist)
            if hist_total <= 0 or p.hb_hist[hb] < 0.05 * hist_total:
                continue                               # not expected now
            gap = (ts - p.last_seen).total_seconds()
            z = p.gap_stat.long_z(gap)
            if z >= cfg.absence_k:
                best_absence = max(best_absence, _squash(z, cfg.z_thresh))
        if best_absence > 0:
            events["absence"] = best_absence

        # --- partner checks (ST1) ------------------------------------------
        still_pending = []
        for gid, t0, partners in self._pending:
            if (ts - t0).total_seconds() < cfg.partner_window_secs:
                still_pending.append((gid, t0, partners))
                continue
            window = timedelta(seconds=cfg.partner_window_secs)
            seen = any(
                pid in self._presence
                and self._presence[pid].last_seen >= t0 - window
                for pid in partners)
            if not seen:
                events["partner"] = max(events.get("partner", 0.0), 0.9)
        self._pending = still_pending

        # --- close stale streaks/dwells ------------------------------------
        for key, (start, last) in list(self._near.items()):
            if (ts - last).total_seconds() > 5.0:
                st = self._stat(self._near_stat, ("person", "vehicle"))
                ndur = (last - start).total_seconds()
                if st.n < cfg.stat_min_n or \
                        st.z(ndur, floor=max(2.0, 0.2 * st.mu)) < cfg.z_thresh:
                    st.observe(ndur)                  # gated
                del self._near[key]
        for gid, d in list(self._dwell.items()):
            if (ts - d.last).total_seconds() > self._visit_thresh():
                cls = self._presence[gid].cls if gid in self._presence \
                    else "person"
                self._complete_dwell(gid, cls, d)
                del self._dwell[gid]

        return scores, events

    def _complete_dwell(self, gid: int, cls: str, d: _Dwell) -> None:
        dur = (d.last - d.start).total_seconds()
        # A single observation is not a dwell: start == last, so it carries no
        # duration information. Recording them drags the prior to ~0 (a parked
        # vehicle learned mu=1s against a real 4h stay), after which every
        # genuine stay is flagged and the gate below stops the prior ever
        # learning otherwise. Note the threshold is 0, not a fixed number of
        # seconds -- frame spacing varies by three orders of magnitude.
        if dur <= 0.0:
            return
        for st in (self._stat(self._dwell_stat, gid),
                   self._stat(self._dwell_cls, cls)):
            if st.n < self.cfg.stat_min_n or \
                    st.z(dur, floor=max(1.0, 0.2 * st.mu)) < self.cfg.z_thresh:
                st.observe(dur)                        # gated
