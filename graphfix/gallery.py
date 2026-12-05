"""Identity fixes. Measured causes, one fix each.

Diagnosis (graphfix/gallery_diag.py, OSNet, threshold 0.70):

    scen    gts  trks  impure  split%  merge%  same_md  diff_md
    Sp7       4     3       2  100.0%    0.0%    0.402    0.339   TRACKER
    ST17      2    52       0   41.5%   16.7%    0.790    0.621   MATCHER

Two independent failures needing opposite fixes.

G1  TIME-AWARE TRACK AGEING. `IoUTracker.max_misses` counts FRAMES, and the
    scenario clips are sampled about five minutes apart, so a track survives
    roughly fifty minutes of absence and can then capture a different person
    who happens to stand in the same place. That is Sp7: four people, three
    tracks, two of them impure. Expire on elapsed seconds instead.

G2  CO-PRESENCE EXCLUSION. Two detections in the SAME frame cannot be the
    same person. The gallery had no such constraint, so ST17's 16.7%
    different-identity-above-threshold rate turns directly into merges. This
    is a hard logical constraint, not a tuned one, and it costs nothing.

G3  BINDING RE-VERIFICATION. `resolve` binds a track to a gid on its probe
    window and then returns that gid for the track's lifetime without ever
    re-checking the embedding, so a tracker swap is permanent and the gallery
    cannot recover. Re-check periodically and re-resolve when the appearance
    stops matching.

G4  RATIO TEST. ST17's same/different similarity distributions overlap
    (medians 0.790 vs 0.621) and no single absolute threshold separates them:
    at 0.70 it splits 41.5% and merges 16.7% simultaneously. Requiring the
    best match to beat the runner-up by a margin uses the relative structure
    the absolute threshold throws away.
"""

from __future__ import annotations

from datetime import datetime

import torch

from stgn.data import Detection, IoUTracker, Track, _iou
from stgn.identity import IdentityGallery


class TimeAwareIoUTracker(IoUTracker):
    """G1. Ages tracks by elapsed time, and refuses to associate across a gap
    long enough that IoU carries no evidence.
    """

    def __init__(self, iou_thresh: float = 0.3, max_gap_secs: float = 120.0):
        super().__init__(iou_thresh=iou_thresh, max_misses=10 ** 9)
        self.max_gap_secs = max_gap_secs
        self._last_seen: dict[int, datetime] = {}
        self._now: datetime | None = None

    def reset(self):
        super().reset()
        self._last_seen.clear()
        self._now = None

    def update(self, detections: list[Detection], now: datetime | None = None):
        if now is not None:
            # drop tracks whose last sighting is older than the gap: IoU
            # against a box from an hour ago is not evidence of identity
            for tid in [t for t, ts in self._last_seen.items()
                        if (now - ts).total_seconds() > self.max_gap_secs]:
                self._tracks.pop(tid, None)
                self._last_seen.pop(tid, None)
            self._now = now
        assigned = super().update(detections)
        if now is not None:
            for tid, _, _ in assigned:
                self._last_seen[tid] = now
        return assigned


class RobustGallery(IdentityGallery):
    """G2 + G3 + G4 on top of the published matching rule."""

    def __init__(self, *a, exclusion: bool = True, ratio: float = 0.0,
                 reverify_every: int = 0, reverify_margin: float = 0.15,
                 **kw):
        super().__init__(*a, **kw)
        self.exclusion = exclusion
        self.ratio = ratio
        self.reverify_every = reverify_every
        self.reverify_margin = reverify_margin
        self._seen_count: dict[str, int] = {}

    # -- matching -----------------------------------------------------------
    def _match_excluding(self, emb: torch.Tensor, exclude: set):
        """Best and runner-up similarity over gids not excluded this frame."""
        best_gid, best, second = None, -1.0, -1.0
        for gid, entry in self._gallery.items():
            if gid in exclude:
                continue
            sim = float(torch.dot(emb, entry.mean_emb))
            for proto, _ in entry.protos:
                sim = max(sim, float(torch.dot(emb, proto)))
            if sim > best:
                best_gid, second, best = gid, best, sim
            elif sim > second:
                second = sim
        return best_gid, best, second

    def _sim_to(self, gid: int, emb: torch.Tensor) -> float:
        entry = self._gallery.get(gid)
        if entry is None:
            return -1.0
        sim = float(torch.dot(emb, entry.mean_emb))
        for proto, _ in entry.protos:
            sim = max(sim, float(torch.dot(emb, proto)))
        return sim

    # -- public -------------------------------------------------------------
    def resolve(self, track_id, reid_embedding: torch.Tensor, clip_id: str,
                timestamp=None, thresh: float | None = None,
                exclude: set | None = None) -> int | None:
        exclude = set(exclude or ())
        key = f"{clip_id}::{track_id}"
        emb = self._norm(reid_embedding.detach().float())
        thr = self.match_thresh if thresh is None else thresh

        if key in self._binding:
            gid = self._binding[key]
            n = self._seen_count.get(key, 0) + 1
            self._seen_count[key] = n
            # G3: the binding is a hypothesis, not a fact. Re-check it.
            if self.reverify_every and n % self.reverify_every == 0:
                if self._sim_to(gid, emb) < thr - self.reverify_margin:
                    del self._binding[key]          # appearance moved on
                    return self.resolve(track_id, reid_embedding, clip_id,
                                        timestamp, thresh, exclude)
            # G2: never return a gid already claimed in this frame
            if self.exclusion and gid in exclude:
                del self._binding[key]
                return self.resolve(track_id, reid_embedding, clip_id,
                                    timestamp, thresh, exclude)
            self._update(gid, emb)
            return gid

        probe = self._probe[key]
        probe.append(emb)
        if len(probe) < self.probe_frames:
            return None

        probe_emb = self._norm(torch.stack(probe).mean(dim=0))
        gid, sim, second = self._match_excluding(
            probe_emb, exclude if self.exclusion else set())
        ok = gid is not None and sim >= thr
        # G4: a match must also beat the runner-up by a margin, otherwise the
        # gallery is choosing between two equally plausible identities.
        if ok and self.ratio and second > 0 and sim < second + self.ratio:
            ok = False
        if not ok:
            gid = self._register(probe_emb)
        else:
            self._update(gid, probe_emb)
        self._binding[key] = gid
        self._seen_count[key] = 1
        del self._probe[key]
        return gid
