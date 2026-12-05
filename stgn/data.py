"""Data contract (spec §2) + a minimal multi-class tracker.

Frames arrive from the Unreal generator as a per-clip JSONL sidecar; each
line is one frame:

    {"frame_id": 0, "clip_id": "day03_cam1",
     "timestamp": "2026-03-02T08:15:00.120",     # REAL simulated wall clock
     "image_path": "frames/000000.png",          # optional
     "frame_size": [1920, 1080],
     "detections": [{"bbox": [x1,y1,x2,y2], "class": "person",
                     "score": 0.93, "gt_id": "P07"}, ...],
     "gt_anomaly": 0, "gt_anomaly_type": null}

`hour`, `day_of_week`, `day_of_month` are derived from `timestamp` — never
from frame_idx / fps. `gt_*` fields are evaluation-only and are never fed to
the model. Detections must include vehicles and objects, not just persons.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DETECTION_CLASSES = ("person", "vehicle", "object")


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]
    cls: str
    score: float
    gt_id: str | None = None

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Ground-contact proxy (§4.2) in pixels."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class Frame:
    frame_id: int
    clip_id: str
    timestamp: datetime
    frame_size: tuple[int, int]           # (W, H)
    detections: list[Detection]
    image_path: str | None = None
    gt_anomaly: int = 0
    gt_anomaly_type: str | None = None
    # "train" marks a frame that exists only to warm the online priors and
    # must not be scored. Real-world benchmarks ship an explicit normal-only
    # training split; folding it into the metric measures train-vs-test
    # rather than normal-vs-anomalous (Ped2: 0.706 all-frames, 0.450 test).
    split: str | None = None


def load_clip_jsonl(path: str | Path):
    """Yield Frame objects from a per-clip JSONL sidecar.

    Malformed lines raise ValueError naming the file and line number so a
    bad sidecar from the generator fails loudly instead of mid-pipeline.
    """
    with open(path) as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                yield Frame(
                    frame_id=int(d["frame_id"]),
                    clip_id=str(d["clip_id"]),
                    timestamp=datetime.fromisoformat(d["timestamp"]),
                    frame_size=tuple(d.get("frame_size", (1920, 1080))),
                    detections=[Detection(bbox=tuple(x["bbox"]),
                                          cls=x["class"],
                                          score=float(x.get("score", 1.0)),
                                          gt_id=x.get("gt_id"))
                                for x in d.get("detections", [])],
                    image_path=d.get("image_path"),
                    gt_anomaly=int(d.get("gt_anomaly", 0)),
                    gt_anomaly_type=d.get("gt_anomaly_type"),
                    split=d.get("split"),
                )
            except (KeyError, ValueError, TypeError) as err:
                raise ValueError(
                    f"{path}:{lineno}: bad frame record ({err!r}); required "
                    f"fields: frame_id, clip_id, ISO timestamp, detections "
                    f"with bbox+class") from err


# ---------------------------------------------------------------------------
# Minimal IoU tracker with smoothed velocity (feeds §4.4)
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(ua, 1e-8)


@dataclass
class Track:
    track_id: int
    cls: str
    bbox: tuple
    positions: list = field(default_factory=list)   # bottom-centres, px
    misses: int = 0

    def velocity_px(self, window: int = 5) -> tuple[float, float]:
        """Velocity smoothed over the last `window` frames (px/frame)."""
        pts = self.positions[-(window + 1):]
        if len(pts) < 2:
            return (0.0, 0.0)
        steps = len(pts) - 1
        return ((pts[-1][0] - pts[0][0]) / steps,
                (pts[-1][1] - pts[0][1]) / steps)


class IoUTracker:
    def __init__(self, iou_thresh: float = 0.3, max_misses: int = 10):
        self.iou_thresh = iou_thresh
        self.max_misses = max_misses
        self._tracks: dict[int, Track] = {}
        self._next_id = 0

    def reset(self):
        """Call between clips — track ids are transient by design."""
        self._tracks.clear()

    def update(self, detections: list[Detection]) -> list[tuple[int, Detection, Track]]:
        """Greedy IoU matching within class. Returns
        [(track_id, detection, track)] for the current frame."""
        assigned: list[tuple[int, Detection, Track]] = []
        used_tracks: set[int] = set()
        cands = sorted(
            ((_iou(t.bbox, d.bbox), tid, di)
             for tid, t in self._tracks.items()
             for di, d in enumerate(detections) if d.cls == t.cls),
            reverse=True)
        used_dets: set[int] = set()
        for iou, tid, di in cands:
            if iou < self.iou_thresh or tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            t = self._tracks[tid]
            d = detections[di]
            t.bbox = d.bbox
            t.positions.append(d.bottom_center)
            t.misses = 0
            assigned.append((tid, d, t))
        for di, d in enumerate(detections):
            if di in used_dets:
                continue
            t = Track(track_id=self._next_id, cls=d.cls, bbox=d.bbox,
                      positions=[d.bottom_center])
            self._tracks[self._next_id] = t
            assigned.append((self._next_id, d, t))
            self._next_id += 1
        # age out tracks that got no detection this frame
        current = {a[0] for a in assigned}
        for tid, t in list(self._tracks.items()):
            if tid not in current:
                t.misses += 1
                if t.misses > self.max_misses:
                    del self._tracks[tid]
        return assigned
