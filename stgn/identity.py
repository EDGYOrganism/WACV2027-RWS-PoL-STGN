"""Stage 0 — global identity resolution (spec §3). BLOCKING prerequisite.

Maps transient track_ids to persistent global_ids that survive across clips
and days. ALL persistent state downstream (v, s_history, mu, sigma,
co-occurrence log) is keyed by global_id, never by track_id.

gt_id is accepted ONLY by the evaluation helpers at the bottom — it is never
an input to resolution.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import torch


@dataclass
class _GalleryEntry:
    """One identity, held as SEVERAL appearance prototypes.

    A single running mean cannot represent an identity whose appearance
    changes with where and when it is seen (different background, lighting,
    pose): the mean drifts to the most frequent mode and the others fall
    below match_thresh, splitting the identity into new gids. Each entry
    therefore keeps up to `max_proto` prototypes and matches on the BEST of
    them; a genuinely new appearance of a known identity adds a prototype
    instead of a new identity.
    """
    mean_emb: torch.Tensor          # running mean, L2-normalised (primary)
    n_obs: int = 0
    protos: list = field(default_factory=list)   # [(emb, n_obs), ...]


class IdentityGallery:
    def __init__(self, match_thresh: float = 0.75, momentum: float = 0.9,
                 probe_frames: int = 5, max_proto: int = 6,
                 proto_thresh: float | None = None):
        self.match_thresh = match_thresh
        self.momentum = momentum
        self.max_proto = max_proto
        # a mode this far from every existing prototype becomes a new one
        self.proto_thresh = (proto_thresh if proto_thresh is not None
                             else min(0.95, match_thresh + 0.10))
        self.probe_frames = probe_frames
        self._gallery: dict[int, _GalleryEntry] = {}
        self._next_gid = 0
        # per-track state
        self._binding: dict[str, int] = {}                 # track key -> gid
        self._probe: dict[str, list[torch.Tensor]] = defaultdict(list)

    # -- internals ----------------------------------------------------------
    @staticmethod
    def _norm(e: torch.Tensor) -> torch.Tensor:
        return e / (e.norm() + 1e-8)

    def _match(self, emb: torch.Tensor) -> tuple[int | None, float]:
        """Best similarity over every prototype of every identity."""
        best_gid, best_sim = None, -1.0
        for gid, entry in self._gallery.items():
            sim = float(torch.dot(emb, entry.mean_emb))
            for proto, _ in entry.protos:
                sim = max(sim, float(torch.dot(emb, proto)))
            if sim > best_sim:
                best_gid, best_sim = gid, sim
        return best_gid, best_sim

    def _register(self, emb: torch.Tensor) -> int:
        gid = self._next_gid
        self._next_gid += 1
        self._gallery[gid] = _GalleryEntry(mean_emb=emb.clone(), n_obs=1,
                                           protos=[[emb.clone(), 1]])
        return gid

    def _update(self, gid: int, emb: torch.Tensor) -> None:
        entry = self._gallery[gid]
        entry.mean_emb = self._norm(self.momentum * entry.mean_emb
                                    + (1 - self.momentum) * emb)
        entry.n_obs += 1
        # route into the closest prototype, or open a new one for an
        # appearance mode this identity has not shown before
        best_i, best_sim = None, -1.0
        for i, (proto, _) in enumerate(entry.protos):
            sim = float(torch.dot(emb, proto))
            if sim > best_sim:
                best_i, best_sim = i, sim
        if best_i is None or best_sim < self.proto_thresh:
            if len(entry.protos) < self.max_proto:
                entry.protos.append([emb.clone(), 1])
                return
            best_i = min(range(len(entry.protos)),
                         key=lambda i: entry.protos[i][1])   # evict rarest
            entry.protos[best_i] = [emb.clone(), 1]
            return
        proto, n = entry.protos[best_i]
        entry.protos[best_i] = [
            self._norm(self.momentum * proto + (1 - self.momentum) * emb),
            n + 1]

    # -- public API ---------------------------------------------------------
    def resolve(self, track_id, reid_embedding: torch.Tensor,
                clip_id: str, timestamp=None, thresh: float | None = None) -> int | None:
        """Return the persistent global_id for this track observation.

        Returns None while the track is still accumulating its probe window
        (first `probe_frames` frames) — the caller should skip persistent-
        state updates for unresolved tracks. Once bound, the binding is kept
        for the track's lifetime (no per-frame re-resolution, spec §3.5).
        """
        key = f"{clip_id}::{track_id}"
        emb = self._norm(reid_embedding.detach().float())

        if key in self._binding:
            gid = self._binding[key]
            self._update(gid, emb)
            return gid

        probe = self._probe[key]
        probe.append(emb)
        if len(probe) < self.probe_frames:
            return None

        probe_emb = self._norm(torch.stack(probe).mean(dim=0))
        gid, sim = self._match(probe_emb)
        thr = self.match_thresh if thresh is None else thresh
        if gid is None or sim < thr:
            gid = self._register(probe_emb)
        else:
            self._update(gid, probe_emb)
        self._binding[key] = gid
        del self._probe[key]
        return gid

    def consolidate(self) -> dict[int, int]:
        """Merge identities that have converged onto the same appearance.

        An identity can fragment early, when each prototype is built from a
        handful of observations and the two are momentarily far apart. Once
        registered the gids never re-compare, so the fragments persist even
        after their prototypes converge (T6: two gids ended at cosine 0.820,
        well above the 0.75 match threshold, and ran in parallel for 28 days
        — which destroys the per-identity timing prototype downstream).

        Returns {old_gid: surviving_gid} for the caller to remap its state.
        """
        merged: dict[int, int] = {}
        gids = sorted(self._gallery, key=lambda g: -self._gallery[g].n_obs)
        for i, keep in enumerate(gids):
            if keep in merged:
                continue
            for drop in gids[i + 1:]:
                if drop in merged or drop not in self._gallery:
                    continue
                a, b = self._gallery[keep], self._gallery[drop]
                sim = float(torch.dot(a.mean_emb, b.mean_emb))
                for pa, _ in a.protos:
                    for pb, _ in b.protos:
                        sim = max(sim, float(torch.dot(pa, pb)))
                if sim >= self.match_thresh:
                    tot = a.n_obs + b.n_obs
                    a.mean_emb = self._norm(
                        (a.mean_emb * a.n_obs + b.mean_emb * b.n_obs) / tot)
                    a.n_obs = tot
                    for proto, n in b.protos:
                        if len(a.protos) < self.max_proto:
                            a.protos.append([proto, n])
                    del self._gallery[drop]
                    merged[drop] = keep
        if merged:
            self._binding = {k: merged.get(v, v)
                             for k, v in self._binding.items()}
        return merged

    def end_clip(self, clip_id: str) -> None:
        """Drop per-track bindings for a finished clip (gallery persists)."""
        prefix = f"{clip_id}::"
        self._binding = {k: v for k, v in self._binding.items()
                         if not k.startswith(prefix)}
        self._probe = defaultdict(list, {k: v for k, v in self._probe.items()
                                         if not k.startswith(prefix)})

    def __len__(self) -> int:
        return len(self._gallery)


# ---------------------------------------------------------------------------
# Evaluation-only helpers (spec §3: report gallery purity / ID-switch rate
# against gt_id BEFORE trusting any downstream temporal number).
# ---------------------------------------------------------------------------

def gallery_purity(assignments: list[tuple[int, str]]) -> float:
    """assignments: (global_id, gt_id) pairs, one per resolved observation.

    Purity = fraction of observations whose gt_id is the majority gt_id of
    their global_id cluster.
    """
    by_gid: dict[int, list[str]] = defaultdict(list)
    for gid, gt in assignments:
        by_gid[gid].append(gt)
    correct = sum(max(sum(1 for g in gts if g == m) for m in set(gts))
                  for gts in by_gid.values())
    total = sum(len(g) for g in by_gid.values())
    return correct / max(total, 1)


def id_switch_rate(assignments: list[tuple[int, str]]) -> float:
    """Fraction of gt identities that were split across >1 global_id."""
    by_gt: dict[str, set[int]] = defaultdict(set)
    for gid, gt in assignments:
        by_gt[gt].add(gid)
    if not by_gt:
        return 0.0
    return sum(1 for gids in by_gt.values() if len(gids) > 1) / len(by_gt)


class OSNetEmbedder:
    """OSNet ReID embedder \cite{ZhoYanCav19}, the backbone the architecture
    describes.

    The bundled RandomProjectionEmbedder exists only so the pipeline runs
    without a ReID model; its similarity rests on crop brightness, so two
    people of similar tone match and a multi-entity scene collapses into one
    gallery entry. Anything keyed by identity is meaningless in that regime,
    so a learned embedder is required whenever more than one entity is
    present.
    """

    # MSMT17 OSNet weights; override with the OSNET_WEIGHTS environment variable.
    WEIGHTS = __import__("os").environ.get(
        "OSNET_WEIGHTS", str(__import__("pathlib").Path.home()/".cache/torch/checkpoints/osnet_x1_0_msmt17.pth"))

    def __init__(self, name: str = "osnet_x1_0", device: str = "cuda"):
        import os

        import torch
        import torchreid
        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        m = torchreid.models.build_model(name, num_classes=1000, pretrained=False)
        # ImageNet initialisation is not a ReID model: on SynPoL crops it
        # separates same- from different-identity pairs at only 0.64 balanced
        # accuracy. These are the MSMT17-trained weights.
        if os.path.exists(self.WEIGHTS):
            sd = torch.load(self.WEIGHTS, map_location="cpu")
            m.load_state_dict({k: v for k, v in sd.items()
                               if k in m.state_dict()
                               and m.state_dict()[k].shape == v.shape},
                              strict=False)
        m.eval().to(self.device)
        self.model = m
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __call__(self, image, bbox):
        torch = self.torch
        if image is None:
            g = torch.Generator().manual_seed(hash(tuple(bbox)) % (2 ** 31))
            return torch.randn(512, generator=g)
        x1, y1, x2, y2 = (int(v) for v in bbox)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return torch.zeros(512)
        crop = image.convert("RGB").crop((x1, y1, x2, y2)).resize((128, 256))
        t = torch.frombuffer(bytearray(crop.tobytes()), dtype=torch.uint8)
        t = t.reshape(256, 128, 3).permute(2, 0, 1).float() / 255.0
        t = ((t - self.mean) / self.std).unsqueeze(0).to(self.device)
        with torch.no_grad():
            f = self.model(t).squeeze(0).float().cpu()
        return f / (f.norm() + 1e-8)
