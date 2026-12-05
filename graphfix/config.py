"""Config for the graph-repair experiments.

Extends STGNConfig with flags for each of the three fixes, all defaulting to
OFF so `GraphFixConfig()` reproduces the baseline exactly and every row of the
ablation grid differs from the baseline in one named way.
"""

from __future__ import annotations

from dataclasses import dataclass

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stgn.config import STGNConfig


@dataclass
class GraphFixConfig(STGNConfig):
    # ---- Fix 1: uncap the predictive stream -------------------------------
    # Baseline maps L_pred through a raw sigmoid. L_pred is a small MSE, so
    # sigmoid(L_pred) lives in [0.500, 0.555] and, at weight (1 - beta) = 0.1,
    # the entire graph pathway can move a frame score by at most 0.0055
    # (measured max over Ped2: 0.0015). Scoring the prediction error against
    # its own running distribution instead restores the full [0, 1] range.
    pred_z_stream: bool = False
    pred_z_key: str = "cls"      # cls | gid — what the error prior is keyed on
    pred_z_alpha: float = 0.02
    pred_z_thresh: float = 2.5
    pred_z_warmup: int = 50
    pred_z_sigma_floor: float = 1e-4

    # ---- Fix 2: graph-context novelty stream ------------------------------
    # The graph's only route to the score was a self-supervised forecast.
    # This gives the neighbourhood itself a scored stream: an 8-d description
    # of a node's graph context, z-scored against the running prior for its
    # class, fused by noisy-or exactly like the scene and sync streams.
    ctx_stream: bool = False
    ctx_key: str = "cls"         # cls | gid
    ctx_weight: float = 0.6
    ctx_alpha: float = 0.02
    ctx_thresh: float = 2.5
    ctx_warmup: int = 50
    ctx_sigma_floor: float = 0.05

    # ---- Dwell duration ----------------------------------------------------
    # The architecture has no elapsed-presence term. ST19's anomaly is a visit
    # that runs 5 h where the routine is 2 h, and on the frames where that is
    # fully observable the model scores AUROC 0.5003 -- chance -- because
    # PhaseMemory reads instantaneous hour-of-day and the anomalous hours are
    # ordinary on other days. See graphfix/dwell.py.
    dwell_stream: bool = False
    dwell_key: str = "companions"   # companions | gid
    dwell_weight: float = 0.6
    dwell_alpha: float = 0.15       # few visits per identity: learn fast
    dwell_thresh: float = 2.0
    dwell_min_visits: int = 3
    dwell_gap_secs: float = 1800.0  # gap that separates two visits
    dwell_sigma_floor: float = 0.15  # log-space, matches gap_sigma_floor
    dwell_companion_bucket: int = 1  # group sizes are small; no bucketing

    # ---- Identity fixes (see graphfix/gallery.py for the measurements) -----
    # Oracle identity is worth +0.23 on ST10 and +0.25 on ST13, so identity
    # resolution -- not the graph -- is what limits this architecture.
    robust_gallery: bool = False
    gal_exclusion: bool = True       # G2: co-present tracks are not the same
    gal_ratio: float = 0.0           # G4: best must beat runner-up by this
    gal_reverify_every: int = 0      # G3: re-check a binding every N frames
    gal_reverify_margin: float = 0.15
    time_aware_tracker: bool = False  # G1: expire tracks on elapsed seconds
    track_max_gap_secs: float = 120.0

    # ---- Oracle identity (diagnostic arm, NOT a model) ---------------------
    # Replaces the gallery with ground-truth identity. Not a proposal -- a
    # measurement. `tools/baselines.py` keys its HourKDE on `gt_id`, so the
    # histogram baseline runs with perfect identity while STGN must earn it;
    # any scenario where the gallery fragments or merges is scored against an
    # oracle. This arm makes the comparison like-for-like and splits each
    # scenario's deficit into "identity resolution" and "everything else".
    oracle_identity: bool = False

    # ---- Fix 4: score the graph's OWN representation -----------------------
    # The fix that makes the neural graph a contribution rather than a
    # decoration. The GAT embedding reaches the score only through a
    # saturating predictive loss; here it gets a novelty stream of its own,
    # z-scored against a per-key running prior exactly like the phase memory.
    #
    # source="attn" scores concat(heads) -- the attention-weighted neighbour
    # aggregation ALONE, which is identically zero for a node with no
    # neighbours. A delta measured on it is therefore attributable to message
    # passing and attention by construction, with no residual leakage.
    # source="h" scores the full embedding (attention + own-state residual),
    # which is stronger but confounded; "attn" is the honest default.
    h_stream: bool = False
    h_stream_source: str = "attn"   # attn | h
    h_key: str = "cls"              # cls | gid
    h_weight: float = 0.6
    h_alpha: float = 0.02
    h_thresh: float = 2.5
    h_warmup: int = 50
    h_sigma_floor: float = 0.02
    # Deadband. Without it the stream scores min(z / (2*thresh), 1), which
    # maps a perfectly ordinary node to a nonzero score: measured on ST17 the
    # normal population sits at z = 0.97 and scores 0.19, so 77% of all node
    # observations fire and the noisy-or lifts every node in the frame
    # uniformly -- destroying the ordering the z-score actually found (mean z
    # is 2.09 on anomalous nodes against 0.97 on normal ones, a real +1.12
    # separation). Scoring zero below z0 keeps normal nodes silent so that
    # separation survives into the frame score.
    h_z0: float = 1.25

    # ---- Fix 3: centred, gain-controlled messages -------------------------
    # circular_xcorr returns non-negative coincidence counts, so the message
    # is a purely excitatory "you have neighbours" bias carrying no
    # information about WHICH neighbours. Measured on Ped2 it is also 1.54x
    # the L2 norm of the node's own encoder input and flips 30% of its
    # spikes -- it overwrites the identity/place code it is meant to modulate.
    # Centring subtracts the coincidence expected if the two trains were
    # independent, so the message becomes signed excess correlation; the gain
    # rescales it to a fraction of the input it is added to.
    centred_messages: bool = False
    msg_gain: float = 0.3        # ceiling on ||msg|| / ||x||
    msg_normalise: bool = False  # independent of centring, so the grid can
                                 # attribute the gain control on its own
