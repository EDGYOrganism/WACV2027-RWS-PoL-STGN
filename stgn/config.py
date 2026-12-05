"""Central configuration for the Spiking Temporal Graph Network.

All hyperparameters from spec §13, plus the fixed, documented neuron-axis
layout (spec §4.5). Every module that touches the composite spike tensor
indexes into LAYERS — never hardcode offsets elsewhere.
"""

from dataclasses import dataclass, field


@dataclass
class STGNConfig:
    # --- population sizes (§13) ---
    n_reid: int = 128          # rank-order identity neurons
    k_loc: int = 64            # 8x8 place-cell grid
    loc_grid: int = 8
    k_hour: int = 32
    k_dow: int = 16
    k_dom: int = 16
    k_speed: int = 8
    k_head: int = 8
    t_steps: int = 8           # simulation timesteps per frame

    # --- encoders ---
    kappa: float = 4.0         # von Mises concentration (dow/dom populations)
    kappa_hour: float = 12.0   # sharper hour tuning: separates routine modes
                               # ~2h apart (kappa=4 smears them together)
    kappa_head: float = 4.0    # von Mises concentration (heading)
    sigma_loc_mult: float = 1.5  # sigma_loc = mult * grid spacing (§4.2)
    v_max: float = 0.05        # max speed, frame-diagonal-normalised units / frame
    speed_eps: float = 0.002   # below this, heading is gated to ~0 rate (§4.4)
    vel_smooth_window: int = 5 # frames of velocity smoothing (§4.4)

    # --- LIF memory (§5.1) ---
    lif_thresh: float = 0.5
    lif_tau: float = 2.0
    frame_decay: float = 0.97

    # --- phase memory (§5.2) ---
    ema_alpha: float = 0.05
    sigma_init: float = 0.1
    sigma_floor: float = 0.05  # per-neuron floor in the diagonal-Mahalanobis z
    warmup_n: int = 20
    z_thresh: float = 2.5
    place_phase: bool = True   # parallel (mu_loc, sigma_loc) memory over location pop

    # --- message passing (§6) ---
    lambda_decay: float = 1e-3   # time-decay kernel, per second
    proximity_px: float = 120.0

    # --- spiking GAT (§7) ---
    gat_heads: int = 4
    gat_dim: int = 64

    # --- readout / training (§8, §9) ---
    # Weight on the phase stream. The predictive stream's sigmoid(L_pred)
    # measured in [0.500, 0.555] on every frame of every scenario -- it is
    # near-constant, so an even split diluted the stream that carries the
    # signal. 0.9 rather than 1.0: T4 and T6 lose ~0.1 AUROC without it.
    beta: float = 0.9
    mlp_hidden: int = 128
    # Forecasting only the next hour-population code is near-deterministic at
    # this sampling rate (sigmoid(L_pred) measured in [0.500, 0.555] on every
    # frame), so it gives almost no gradient and leaves the attention layer
    # effectively untrained. Forecasting the entity's next position as well
    # restores a signal with real headroom.
    pred_pos_weight: float = 1.0
    lr: float = 1e-3

    # --- identity gallery (§3) ---
    # Calibrated per class, since embedding statistics differ sharply between
    # them: with MSMT17-trained OSNet, two views of one vehicle score 0.954
    # against 0.599 for two different vehicles, while for people the same
    # figures are 0.558 and 0.377. A single threshold either merges vehicles
    # or splits people. Balanced-accuracy optima are 0.78 and 0.70.
    gallery_match_thresh: float = 0.70
    gallery_match_thresh_cls: dict = field(
        default_factory=lambda: {"vehicle": 0.78, "object": 0.78})
    gallery_momentum: float = 0.9
    gallery_probe_frames: int = 5   # average embedding over first k frames

    reid_dim: int = 512        # dimensionality of the raw ReID embedding

    # --- data ---
    det_min_score: float = 0.0   # drop detections below this before tracking

    # --- scene-level priors (scenario coverage beyond §10) ---
    scene_enabled: bool = True
    scene_warmup: int = 300      # frames before relation/pair novelty fires
    # How much a firing scene rule may raise a node's score, combined with the
    # phase/predictive score as a noisy-or rather than a hard max. At 1.0 this
    # is the old max(): any rule that fires overwrites the joint score, so a
    # rule irrelevant to the scenario outvotes a stream that is decisive for it
    # (ST17 scores 0.983 on the phase stream alone but 0.419 fused).
    scene_weight: float = 0.6
    # Spike synchrony is off by default. It was specified as an additive bias
    # on the attention logits and later given its own scoring stream, and
    # neither changes any result: attention finds a neighbourhood on a
    # minority of visible frames and never in a temporal scenario, and the
    # learned per-head gate trains to ~0.005. Both paths are retained behind
    # this flag so the ablation can be reproduced.
    use_sync: bool = False       # spike-synchrony term in the attention logits
    # --- spike-synchrony readout stream (§7.1) ---
    # OFF by default: measured over the 13 scenarios that contain any edge, the
    # stream scores 0.567 AUROC alone (near chance) and fusing it costs 0.0025
    # on visible frames / 0.0212 on pair frames. It is kept because it is the
    # only formulation that CAN register -- see the note on the cap below --
    # and because the negative result is now a measurement rather than an
    # artefact. Enable with --cfg=sync_stream=1 to reproduce.
    sync_stream: bool = False
    # As an attention logit alone the term is architecturally capped: it can
    # only reach the score through sigmoid(L_pred), which spans [0.500, 0.555]
    # and is weighted (1 - beta) = 0.1, so its maximum possible effect on any
    # frame is 0.1 * 0.055 = 0.0055 (measured max |dA| over 76072 frames:
    # 0.0064). No formulation of the term can register through that. It gets
    # its own weighted path here instead.
    sync_weight: float = 0.6     # noisy-or weight, matching scene_weight
    sync_min_n: int = 12         # class-pair observations before it can score
    sync_z_thresh: float = 2.0
    sync_sigma_floor: float = 0.02
    sync_slice: str = "full"     # neuron block to correlate: full|reid|loc|motion
    sync_crowd: bool = True      # also score a node's MEAN incident coincidence
    sync_sharp: bool = True      # also score correlogram peakedness (rate-invariant)
    # Attention logits are averaged over the T timesteps of a spike train,
    # which divides their spread by T and leaves the softmax nearly uniform
    # (measured spread 0.055 within a neighbourhood, so weights differ by
    # about 1%). Scaling by T restores the magnitude a sum would have given.
    attn_temp: float = 8.0
    occ_min_obs: int = 200       # per (class, hour-bin) obs before place prior
    occ_rare: int = 3            # occupancy counts below this are still rare
    # A rare cell fires instead of learning, so it can never become common.
    # Intended so a repeated anomaly is not absorbed, but in a crowded scene
    # every cell is rare at first and the prior saturates. When True the
    # counter always accumulates and only the firing is gated.
    occ_always_learn: bool = False
    # Flag a class that is novel FOR A WELL-OBSERVED PLACE, rather than only a
    # cell that is rare for an already-common class. Off by default: it lifts
    # the presence-confounded SynPoL scenarios for the wrong reason. It is
    # the mechanism the real-world benchmarks need, where the anomaly is a
    # non-pedestrian entity in a pedestrian place.
    occ_cross_class: bool = False
    occ_cell_min_obs: int = 50   # observations of the CELL (any class) first
    # How the ~15 scene rules combine into one per-node score. "max" saturates:
    # on Ped2 it pins every test frame at exactly 1.0. "noisy_or" preserves
    # ordering between one rule firing and several.
    scene_agg: str = "max"       # max | noisy_or
    flow_min_obs: int = 50       # obs before a (class, cell) flow prior fires
    flow_conc_min: float = 0.6   # min circular concentration for a valid flow
    near_px: float = 80.0        # "within touching distance" (Sp5, Sp7)
    on_top_overlap: float = 0.5  # horizontal-overlap fraction for on-top(a,b)
    region_radius: float = 0.15  # normalised radius defining a dwell region
    stat_alpha: float = 0.1      # EMA rate for all scalar scene statistics
    stat_min_n: int = 8          # obs before a scalar statistic can score
    gap_min_n: int = 3           # visits before inter-arrival stats can score
    slow_frac: float = 0.4       # slow-walk = speed below this frac of mean
    slow_frames: int = 20        # sustained frames before slow-walk flags
    abandon_secs: float = 30.0   # object with no person nearby this long
    block_secs: float = 20.0     # stationary this long in a busy cell = block
    visit_gap_secs: float = 300.0  # min new-visit gap; scaled up to ~6x the
                                   # observed frame spacing for sparse clips
    gap_sigma_floor: float = 0.15  # sigma floor for log-space gap stats
    absence_k: float = 3.0       # flag absence at mu + k*sigma of the gap
    tailgate_frac: float = 0.2   # entry gap below this frac of mean gap
    partner_min_count: int = 10  # co-occurrences that define a partner (ST1)
    partner_window_secs: float = 180.0
    overnight_frames: int = 10   # clip-start window for ST13 checks
    pair_min_visits: int = 2     # visits before a gid counts as "known" (ST6)
    # Ablation: the two rules that read the persistent co-occurrence memory
    # carried on graph edges -- pair novelty (ST6/ST9/ST17) and the habitual-
    # partner check (ST1). Set False to score the model without any relational
    # memory, isolating what the graph layer contributes.
    cooc_rules: bool = True
    # Close each clip: reset the tracker and fold identity fragments together
    # at the boundary. This is what §3 describes, but the evaluator never
    # called end_clip(), so consolidation was inert and several scenarios were
    # scored partly on fragmentation: an identity split across two gids reads
    # as an unfamiliar entity, which correlates with the anomaly by accident.
    # ST10 is the clear case -- its anomalous frames sat at phase z = 5.91,
    # saturated, because the subject matched a gid belonging to someone else;
    # consolidated, its own history scores it at 0.56.
    # Set False to disable consolidation (res_off/ is that arm).
    close_clips: bool = True

    seed: int = 0

    @property
    def k_motion(self) -> int:
        return self.k_speed + self.k_head

    @property
    def k_time(self) -> int:
        return self.k_hour + self.k_dow + self.k_dom

    @property
    def d_total(self) -> int:
        return self.n_reid + self.k_loc + self.k_time + self.k_motion

    @property
    def layers(self) -> dict:
        """Named slices into the composite neuron axis (spec §4.5).

        Fixed order: reid | loc | hour | dow | dom | motion(speed|head).
        """
        o = 0
        out = {}
        for name, k in [
            ("reid", self.n_reid),
            ("loc", self.k_loc),
            ("hour", self.k_hour),
            ("dow", self.k_dow),
            ("dom", self.k_dom),
            ("motion", self.k_motion),
        ]:
            out[name] = (o, o + k)
            o += k
        return out


DEFAULT = STGNConfig()

# Module-level constant per spec §4.5 — visualiser, phase memory and
# readouts all index into these named slices.
LAYERS = DEFAULT.layers
