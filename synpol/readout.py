"""Deployable causal readout adapter: accepts inference fields only."""
import math
from interaction import InteractionSurvival
from kernel_graph import GraphFeatures, KernelMemory
from robust_memory import BlockCalibratedMemory
from spatial_memory import SpatialMemory
from history_attention import HistoryAttention
import spatial_core

class ScenarioGraphReadout:
    """Calibrate on a declared prefix, then freeze reference memories.

    Input nodes require cls, xy, velocity, bbox, emb, and gid (predicted
    identity). No labels, filenames, scenario identifiers, or GT identities
    are inputs.

    Streams: baseline A, node reference memory N, duration residual G,
    spatial neighbourhood memory S and temporal attention H. `published` is
    the fusion without H, `full`
    adds H, and `full_uniform` adds the matched control that replaces
    attention by uniform weights over the class history:

        full = 1 - (1-A)(1-w Ntilde)(1-w G)(1-w S)(1-w H),  Ntilde = 1-exp(-N/0.05)
    """
    def __init__(self, seed=0, weight=.6, robust_scale=True, controls=True):
        self.weight = weight
        self.graph = InteractionSurvival('edge_age_supported')
        self.features = GraphFeatures('node', seed)
        self.robust_scale = robust_scale
        self.node_memory = BlockCalibratedMemory() if robust_scale else KernelMemory()
        self.calibration = []
        self.calibration_layout = []
        self.frozen = False
        self.spatial = SpatialMemory()
        self.spatial_own = SpatialMemory('appearance') if controls else None
        self.spatial_count = SpatialMemory('count') if controls else None
        self.history = HistoryAttention()
        # Matched controls (uniform history, reduced spatial memories) are only
        # needed for the ablation table; they never enter `full`.
        self.controls = controls
        self.history_uniform = HistoryAttention(uniform=True) if controls else None

    def step(self, timestamp, clip, nodes, edges, baseline, calibrating=False):
        if calibrating and self.frozen:
            raise ValueError('Cannot resume calibration after evaluation starts')
        observations = self.features.step(timestamp, clip, nodes, edges)
        if calibrating:
            self.calibration.extend(observations)
            self.calibration_layout.append((clip, len(observations)))
        elif not self.frozen:
            if self.robust_scale:
                clips = list(dict.fromkeys(c for c, _ in self.calibration_layout))
                groups = []
                for i, (c, count) in enumerate(self.calibration_layout):
                    group = clips.index(c) if len(clips) > 1 else min(4, 5*i//len(self.calibration_layout))
                    groups.extend([group]*count)
                self.node_memory.fit(self.calibration, groups)
            else:
                self.node_memory.fit(self.calibration)
            self.calibration.clear()
            self.calibration_layout.clear()
            self.frozen = True
        graph_scores, _ = self.graph.step(timestamp, clip, nodes, edges, calibrating)
        graph = max(graph_scores, default=0.) if not calibrating else 0.
        node = max(self.node_memory.score_many(observations), default=0.) if self.frozen else 0.
        with_graph = 1-(1-baseline)*(1-self.weight*graph)
        node_augmented = 1-(1-baseline)*(1-self.weight*node)
        hybrid = 1-(1-node_augmented)*(1-self.weight*graph)
        cleaned = spatial_core.clean(nodes)
        spatial = self.spatial.step(cleaned, calibrating)

        history = self.history.step(timestamp, clip, cleaned, calibrating)
        w = self.weight
        memories = (1-baseline)*(1-w*(1-math.exp(-max(node, 0)/.05)))*(1-w*graph)
        published = 1-memories*(1-w*spatial)
        out = dict(baseline=float(baseline), graph=float(graph), node_novelty=float(node),
                   with_graph=float(with_graph), node_augmented=float(node_augmented), hybrid=float(hybrid),
                   spatial=float(spatial), history=float(history),
                   published=float(published), full=float(1-(1-published)*(1-w*history)))
        if self.controls:
            history_uniform = self.history_uniform.step(timestamp, clip, cleaned, calibrating)
            spatial_own = self.spatial_own.step(cleaned, calibrating)
            spatial_count = self.spatial_count.step(cleaned, calibrating)
            out.update(history_uniform=float(history_uniform), spatial_own=float(spatial_own),
                       spatial_count=float(spatial_count),
                       full_uniform=float(1-(1-published)*(1-w*history_uniform)),
                       full_own_features=float(1-memories*(1-w*spatial_own)*(1-w*history)),
                       full_neighbour_count=float(1-memories*(1-w*spatial_count)*(1-w*history)))
        return out
