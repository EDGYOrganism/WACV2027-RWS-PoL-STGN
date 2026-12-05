"""Stage 5 — Spiking Graph Attention (spec §7).

Design decisions (documented per spec):
  * W_h projects PER TIMESTEP (the faithful reading): W_h s_i -> [d_h, T].
    Attention logits are scored per timestep — a_h^T [Ws_i(t) ‖ Ws_j(t) ‖
    e_ij] — and MEANED over T to give the scalar e^h_ij, then + sync_ij.
  * sync_ij is the cosine similarity of the T-summed rate vectors.
  * Aggregation sum_j alpha_ij W_h s_j stays per-timestep [d_h, T] and is
    passed through a (stateless, per-frame) LIF head; heads are concatenated.
  * The residual skip is the node's own spike state s_i, projected by a
    learned W_res to the concat dimension (H*d_h != D in general), taken as
    a rate vector; LayerNorm is applied over the feature axis of the rate.
  * Isolated node (no neighbours): attention skipped, h_i = LayerNorm(
    W_res(rate(s_i))) — the node falls back to its own LIF state (§7).
  * Softmax over a single-element neighbourhood is exact (=1); empty
    neighbourhoods never reach the softmax. No NaNs (acceptance test 9).
"""

from __future__ import annotations

import torch
from torch import nn

from .config import STGNConfig
from .graph import EDGE_FEAT_DIM, Edge
from .memory import LIFMemoryCell


class SpikingGAT(nn.Module):
    def __init__(self, cfg: STGNConfig):
        super().__init__()
        self.cfg = cfg
        D, H, dh = cfg.d_total, cfg.gat_heads, cfg.gat_dim
        self.H, self.dh = H, dh
        self.out_dim = H * dh
        self.w = nn.ModuleList([nn.Linear(D, dh, bias=False) for _ in range(H)])
        self.a = nn.ParameterList([nn.Parameter(torch.randn(2 * dh + EDGE_FEAT_DIM) * 0.1)
                                   for _ in range(H)])
        # Per-head gate on the synchrony term, initialised to zero so the
        # layer starts equivalent to not using it and the weight is learned
        # from the predictive loss rather than fixed a priori. Added as a raw
        # scalar the term was both unscaled and unweighted: it spanned 0.016
        # within a neighbourhood against learned logits spanning 0.057, so it
        # could neither be ignored nor trusted.
        self.a_sync = nn.Parameter(torch.zeros(cfg.gat_heads))
        self.leaky = nn.LeakyReLU(0.2)
        # stateless LIF for the attention output (per-frame, v starts at 0)
        self.lif = LIFMemoryCell(dh, cfg, stateful=False)
        self.w_res = nn.Linear(D, self.out_dim, bias=False)
        self.norm = nn.LayerNorm(self.out_dim)

    @staticmethod
    def _sync(s_i: torch.Tensor, s_j: torch.Tensor) -> torch.Tensor:
        """Normalised spike coincidence between two [D, T] trains.

        Summing over T before comparing collapses each train
        to a rate vector and discards exactly the timing this term
        exists to read; it also leaves cosine similarity on non-negative rates,
        which measured 0.971 +/- 0.013 over SynPoL and so carried almost no
        information. Multiplying first counts spikes that coincide in the same
        timestep, which is the quantity the mechanism is defined on.
        """
        coinc = (s_i * s_j).sum()
        norm = (s_i.sum() * s_j.sum()).clamp(min=1e-8).sqrt()
        return coinc / norm

    def forward(self, spikes: list[torch.Tensor], edges: list[Edge]
                ) -> list[torch.Tensor]:
        """spikes: current-frame LIF outputs s_i [D, T] per node.
        Returns h_i in R^{H*d_h} per node.
        """
        n = len(spikes)
        neigh: list[list[tuple[int, torch.Tensor]]] = [[] for _ in range(n)]
        for e in edges:
            f = e.features()
            neigh[e.i].append((e.j, f))
            neigh[e.j].append((e.i, f))

        # per-head, per-timestep projections: proj[h][i] = [T, d_h]
        proj = [[self.w[h](s.transpose(0, 1)) for s in spikes]
                for h in range(self.H)]

        h_out: list[torch.Tensor] = []
        for i in range(n):
            res = self.w_res(spikes[i].mean(dim=-1))       # residual: own state
            if not neigh[i]:
                h_out.append(self.norm(res))               # isolated fallback
                continue

            heads = []
            for h in range(self.H):
                logits = []
                for j, ef in neigh[i]:
                    ef_t = ef.unsqueeze(0).expand(self.cfg.t_steps, -1)
                    cat = torch.cat([proj[h][i], proj[h][j], ef_t], dim=-1)
                    logits.append(self.leaky(cat @ self.a[h]).mean()
                                  * self.cfg.attn_temp)
                logits = torch.stack(logits)
                if self.cfg.use_sync and len(neigh[i]) > 1:
                    # Softmax is shift-invariant, so only how synchrony VARIES
                    # across a neighbourhood can change anything. Standardising
                    # puts that variation on the same scale as the logits;
                    # a single neighbour carries no variation and is skipped.
                    sy = torch.stack([self._sync(spikes[i], spikes[j])
                                      for j, _ in neigh[i]])
                    sy = (sy - sy.mean()) / (sy.std() + 1e-6)
                    logits = logits + self.a_sync[h] * sy
                alpha = torch.softmax(logits, dim=0)                # over N(i)
                agg = sum(a * proj[h][j] for a, (j, _) in zip(alpha, neigh[i]))
                s_h, _ = self.lif(agg.transpose(0, 1))              # [d_h, T]
                heads.append(s_h.mean(dim=-1))                      # rate
            h_i = self.norm(torch.cat(heads) + res)
            h_out.append(h_i)
        return h_out
