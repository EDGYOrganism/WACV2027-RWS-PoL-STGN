"""A SpikingGAT that exposes its attention output separately from the residual.

The baseline returns only `h_i = LayerNorm(concat(heads) + W_res rate(s_i))`.
The residual is the node's OWN spike state, so anything scored on `h` is
scored partly on the node's identity/place code and partly on its
neighbourhood, with no way to tell which. For a graph contribution to be
credible the two have to be separable:

    h        the full embedding, as before -- unchanged behaviour
    attn     concat(heads) alone: the aggregated, attention-weighted
             neighbour spikes and nothing else. Exactly zero for an isolated
             node, so a stream scored on it CANNOT be reading anything but
             the graph.

`attn` is what `h_stream_source="attn"` scores, and it is the honest version:
its ablation delta is necessarily attributable to message passing and
attention, because the quantity does not exist without neighbours.
"""

from __future__ import annotations

import torch

from stgn.attention import SpikingGAT
from stgn.graph import Edge


class SplitSpikingGAT(SpikingGAT):
    """Same computation as SpikingGAT; also records the attention-only part.

    After `forward`, `self.last_attn[i]` is the concatenated head output for
    node i (zeros of the same width when i had no neighbours).
    """

    def forward(self, spikes: list[torch.Tensor], edges: list[Edge]
                ) -> list[torch.Tensor]:
        n = len(spikes)
        neigh: list[list[tuple[int, torch.Tensor]]] = [[] for _ in range(n)]
        for e in edges:
            f = e.features()
            neigh[e.i].append((e.j, f))
            neigh[e.j].append((e.i, f))

        proj = [[self.w[h](s.transpose(0, 1)) for s in spikes]
                for h in range(self.H)]

        h_out: list[torch.Tensor] = []
        attn_out: list[torch.Tensor] = []
        for i in range(n):
            res = self.w_res(spikes[i].mean(dim=-1))
            if not neigh[i]:
                h_out.append(self.norm(res))
                attn_out.append(torch.zeros(self.out_dim))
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
                    sy = torch.stack([self._sync(spikes[i], spikes[j])
                                      for j, _ in neigh[i]])
                    sy = (sy - sy.mean()) / (sy.std() + 1e-6)
                    logits = logits + self.a_sync[h] * sy
                alpha = torch.softmax(logits, dim=0)
                agg = sum(a * proj[h][j] for a, (j, _) in zip(alpha, neigh[i]))
                s_h, _ = self.lif(agg.transpose(0, 1))
                heads.append(s_h.mean(dim=-1))
            cat_heads = torch.cat(heads)
            attn_out.append(cat_heads)
            h_out.append(self.norm(cat_heads + res))

        self.last_attn = attn_out
        return h_out
