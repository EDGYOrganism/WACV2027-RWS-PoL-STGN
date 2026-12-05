"""Fix 3 — centred, gain-controlled messages.

Two measured problems with the baseline message.

1. `circular_xcorr` returns non-negative coincidence counts. Every entry is
   >= 0, so the aggregated message is a purely excitatory current: it tells a
   node "you have neighbours", never "you have THESE neighbours". Two nodes
   whose spike trains are anti-correlated and two whose trains are unrelated
   send the same near-zero message, while any pair that merely fires a lot
   sends a large one. Subtracting the coincidence expected if the two trains
   were independent -- the product of their per-neuron rates -- turns the
   message into signed excess correlation, which is the quantity the
   mechanism is defined on.

2. Measured over Ped2 the aggregated message has 1.54x the L2 norm of the
   node's own encoder input and flips 30% of the LIF's output spikes. The
   rank-order identity code and the place code are being overwritten by the
   neighbourhood term rather than modulated by it. `msg_gain` rescales each
   node's aggregated message to a fixed fraction of the input it is added to.
"""

from __future__ import annotations

import torch

from stgn.graph import Edge, time_decay


def centred_xcorr(s_i: torch.Tensor, s_j: torch.Tensor) -> torch.Tensor:
    """Per-neuron circular cross-correlation minus the independence baseline.

    m[d, tau] = (1/T) sum_t s_i[d,t] s_j[d,(t+tau) mod T]
                - rate_i[d] * rate_j[d]

    Same [D, T] shape as the baseline, but signed and zero-mean over tau for
    a pair with no timing relationship.
    """
    T = s_i.shape[-1]
    cols = [(s_i * torch.roll(s_j, shifts=-tau, dims=-1)).sum(dim=-1)
            for tau in range(T)]
    raw = torch.stack(cols, dim=-1) / T
    baseline = (s_i.mean(dim=-1) * s_j.mean(dim=-1)).unsqueeze(-1)
    return raw - baseline


def aggregate_messages(edges: list[Edge], spikes: dict[int, torch.Tensor],
                       d_total: int, t_steps: int, lam: float,
                       centred: bool = True) -> dict[int, torch.Tensor]:
    """Mean of the decayed incident messages, node index -> [D, T].

    Signature matches `stgn.graph.aggregate_messages` so it can be dropped in.
    """
    kernel = centred_xcorr
    if not centred:
        from stgn.graph import circular_xcorr as kernel  # noqa: F811

    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    for e in edges:
        s_i, s_j = spikes[e.i], spikes[e.j]
        w = time_decay(e.dt, lam)
        for idx, m in ((e.i, w * kernel(s_i, s_j)),
                       (e.j, w * kernel(s_j, s_i))):
            if idx in sums:
                sums[idx] = sums[idx] + m
                counts[idx] += 1
            else:
                sums[idx] = m
                counts[idx] = 1
    return {idx: sums[idx] / counts[idx] for idx in sums}


def rescale(msg: torch.Tensor, x: torch.Tensor, gain: float) -> torch.Tensor:
    """Scale `msg` so ||msg|| = gain * ||x||. A message that is already
    quieter than the target is left alone -- the gain is a ceiling, not a
    floor, so a genuinely uninformative neighbourhood stays silent.
    """
    mn = msg.norm()
    target = gain * x.norm()
    if float(mn) <= float(target) or float(mn) < 1e-8:
        return msg
    return msg * (target / mn)
