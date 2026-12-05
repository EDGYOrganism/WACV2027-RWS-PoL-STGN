"""Shared metric helpers for the graph-repair experiments."""

from __future__ import annotations


def auroc(scores: list[float], labels: list[int]) -> float:
    """Rank-based AUROC with average ranks for ties.

    Ties matter here: several rows in the grid pin large blocks of frames at
    exactly the same score, and a naive threshold sweep reads that as
    discrimination it does not have.
    """
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r_pos = sum(r for r, (_, l) in zip(ranks, pairs) if l)
    return (r_pos - pos * (pos + 1) / 2.0) / (pos * neg)
