"""Behavioural tests for history attention. No dataset required.

1. Attention separates entities: A is always seen at 09:00 and B at 17:00.
   A appearing at 17:00 is surprising under attention, not under uniform
   weights over the class history (where 17:00 is ordinary because of B).
2. Causality: scores never depend on later frames.
3. Score before update: within a clip, repeating an observation does not
   make it look normal; it only joins the history when the clip ends.
4. Fitting cannot resume once scoring has started, and fitted scales are frozen.
5. Inputs are inference fields only: no identity or label keys are read.
"""
import unittest
import numpy as np
from history_attention import HistoryAttention

rng = np.random.default_rng(0)
A, B = rng.normal(size=512), rng.normal(size=512)
DAY = 86400.
WEEK = 7*DAY          # fitting and test days share a weekday, isolating time of day


def node(base, x=.3, seed=0):
    e = base + .05*np.random.default_rng(seed).normal(size=512)
    return dict(cls='person', bbox=(100., 100., 150., 250.), emb=e, xy=(x, .5), velocity=(0., 0.))


def fit(model):
    """Two fitting clips a week apart, A at 09:00 and B at 17:00, six frames each."""
    for d in range(2):
        for k in range(6):
            model.step(d*WEEK + 9*3600 + 60*k, f'day{d}', [node(A, seed=100*d+k)], True)
            model.step(d*WEEK + 17*3600 + 60*k, f'day{d}', [node(B, seed=100*d+50+k)], True)


class HistoryAttentionTest(unittest.TestCase):
    def test_attention_separates_entities(self):
        att, uni = HistoryAttention(heads=('when',)), HistoryAttention(heads=('when',), uniform=True)
        fit(att)
        fit(uni)
        t = 2*WEEK + 17*3600
        self.assertGreater(att.step(t, 'day2', [node(A)], False), .5)
        self.assertLess(uni.step(t, 'day2', [node(A)], False), .1)

    def test_future_independence(self):
        frames = [(2*WEEK + 9*3600, 'day2', [node(A)]), (2*WEEK + 17*3600, 'day2', [node(A)]),
                  (3*WEEK + 13*3600, 'day3', [node(B)])]
        first, second = HistoryAttention(), HistoryAttention()
        fit(first)
        fit(second)
        a = [first.step(t, c, n, False) for t, c, n in frames]
        b = [second.step(t, c, n, False) for t, c, n in frames[:2]]
        self.assertEqual(a[:2], b)

    def test_score_before_update(self):
        model = HistoryAttention(heads=('when',))
        fit(model)
        within = [model.step(2*WEEK + 3*3600 + k, 'day2', [node(A, seed=900+k)], False) for k in range(5)]
        self.assertTrue(all(s > .5 for s in within), within)       # not absorbed within its own clip
        later = model.step(3*WEEK + 3*3600, 'day3', [node(A)], False)
        self.assertLess(later, within[0])                          # absorbed once the clip ended

    def test_fitting_is_closed_and_scales_frozen(self):
        model = HistoryAttention()
        fit(model)
        model.step(2*WEEK + 9*3600, 'day2', [node(A)], False)
        scales = {k: dict(v[1]) for k, v in model.active.items()}
        with self.assertRaises(ValueError):
            model.step(2*WEEK + 9*3600, 'day2', [node(A)], True)
        for k in range(20):
            model.step((3+k)*WEEK + 13*3600, f'd{k}', [node(B)], False)
        self.assertEqual(scales, {k: dict(v[1]) for k, v in model.active.items()})

    def test_inference_fields_only(self):
        model = HistoryAttention()
        for d in range(2):
            for k in range(6):
                n = node(A)
                self.assertNotIn('gid', n)
                self.assertNotIn('label', n)
                model.step(d*WEEK + 9*3600 + 60*k, f'day{d}', [n], True)
        self.assertGreaterEqual(model.step(2*WEEK + 9*3600, 'day2', [node(A)], False), 0.)


if __name__ == '__main__':
    unittest.main()
