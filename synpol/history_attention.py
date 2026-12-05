"""Temporal attention (file name kept for compatibility): when, where, how and with whom
an entity is usually seen.

For each current object q, attention over the stored observations m of the
same class,

    w_qm = softmax_m( beta * cos(a_q, a_m) ),      beta = 20,

retrieves the entity's own history by re-identification appearance a. Four
heads read that history as conditional densities of the current attribute:

    when   sum_m w_qm VM(theta_q; theta_m, kappa=58) [lam 1(dow_q = dow_m) + (1-lam)/7]
           lam = min(0.8, distinct days in memory / 14)
    where  sum_m w_qm N(x_q; x_m, 0.05^2 I)            normalised position
    how    sum_m w_qm N(v_q; v_m, sigma_v^2 I)         sigma_v: fitting std of the class
    whom   sum_m w_qm K(c_q, c_m)                      neighbour message: mean unit
           appearance of neighbours (box gap <= 120 px); K = exp(20 (cos - 1)) when
           both have neighbours, 1 when both are alone, 0 otherwise

Each head's -log p is mapped to [0, 1) with a scale fitted on the fitting
prefix only (leave-block-out: fitting clips, or five chronological blocks of
a single-clip prefix), and an object scores the maximum over heads; a frame
scores its maximum object. With `uniform=True` every stored observation gets
weight 1/M (class-level history, no attention): the matched control.

Protocol. The memory starts as the fitting observations. Every later frame
(calibration and test) is scored before any update, and a clip's
observations join the memory only when the clip ends, so a visit is judged
against earlier clips and never against itself. The fitted scales never
change. No labels, identities or scenario names are read.
"""
import math
import numpy as np

BETA, KAPPA, SIG_XY, BETA_C, EDGE_PX = 20., 58., .05, 20., 120.
HEADS = ('when', 'where', 'how', 'whom')


def _edges(boxes):
    out = []
    for i in range(len(boxes)):
        for j in range(i+1, len(boxes)):
            a, b = boxes[i], boxes[j]
            gap = np.maximum(0, np.maximum(a[:2]-b[2:], b[:2]-a[2:]))
            if np.linalg.norm(gap) <= EDGE_PX:
                out.append((i, j))
    return out


class HistoryAttention:
    FIELDS = ('emb', 'theta', 'day', 'dow', 'xy', 'vel', 'ctx', 'alone')

    def __init__(self, heads=HEADS, uniform=False, beta=BETA):
        self.heads, self.uniform, self.beta = tuple(heads), uniform, beta
        self.store = {}           # class -> {field: list}; fitting, then committed history
        self.fit_meta = {}        # class -> (clip, fitting-frame index) per fitting observation
        self.fit_frames, self.fit_clips = 0, []
        self.pending = {}
        self.current_clip = None
        self.frozen = False
        self.active = {}          # class -> (sigma_v, {head: (q95, scale)})

    # -- per-frame observation features ------------------------------------------
    def _observe(self, ts, nodes):
        boxes = [np.asarray(n['bbox'], float) for n in nodes]
        emb = [np.asarray(n['emb'], np.float32) for n in nodes]
        emb = [e/max(np.linalg.norm(e), 1e-8) for e in emb]
        acc = [np.zeros(512, np.float32) for _ in nodes]
        deg = [0]*len(nodes)
        for i, j in _edges(boxes):
            acc[i] += emb[j]
            acc[j] += emb[i]
            deg[i] += 1
            deg[j] += 1
        day = math.floor(ts/86400)
        out = []
        for k, n in enumerate(nodes):
            norm = np.linalg.norm(acc[k])
            out.append((n['cls'], dict(
                emb=emb[k], theta=2*np.pi*(ts % 86400)/86400, day=day, dow=(day+3) % 7,
                xy=np.asarray(n['xy'], np.float32), vel=np.asarray(n['velocity'], np.float32),
                ctx=acc[k]/norm if norm > 0 else np.zeros(512, np.float32), alone=deg[k] == 0)))
        return out

    @staticmethod
    def _append(bank, obs):
        for k, v in obs.items():
            bank.setdefault(k, []).append(v)

    # -- conditional densities ---------------------------------------------------
    def _nll(self, Q, M, sig_v):
        emb_q, emb_m = np.asarray(Q['emb']), np.asarray(M['emb'])
        if self.uniform:
            w = np.full((len(emb_q), len(emb_m)), 1./len(emb_m))
        else:
            lg = self.beta*(emb_q@emb_m.T)
            lg -= lg.max(1, keepdims=True)
            w = np.exp(lg)
            w /= w.sum(1, keepdims=True)
        out = {}
        if 'when' in self.heads:
            tq, tm = np.asarray(Q['theta'])[:, None], np.asarray(M['theta'])[None, :]
            lam = min(.8, len(np.unique(M['day']))/14)
            k = np.exp(KAPPA*(np.cos(tq-tm)-1)) * \
                (lam*(np.asarray(Q['dow'])[:, None] == np.asarray(M['dow'])[None, :])+(1-lam)/7)
            out['when'] = -np.log((w*k).sum(1)+1e-6)
        if 'where' in self.heads:
            d2 = ((np.asarray(Q['xy'])[:, None, :]-np.asarray(M['xy'])[None, :, :])**2).sum(-1)
            out['where'] = -np.log((w*np.exp(-d2/(2*SIG_XY**2))).sum(1)+1e-6)
        if 'how' in self.heads:
            d2 = (((np.asarray(Q['vel'])[:, None, :]-np.asarray(M['vel'])[None, :, :])/sig_v)**2).sum(-1)
            out['how'] = -np.log((w*np.exp(-d2/2)).sum(1)+1e-6)
        if 'whom' in self.heads:
            aq, am = np.asarray(Q['alone']), np.asarray(M['alone'])
            both = (~aq[:, None]) & (~am[None, :])
            k = np.where(both, np.exp(BETA_C*(np.asarray(Q['ctx'])@np.asarray(M['ctx']).T-1)), 0.)
            k = np.where(aq[:, None] & am[None, :], 1., k)
            out['whom'] = -np.log((w*k).sum(1)+1e-3)
        return out

    @staticmethod
    def _take(bank, idx):
        return {k: [v[i] for i in idx] for k, v in bank.items()}

    # -- fitting -> frozen scales -----------------------------------------------
    def _freeze(self):
        multi = len(self.fit_clips) > 1
        for cls, bank in self.store.items():
            meta = self.fit_meta[cls]
            if len(meta) < 4:
                continue
            if multi:
                groups = np.array([self.fit_clips.index(c) for c, _ in meta])
            else:
                groups = np.array([min(4, 5*k//max(self.fit_frames, 1)) for _, k in meta])
            sig_v = max(float(np.asarray(bank['vel']).std()), 1e-4)
            ref = {h: [] for h in self.heads}
            for g in np.unique(groups):
                q, m = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
                if len(m):
                    for h, v in self._nll(self._take(bank, q), self._take(bank, m), sig_v).items():
                        ref[h].extend(v)
            if len(ref[self.heads[0]]) < 4:
                continue
            scales = {}
            for h in self.heads:
                r = np.array(ref[h])
                q95 = float(np.quantile(r, .95))
                scales[h] = (q95, max(q95-float(np.quantile(r, .5)), .05))
            self.active[cls] = (sig_v, scales)
        self.frozen = True

    # -- online step -------------------------------------------------------------
    def step(self, ts, clip, nodes, fitting):
        """nodes: cleaned objects with cls, bbox, emb, xy, velocity. Returns the frame score."""
        if fitting:
            if self.frozen:
                raise ValueError('fitting cannot resume after scoring has started')
            if clip not in self.fit_clips:
                self.fit_clips.append(clip)
            for cls, obs in self._observe(ts, nodes):
                self._append(self.store.setdefault(cls, {}), obs)
                self.fit_meta.setdefault(cls, []).append((clip, self.fit_frames))
            self.fit_frames += 1
            return 0.
        if not self.frozen:
            self._freeze()
        if clip != self.current_clip:
            for cls, bank in self.pending.items():
                for k, v in bank.items():
                    self.store[cls][k].extend(v)
            self.pending, self.current_clip = {}, clip
        by_class = {}
        for cls, obs in self._observe(ts, nodes):
            if cls in self.active:
                self._append(by_class.setdefault(cls, {}), obs)
        best = 0.
        for cls, Q in by_class.items():
            sig_v, scales = self.active[cls]
            vals = self._nll(Q, self.store[cls], sig_v)
            s = np.max([1-np.exp(-np.maximum(0, vals[h]-scales[h][0])/scales[h][1]) for h in self.heads], 0)
            best = max(best, float(s.max()))
            for k, v in Q.items():
                self.pending.setdefault(cls, {}).setdefault(k, []).extend(v)
        return best
