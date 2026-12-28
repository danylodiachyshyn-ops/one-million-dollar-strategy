"""Small Gaussian hidden Markov model (diagonal variances): fit by EM, then state probabilities from past days only."""
from collections import namedtuple
import numpy as np

HMM = namedtuple("HMM", "start trans mean var loglik")
MIN_VAR = 0.01        # inputs are standardised, so this is 10% of their normal spread


def emission(m, Z):
    """Likelihood of each row under each state, divided by the row maximum; the log of that maximum is returned too."""
    log = -0.5 * (((Z[:, None, :] - m.mean) ** 2) / m.var + np.log(2 * np.pi * m.var)).sum(axis=2)
    top = log.max(axis=1)
    return np.exp(log - top[:, None]), top


def forward(m, Z):
    """Filtered probabilities P(state on day t | days up to t), the scaling factors and the log-likelihood."""
    B, top = emission(m, Z)
    f, c, p = np.empty_like(B), np.empty(len(B)), m.start
    for t, b in enumerate(B):
        f[t] = p * b
        c[t] = f[t].sum()
        f[t] /= c[t]
        p = f[t] @ m.trans
    return f, c, B, np.log(c).sum() + top.sum()


def em(m, Z, steps=200, tol=1e-4):
    last = -np.inf
    for _ in range(steps):
        f, c, B, ll = forward(m, Z)
        m = m._replace(loglik=ll)
        if ll - last < tol * abs(ll):
            break
        last = ll
        b, back = np.ones_like(f), np.ones(f.shape[1])
        for t in range(len(Z) - 2, -1, -1):
            back = m.trans @ (B[t + 1] * back) / c[t + 1]
            b[t] = back
        g = f * b                                                            # P(state | all training days): used for fitting only
        pairs = m.trans * (f[:-1].T @ (B[1:] * b[1:] / c[1:, None])) + 1     # +1: no transition is ever impossible
        w = g.sum(axis=0) + 1e-9
        mean = g.T @ Z / w[:, None]
        var = np.maximum(g.T @ Z ** 2 / w[:, None] - mean ** 2, MIN_VAR)
        m = HMM(g[0], pairs / pairs.sum(axis=1, keepdims=True), mean, var, ll)
    return m


def fit(Z, states, starts=5, seed=0):
    """Best of several random starts by training likelihood. States are ordered by the mean of the first input."""
    rng = np.random.default_rng(seed)
    trans = np.full((states, states), 0.1 / (states - 1)) + np.eye(states) * (0.9 - 0.1 / (states - 1))
    runs = [em(HMM(np.full(states, 1 / states), trans, Z[rng.choice(len(Z), states, replace=False)], np.ones((states, Z.shape[1])), -np.inf), Z)
            for _ in range(starts)]
    m = max(runs, key=lambda r: r.loglik)
    o = np.argsort(m.mean[:, 0])
    return HMM(m.start[o], m.trans[np.ix_(o, o)], m.mean[o], m.var[o], m.loglik)
