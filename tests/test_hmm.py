"""HMM: right likelihood, finds known states, uses past days only.

    python tests/test_hmm.py        (or: pytest tests)
"""
import itertools
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "working"), str(ROOT / "tested")]
sys.path.insert(0, str(ROOT / "tests"))
import hhr  # noqa: E402
import hmm  # noqa: E402
import regimes  # noqa: E402
from test_no_leakage import load, scramble  # noqa: E402

TRUE = hmm.HMM(np.array([0.5, 0.5]), np.array([[0.97, 0.03], [0.06, 0.94]]), np.array([[-1.0, 0], [1.5, 1]]), np.array([[0.5, 1], [1, 0.5]]), 0)


def simulate(n, seed=0):
    rng = np.random.default_rng(seed)
    s = [0]
    for _ in range(n - 1):
        s.append(rng.choice(2, p=TRUE.trans[s[-1]]))
    s = np.array(s)
    return s, TRUE.mean[s] + rng.normal(size=(n, 2)) * TRUE.var[s] ** 0.5


def test_likelihood_and_filter_match_brute_force():
    """Add up every one of the 2^7 state paths by hand."""
    _, Z = simulate(7)
    density = np.exp(-0.5 * (Z[:, None] - TRUE.mean) ** 2 / TRUE.var).prod(axis=2) / np.sqrt(2 * np.pi * TRUE.var).prod(axis=1)
    total = np.zeros(2)
    for path in itertools.product((0, 1), repeat=7):
        p = TRUE.start[path[0]] * density[0, path[0]]
        for t in range(1, 7):
            p *= TRUE.trans[path[t - 1], path[t]] * density[t, path[t]]
        total[path[-1]] += p
    f, _, _, ll = hmm.forward(TRUE, Z)
    assert abs(ll - np.log(total.sum())) < 1e-9 and np.allclose(f[-1], total / total.sum())


def test_fit_recovers_known_states():
    s, Z = simulate(1500)
    m = hmm.fit(Z, 2)
    assert np.abs(m.mean - TRUE.mean).max() < 0.2 and np.abs(m.trans - TRUE.trans).max() < 0.04
    assert (hmm.forward(m, Z)[0].argmax(axis=1) == s).mean() > 0.93


def test_each_em_step_improves_the_fit():
    _, Z = simulate(400)
    m0 = hmm.HMM(np.full(2, 0.5), np.array([[0.9, 0.1], [0.1, 0.9]]), Z[[3, 200]], np.ones((2, 2)), 0)
    ll = [hmm.em(m0, Z, steps=k, tol=-1).loglik for k in range(1, 15)]
    assert (np.diff(ll) > -0.5).all() and ll[-1] > ll[0]      # the +1 on transitions allows a tiny step back


def test_regime_model_future_does_not_change_past_scores():
    x, flow, all_dates = load()
    cut = "2023-07-14"
    dates = all_dates[(all_dates >= "2023-06-01") & (all_dates <= cut)]

    def run(x, flow):
        Z = regimes.inputs(x, flow)
        probs = {m: regimes.month_probabilities(Z, m, 2) for m in ("2023-06", "2023-07")}
        return hhr.walk_forward(x, flow, dates, hhr.ORIGINAL, 4, model=regimes.ridge_with_regimes(probs))

    base = run(x, flow)
    assert base.equals(run(scramble(x, x.index > cut, 1), scramble(flow, flow.index > cut, 2)))
    assert not base.equals(hhr.walk_forward(x, flow, dates, hhr.ORIGINAL, 4)), "control: regimes must reach the score"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
