"""PM-565, the noisy sample-space-reducing process.

Checked against B. Corominas-Murtra, R. Hanel and S. Thurner (PNAS 112
(2015) 5348-5353): the pure process visits state i with probability 1/i
(Eq. 1, Zipf's law); with mixing ratio lambda the rank distribution is
i^-lambda (Eq. 6, Fig. 3A fits 0.999, 0.699 and 0.499 for lambda = 1, 0.7
and 0.5); the exact solution of Eq. 5 is the stationary vector of Eq. 4;
the distance to the limit falls as T^-1/2 (Eq. 7, Fig. 3B); and a single
die game of Fig. 1 always ends on 1 with descending throws.
"""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.analytic_ssr import (
    ssr_mean_steps_per_restart,
    ssr_power_law,
    ssr_transition_matrix,
    ssr_visit_distribution,
)
from unde.engines.e9_ssr import _seed, rank_exponent, run_restarts
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-565")


def _visits(n: int, lam: float, restarts: int, seed: int) -> np.ndarray:
    _seed(seed)
    visits = np.zeros(n, np.int64)
    run_restarts(visits, 1, lam, restarts)
    return visits


def test_pure_process_follows_zipf() -> None:
    """Eq. 1: P_N(i) = 1/i for the pure process (lambda = 1): visits per restart to state
    i are 1/i within sampling error, and the engine's fitted exponent is close to 1."""
    n, m = 1000, 200_000
    v = _visits(n, 1.0, m, 7)
    per_restart = v / m
    i = np.arange(1, n + 1)
    for k in (1, 2, 5, 10, 50):
        assert abs(per_restart[k - 1] * k - 1.0) < 0.03
    s = simulate(MODEL, None, {"states": 2000, "restarts": 100_000}, seed=1).scalars
    assert abs(s["rank_exponent_fit"] - 1.0) < 0.05
    # mean steps per restart = sum over i of 1/i, the harmonic number H_N
    assert abs(s["mean_steps_per_restart"] - np.sum(1.0 / np.arange(1, 2001))) < 0.1
    assert np.allclose(ssr_visit_distribution(n, 1.0), 1 / i / np.sum(1 / i))


def test_noisy_process_rank_exponent_is_lambda() -> None:
    """Eq. 6 and Fig. 3A (N = 10,000): the fitted exponent is lambda for lambda = 1, 0.7,
    0.5 (source fits 0.999, 0.699, 0.499)."""
    for lam in (1.0, 0.7, 0.5):
        s = simulate(MODEL, None, {"states": 10000, "mixing": lam, "restarts": 20_000},
                     seed=3).scalars
        assert abs(s["rank_exponent_fit"] - lam) < 0.05, (lam, s)
        exact = ssr_visit_distribution(10000, lam)
        assert abs(rank_exponent(exact) - lam) < 0.02


def test_exact_distribution_is_stationary_for_eq_4() -> None:
    """The product form solving Eq. 5 is the stationary vector of the transition
    probabilities of Eq. 4, and it approaches the power law of Eq. 6 for large i; the
    simulated frequencies match it."""
    for lam in (0.0, 0.3, 0.8, 1.0):
        n = 60
        P = ssr_transition_matrix(n, lam)
        assert np.allclose(P.sum(axis=0), 1.0)
        p = ssr_visit_distribution(n, lam)
        assert np.allclose(P @ p, p, atol=1e-12)
    lam, n = 0.6, 400
    p = ssr_visit_distribution(n, lam)
    ratio = p / ssr_power_law(n, lam)
    assert np.ptp(ratio[20:200]) / ratio[20:200].mean() < 0.05
    v = _visits(n, lam, 300_000, 11)
    assert np.abs(v / v.sum() - p).max() < 3e-3
    assert abs(ssr_mean_steps_per_restart(n, lam) - v.sum() / 300_000) < 0.05 * ssr_mean_steps_per_restart(n, lam)


def test_convergence_goes_as_one_over_root_t() -> None:
    """Eq. 7 and Fig. 3B: the L2 distance between the sampled and the limiting distribution
    falls as T^-beta with beta near 1/2 (source fits 0.512 at lambda = 0, 0.463 at 1)."""
    n = 100
    for lam in (0.0, 1.0):
        p = ssr_visit_distribution(n, lam)
        ts, ds = [], []
        for m in (300, 1000, 3000, 10000, 30000):
            errs = []
            for seed in range(8):
                v = _visits(n, lam, m, 100 + seed)
                errs.append(np.linalg.norm(v / v.sum() - p))
                ts.append(v.sum()) if seed == 0 else None
            ds.append(np.mean(errs))
        beta = -np.polyfit(np.log(ts), np.log(ds), 1)[0]
        assert 0.4 < beta < 0.6, (lam, beta)


def test_dice_game_of_fig_1() -> None:
    """Fig. 1: N = 20 dice; each throw uses a die with fewer faces than the last value,
    so a game is a strictly descending sequence ending at 1, of mean length H_19 + 1
    throws counting the first (the number of visits per restart)."""
    rng = np.random.default_rng(2)
    lengths = []
    for _ in range(20000):
        x = int(rng.integers(1, 21))
        seq = [x]
        while x > 1:
            x = int(rng.integers(1, x))
            seq.append(x)
        assert seq[-1] == 1 and all(a > b for a, b in itertools.pairwise(seq))
        lengths.append(len(seq))
    expected = ssr_mean_steps_per_restart(20, 1.0)
    assert abs(np.mean(lengths) - expected) < 0.05
