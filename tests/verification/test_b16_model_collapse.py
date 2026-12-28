"""PM-442, model collapse under recursive training.

Checked against I. Shumailov et al., 'AI models collapse when trained on
recursively generated data' (Nature 631 (2024) 755-759), 'Theoretical
intuition': with exact approximation the discrete chain is absorbed in a
delta function, on state i with the original probability q_i; states with
q <= 1/M are the first lost; for the Gaussian fitted with unbiased
estimates, Sigma_n -> 0 almost surely and E[W_2^2] grows without bound
(Theorem 3.1).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e12_model_collapse import (
    discrete_generation,
    gaussian_generation,
    geometric,
    w2_squared_to_standard_normal,
)
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-442")


def test_discrete_chain_is_absorbed_in_a_delta() -> None:
    """Every run of the discrete chain ends on a single state (the only absorbing states)."""
    for seed in range(10):
        s = simulate(MODEL, None, {"samples": 50, "states": 10}, seed=seed, variant="discrete",
                     max_time=100000).scalars
        assert s["absorbed"] and s["support"] == 1


def test_final_state_has_its_original_probability() -> None:
    """'The probability of ending up at a certain state [is] equal to the probability of
    sampling said state from the original distribution': over 4,000 runs the end states
    have frequencies q_i (chi-square check)."""
    q0 = geometric(5, 0.6)
    rng = np.random.default_rng(1)
    ends = np.zeros(5)
    for _ in range(4000):
        p = q0.copy()
        while np.count_nonzero(p) > 1:
            p = discrete_generation(p, q0, 20, 0.0, rng)
        ends[np.argmax(p)] += 1
    expected = 4000 * q0
    chi2 = float(((ends - expected) ** 2 / expected).sum())
    assert chi2 < 18.5   # 99.9% point of chi-square with 4 degrees of freedom


def test_rare_states_are_lost_first() -> None:
    """Early collapse: states with q <= 1/M disappear first.  Averaged over runs, the states
    lost by generation 3 are far rarer under D_0 than those kept."""
    q0 = geometric(20, 0.7)
    rng = np.random.default_rng(2)
    lost_q, kept_q = [], []
    for _ in range(300):
        p = q0.copy()
        for _ in range(3):
            p = discrete_generation(p, q0, 100, 0.0, rng)
        lost_q.extend(q0[p == 0])
        kept_q.extend(q0[p > 0])
    assert np.mean(lost_q) < 0.2 * np.mean(kept_q)
    rare = q0 <= 1 / 100
    assert rare.any()


def test_gaussian_variance_collapses_almost_surely() -> None:
    """Theorem 3.1: Sigma_n -> 0 almost surely: every one of 20 runs with M = 20 has its
    variance below 1e-3 after 2,000 generations, in one and three dimensions, though the
    unbiased estimate keeps E[Sigma_n] = Sigma_0."""
    for d in (1, 3):
        for seed in range(20):
            s = simulate(MODEL, None, {"samples": 20, "dimension": d}, seed=seed,
                         max_time=2000).scalars
            assert s["covariance_trace"] < 1e-3 * d
    rng = np.random.default_rng(3)
    tr = []
    for _ in range(4000):
        mu, sig = np.zeros(1), np.eye(1)
        for _ in range(5):
            mu, sig = gaussian_generation(mu, sig, 20, 0.0, rng)
        tr.append(sig[0, 0])
    assert abs(np.mean(tr) - 1.0) < 0.06


def test_expected_wasserstein_distance_grows() -> None:
    """Theorem 3.1: E[W_2^2(N(mu_n, Sigma_n), D_0)] -> infinity: the mean over runs grows
    with n (E|mu_n|^2 = n/M for unit variance, and |mu_n|^2 is part of W_2^2)."""
    rng = np.random.default_rng(4)
    m = 10
    means = []
    for n_gen in (10, 100, 1000):
        vals = []
        for _ in range(400):
            mu, sig = np.zeros(1), np.eye(1)
            for _ in range(n_gen):
                mu, sig = gaussian_generation(mu, sig, m, 0.0, rng)
            vals.append(w2_squared_to_standard_normal(mu, sig))
        means.append(np.mean(vals))
    assert means[0] < means[1] < means[2]
    assert means[2] > 1.0
