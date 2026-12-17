"""Verification of PM-379 Coherent-noise model (coherent-noise rule of
engine E1).

Source: Newman, Sneppen, 'Avalanches, scaling and coherent noise', Phys.
Rev. E 54, 6226 (1996), read as arXiv:cond-mat/9606066v1.
"""

from __future__ import annotations

import math

import numpy as np

from unde import analytic, simulate
from unde.engines.e1_coherent import coherent_step
from unde.engines.rng import seed_state, uniform


def _slope(sizes: np.ndarray, lo: float, hi: float) -> float:
    edges = np.logspace(math.log10(lo), math.log10(hi), 9)
    h, _ = np.histogram(sizes, edges)
    c = np.sqrt(edges[1:] * edges[:-1])
    ok = h > 0
    return float(np.polyfit(np.log(c[ok]), np.log(h[ok] / np.diff(edges)[ok]), 1)[0])


def test_full_renewal_gives_the_exact_mean_avalanche() -> None:
    """With f = 1 every threshold is new and uniform when the stress comes, so
    an agent gives way with probability E[min(eta, 1)] for each of its M
    thresholds: E[s] = N (1 - (1 - sigma (1 - e^(-1/sigma)))^M)."""
    n, steps = 2000, 4000
    for m, sigma in ((1, 0.05), (1, 0.5), (3, 0.2)):
        r = simulate("PM-379", seed=1, max_steps=steps, N=n, f=1.0, sigma=sigma, M=m)
        q = analytic.coherent_mean_avalanche_full_renewal(1, sigma)
        want = n * (1.0 - (1.0 - q) ** m)
        s = r.events["avalanche"].astype(float)
        assert abs(s.mean() - want) < 5 * s.std() / math.sqrt(steps)
    assert analytic.coherent_mean_avalanche_full_renewal(10, 0.05) == 10 * 0.05 * (1 - math.exp(-20))


def test_threshold_density_matches_the_balance_of_eq_5() -> None:
    """Fig. 2 and Eq. (5): the time-averaged threshold density rises from near 0
    and levels off in a plateau above x = -sigma log f; it is
    W / (f + e^(-x/sigma)) up to a term of order f."""
    f, sigma, n = 0.01, 0.05, 20_000
    x = np.empty((n, 1))
    rng = seed_state(np.uint64(7))
    for i in range(n):
        x[i, 0] = uniform(rng)
    perm = np.arange(n, dtype=np.int64)
    eta = np.zeros(1)
    edges = np.linspace(0.0, 1.0, 41)
    hist = np.zeros(40)
    for t in range(6000):
        coherent_step(x, perm, int(f * n), sigma, False, eta, rng)
        if t >= 1000 and t % 5 == 0:
            hist += np.histogram(x[:, 0], edges)[0]
    dens = hist / hist.sum() / np.diff(edges)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fine = (np.arange(4000) + 0.5) / 4000
    exact = analytic.coherent_threshold_density(fine, f, sigma).reshape(40, 100).mean(axis=1)
    eq5 = analytic.coherent_source_threshold_density(fine, f, sigma).reshape(40, 100).mean(axis=1)
    assert np.max(np.abs(dens / exact - 1)) < 0.05
    assert np.max(np.abs(exact - eq5)) < 0.02
    # the plateau starts near -sigma log f = 0.23
    assert dens[mid < 0.1].mean() < 0.3 * dens[mid > 0.5].mean()


def test_avalanches_follow_the_power_law_of_figure_1() -> None:
    """Fig. 1 (f = 10^-3, sigma = 1/20): between about N sigma f and N sigma the
    avalanche sizes fall off as s^-tau, tau = 1.9 +- 0.1 for exponential and
    2.2 +- 0.1 for Gaussian stresses. The time-averaged approximation, Eq. (11),
    gives tau = 2."""
    n = 30_000
    r = simulate("PM-379", seed=2, max_steps=60_000, N=n)
    s = r.events["avalanche"][5000:]
    tau = -_slope(s, n * 3e-4, n * 0.03)
    assert 1.75 < tau < 2.05
    g = simulate("PM-379", variant="gaussian", seed=2, max_steps=60_000, N=n)
    tau_g = -_slope(g.events["avalanche"][5000:], n * 3e-4, n * 0.03)
    assert 2.0 < tau_g < 2.35 and tau_g > tau
    # Eq. (11): the TAA density falls as s^-2 well inside the range
    p = analytic.coherent_taa_avalanche_density(np.array([0.002, 0.004]), 1e-3, 0.05)
    assert 1.6 < math.log2(p[0] / p[1]) < 2.0


def test_more_types_of_stress_act_independently() -> None:
    """Sec. IV: with M thresholds an agent gives way if any one is below the
    stress of its type, and then all M are renewed, so with f = 1 and a stress
    scale large enough that every threshold of type k is hit with probability
    q, a share 1 - (1 - q)^M of the agents gives way."""
    r = simulate("PM-379", seed=3, max_steps=3000, N=1000, f=1.0, sigma=0.1, M=5)
    q = analytic.coherent_mean_avalanche_full_renewal(1, 0.1)
    s = r.events["avalanche"].astype(float) / 1000
    assert abs(s.mean() - (1 - (1 - q) ** 5)) < 5 * s.std() / math.sqrt(3000)
    one = simulate("PM-379", seed=3, max_steps=3000, N=1000, f=1.0, sigma=0.1, M=1)
    assert one.events["avalanche"].mean() < r.events["avalanche"].mean()
