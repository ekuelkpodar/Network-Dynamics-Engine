"""Threshold and final-size results for SIS, SIR and SEIR.

Equation numbers refer to Pastor-Satorras, Castellano, Van Mieghem and
Vespignani, Rev. Mod. Phys. 87, 925 (2015).
"""

from __future__ import annotations

import numpy as np
from conftest import P_MIN, Z, sem
from scipy.stats import ks_2samp

import unde
from unde import analytic
from unde.substrates import metrics


def test_sis_spectral_threshold() -> None:
    """SIS and 1 / Lambda_1.

    What the source supports: 1 / Lambda_1 is the individual-based mean-field
    threshold of beta / mu (Eq. 34) and a rigorous *lower bound* on the true
    threshold (Eq. 43).  It is not the exact threshold of a sparse graph, so
    this test does not look for a transition exactly there.  It checks:

    1. below the bound (beta / mu = 0.5 / Lambda_1) every run dies out, as the
       bound requires;
    2. on a complete graph, where mean-field theory becomes exact as N grows,
       the endemic prevalence at beta / mu = 2 / Lambda_1 is 1 - 1/2 (the
       mean-field stationary value 1 - mu / (beta Lambda_1)), and at
       0.8 / Lambda_1 every run dies out.
    """
    g = unde.graphs.erdos_renyi(2000, 10, seed=3)
    lam = metrics.spectral_radius(g)
    ens = unde.ensemble("SIS", g, beta=0.5 / lam, mu=1.0, n=200, initial=20, seed=1, max_time=200)
    assert np.all(ens.stop_reasons == "absorbed")
    assert np.all(ens.scalars["final_I"] == 0)

    n = 500
    kn = unde.graphs.complete(n)
    lam_kn = metrics.spectral_radius(kn)
    assert abs(lam_kn - (n - 1)) < 1e-6
    below = unde.ensemble("SIS", kn, beta=0.8 / lam_kn, mu=1.0, n=200, initial=10, seed=2,
                          max_time=400)
    assert np.all(below.stop_reasons == "absorbed")

    above = unde.ensemble("SIS", kn, beta=2.0 / lam_kn, mu=1.0, n=100, initial=50, seed=3,
                          max_time=60, keep_series=True, n_grid=601)
    assert np.all(above.stop_reasons == "time-limit")
    late = above.t >= 20.0
    prevalence = above.series["I"][:, late].mean(axis=1) / n
    # Finite-size correction to the mean-field value is O(1/N); for the
    # stochastic logistic process at R0 = 2 it is about -1 / (N (R0 - 1)) = -0.002.
    # Allow 0.01, five times that, plus the sampling error.
    assert abs(prevalence.mean() - 0.5) < 0.01 + Z * sem(prevalence)


def test_sir_final_size_dense_random_graph() -> None:
    """On a dense random graph the size z of a large SIR outbreak solves the
    mean-field final-size equation z = 1 - exp(-R0 z), with R0 = T <k> and
    T = beta / (beta + gamma) the transmissibility (Eq. 61)."""
    n, k = 5000, 50.0
    g = unde.graphs.erdos_renyi(n, k, seed=11)
    beta, gamma = 0.04, 1.0
    r0 = analytic.sir_transmissibility(beta, gamma) * k
    assert 1.8 < r0 < 2.0
    ens = unde.ensemble("SIR", g, beta=beta, gamma=gamma, n=400, initial=5, seed=5)
    assert np.all(ens.stop_reasons == "absorbed")
    size = ens.scalars["cascade_size"] / n
    large = size[size > 0.1]
    assert large.size > 300  # with 5 seeds and R0 near 1.9 nearly every run takes off
    z_mf = analytic.final_size_mean_field(r0)
    z_net = analytic.sir_final_size(g, beta, gamma)
    # 5 seeds of 5000 and O(1/N) corrections: allow 0.005 beyond sampling error
    assert abs(large.mean() - z_mf) < 0.005 + Z * sem(large)
    assert abs(large.mean() - z_net) < 0.005 + Z * sem(large)


def test_sir_threshold_random_graph() -> None:
    """SIR maps onto bond percolation with occupation T = lambda / (1 + lambda)
    (Eqs. 59-61); the threshold is lambda_c = <k> / (<k^2> - 2<k>) (Eq. 62),
    i.e. T_c = <k> / (<k^2> - <k>).  Below it the mean outbreak size from one
    seed is 1 + T <k> / (1 - T / T_c); above it large outbreaks have the size
    of the giant percolation cluster."""
    n = 50_000
    g = unde.graphs.erdos_renyi(n, 6, seed=21)
    k1, _k2 = metrics.degree_moments(g)
    lam_c = analytic.sir_threshold_tree(g)
    t_c = analytic.bond_percolation_threshold(g)
    assert abs(lam_c / (1 + lam_c) - t_c) < 1e-12

    lam = 0.6 * lam_c
    t = lam / (1 + lam)
    sub = unde.ensemble("SIR", g, beta=lam, gamma=1.0, n=20_000, initial=1, seed=8)
    s = sub.scalars["cascade_size"].astype(np.float64)
    assert s.max() < 0.01 * n
    expected = 1 + t * k1 / (1 - t / t_c)
    assert abs(s.mean() - expected) < Z * sem(s)

    lam = 2.0 * lam_c
    sup = unde.ensemble("SIR", g, beta=lam, gamma=1.0, n=400, initial=1, seed=9)
    frac = sup.scalars["cascade_size"] / n
    large = frac[frac > 0.05]
    assert large.size > 50
    assert np.all((frac > 0.05) | (frac < 0.01))  # outbreaks are either small or global
    giant = analytic.sir_final_size(g, lam, 1.0)
    assert abs(large.mean() - giant) < 0.003 + Z * sem(large)


def test_seir_final_size_equals_sir() -> None:
    """The latent period delays infections but does not change who infects
    whom, so SEIR and SIR with the same beta and removal rate have the same
    final-size distribution (the percolation mapping of Eqs. 59-61 depends only
    on the infectious period).  Checked near criticality on a small graph,
    where the distribution is broad."""
    g = unde.graphs.erdos_renyi(300, 4, seed=31)
    kw = dict(beta=0.45, gamma=1.0, n=40_000, initial=1)
    sir = unde.ensemble("SIR", g, seed=100, **kw).scalars["final_R"].astype(np.float64)
    seir = unde.ensemble("SEIR", g, sigma=0.3, seed=200, **kw).scalars["final_R"].astype(np.float64)
    assert abs(sir.mean() - seir.mean()) < Z * np.hypot(sem(sir), sem(seir))
    assert ks_2samp(sir, seir).pvalue > P_MIN
