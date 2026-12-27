"""PM-388, growth of discussion threads.

Checked against V. Gomez, H. J. Kappen, N. Litvak and A. Kaltenbrunner, 'A
likelihood-based framework for the analysis of discussion threads', World
Wide Web 16 (2013) 645: Eq. 5 (the normaliser), the maximum-likelihood
validation of Fig. 3 at the estimates of Table 3, and the degree tail of the
model without novelty (exponent 2 + 1/alpha, Section 3).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_threads import fit_thread_model, thread_normaliser
from unde.engines.e6_threads import grow_thread
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-388")


def test_normaliser_matches_eq_5() -> None:
    """Sum of phi over the t existing nodes equals 2 alpha (t - 1) + beta + tau(tau^t - 1)/(tau - 1)."""
    rng = np.random.default_rng(0)
    alpha, beta, tau = 0.31, 10.9, 0.98
    pi = grow_thread(rng, 300, alpha, beta, tau)
    deg = np.zeros(302)
    deg[1] = deg[2] = 1
    for t in range(2, 300):
        k = np.arange(1, t + 1)
        phi = alpha * deg[1:t + 1] + tau ** (t - k + 1)
        phi[0] += beta
        assert abs(phi.sum() - thread_normaliser(t, alpha, beta, tau)) < 1e-9 * phi.sum()
        deg[pi[t - 1]] += 1
        deg[t + 1] = 1
    assert thread_normaliser(5, 1.0, 2.0, 1.0) == 2 * 4 + 2 + 5


def test_maximum_likelihood_recovers_the_parameters() -> None:
    """Fig. 3: estimates from a few hundred synthetic threads match the true values, here the
    Slashdot, Barrapunto and Meneame estimates of Table 3 (N = 5000 column)."""
    for alpha, log_beta, tau, seed in ((0.31, 2.39, 0.98, 1), (0.08, 0.96, 0.92, 2),
                                       (0.02, 1.69, 0.74, 3)):
        run = simulate(MODEL, None, {"alpha": alpha, "beta": float(np.exp(log_beta)),
                                     "tau": tau, "size": 100, "threads": 500}, seed=seed)
        par, th = run.events["parents"], run.events["thread"]
        threads = [par[th == i] for i in range(500)]
        a, lb, t = fit_thread_model(threads)
        assert abs(a - alpha) < 0.03 and abs(lb - log_beta) < 0.1 and abs(t - tau) < 0.01


def test_root_bias_and_novelty_shape_the_threads() -> None:
    """The root bias sends comments to the post; without it threads go deeper."""
    full = simulate(MODEL, None, {"threads": 200}, seed=4)
    nobias = simulate(MODEL, None, {"threads": 200}, seed=5, variant="no_root_bias")
    assert full.scalars["root_share"] > 3 * nobias.scalars["root_share"]
    assert nobias.scalars["mean_depth"] > full.scalars["mean_depth"]


def test_degree_tail_without_novelty() -> None:
    """Model NO-tau: P(degree >= x) falls as x^-(2 + 1/alpha), so x^-3 for alpha = 1 and x^-4
    for alpha = 0.5 (local slope between degrees 16 and 32 of threads of 3,000 comments)."""
    slopes = {}
    for alpha in (1.0, 0.5):
        rng = np.random.default_rng(7)
        deg = np.concatenate([np.bincount(grow_thread(rng, 3000, alpha, 1.0, 1.0),
                                          minlength=3001)[2:] + 1 for _ in range(60)])
        slopes[alpha] = float(np.log(np.mean(deg >= 32) / np.mean(deg >= 16)) / np.log(2.0))
    assert abs(slopes[1.0] + 3.0) < 0.5
    assert abs(slopes[0.5] + 4.0) < 0.6
    assert slopes[0.5] < slopes[1.0] - 0.5
