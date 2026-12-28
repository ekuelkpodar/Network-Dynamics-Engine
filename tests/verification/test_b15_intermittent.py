"""PM-462, intermittent search (one dimension, static detection phase).

Checked against O. Benichou, C. Loverdo, M. Moreau and R. Voituriez,
'Intermittent search strategies' (Rev. Mod. Phys. 83 (2011) 81-129;
arXiv:1104.0639), Appendix A.1.a: simulated mean search times match the
exact (A13); (A14) approaches (A13) for b >> a (Fig. 36); the durations
(A15)-(A16) minimise (A14), and the optimal relocation time does not depend
on k; intermittence helps when b >> a.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from unde import simulate
from unde.analytic_intermittent import (
    intermittent_static_1d_mean_time,
    intermittent_static_1d_mean_time_large_b,
    intermittent_static_1d_optimum,
)
from unde.engines.e9_intermittent import search_times
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-462")


def test_simulated_mean_time_matches_a13() -> None:
    """Exact event-driven searchers reproduce (A13) within sampling error (four standard
    errors and 1.5%), for several durations, domains and detection rates."""
    rng = np.random.default_rng(1)
    for tau1, tau2, a, b, v, k in ((1, 2, 1, 10, 1, 1), (0.5, 5, 1, 30, 1, 2),
                                   (2, 1, 1, 5, 1, 0.5), (3, 0.5, 0.5, 8, 2, 1)):
        t = search_times(tau1, tau2, a, b, v, k, 100_000, rng)
        exact = intermittent_static_1d_mean_time(tau1, tau2, a, b, v, k)
        se = t.std() / np.sqrt(t.size)
        assert abs(t.mean() - exact) < max(4 * se, 0.015 * exact), (t.mean(), exact)
    s = simulate(MODEL, None, {}, seed=2).scalars
    assert s["found"] == s["searchers"]
    assert abs(s["mean_search_time"] - s["mean_search_time_exact"]) < 4 * s["standard_error"] + 0.01 * s["mean_search_time_exact"]


def test_a14_approximates_a13_for_large_domains() -> None:
    """Fig. 36: at the optimum, (A14)/(A13) tends to one as b/a grows (b/a = 10, 100, 1000)."""
    gaps = []
    for ratio in (10, 100, 1000):
        t1, t2 = intermittent_static_1d_optimum(1.0, ratio, 1.0, 1.0)
        exact = intermittent_static_1d_mean_time(t1, t2, 1.0, ratio, 1.0, 1.0)
        approx = intermittent_static_1d_mean_time_large_b(t1, t2, 1.0, ratio, 1.0, 1.0)
        gaps.append(abs(approx / exact - 1))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.05


def test_optimal_durations_a15_a16_minimise_a14() -> None:
    """(A15)-(A16) agree with a numerical minimisation of (A14) to within 5%, for b >> a
    (the scalings are leading order in a/b)."""
    for a, b, v, k in ((1.0, 1e4, 1.0, 1.0), (1.0, 1e5, 2.0, 0.3)):
        def f(z: np.ndarray, a: float = a, b: float = b, v: float = v, k: float = k) -> float:
            return float(np.log(intermittent_static_1d_mean_time_large_b(
                np.exp(z[0]), np.exp(z[1]), a, b, v, k)))
        t1, t2 = intermittent_static_1d_optimum(a, b, v, k)
        res = minimize(f, np.log([t1 * 2, t2 / 2]), method="Nelder-Mead",
                       options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 4000})
        n1, n2 = np.exp(res.x)
        assert abs(n1 / t1 - 1) < 0.05 and abs(n2 / t2 - 1) < 0.05


def test_optimal_relocation_does_not_depend_on_detection_rate() -> None:
    """'The optimal duration of the relocation phase does not depend on k' (after A16), while
    the optimal detection phase scales as k^-1/2 (A15)."""
    o = [intermittent_static_1d_optimum(1.0, 500.0, 1.0, k) for k in (0.1, 1.0, 10.0)]
    assert o[0][1] == o[1][1] == o[2][1]
    assert abs(o[0][0] / o[1][0] - np.sqrt(10)) < 1e-12


def test_intermittence_beats_staying_put() -> None:
    """With b/a = 100 the optimum is much faster than strategies with too short or too long
    relocations (exact A13 and simulation agree on the ordering)."""
    a, b, v, k = 1.0, 100.0, 1.0, 1.0
    t1, t2 = intermittent_static_1d_optimum(a, b, v, k)
    best = intermittent_static_1d_mean_time(t1, t2, a, b, v, k)
    for f in (0.1, 10.0):
        assert intermittent_static_1d_mean_time(t1, t2 * f, a, b, v, k) > 1.5 * best
    rng = np.random.default_rng(4)
    sim_best = search_times(t1, t2, a, b, v, k, 20_000, rng).mean()
    sim_short = search_times(t1, t2 * 0.1, a, b, v, k, 20_000, rng).mean()
    assert sim_short > 1.5 * sim_best
