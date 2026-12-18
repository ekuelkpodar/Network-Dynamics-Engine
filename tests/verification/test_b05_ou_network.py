"""Verification of PM-407, Galan's linear stochastic network (PLoS ONE,
2008): the dominant patterns of noisy activity follow from the wiring."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from unde import simulate
from unde.analytic_ou_network import (
    galan_covariance,
    galan_kernel_matrix,
    galan_matrix_a,
    galan_modes,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-407")


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_closed_form_covariance_solves_lyapunov() -> None:
    """Eq. (10) gives the solution of C = A C A^T + Q (Eq. 5), and C is
    symmetric with positive eigenvalues (Eq. 11)."""
    rng = np.random.default_rng(3)
    a = galan_matrix_a(galan_kernel_matrix(8, 6.0, 3.0, 0.25, 1.03, rng), 1.0, 0.2)
    q = 0.04 * np.eye(64)
    c = galan_covariance(a, q)
    np.testing.assert_allclose(c, solve_discrete_lyapunov(a, q), atol=1e-10)
    np.testing.assert_allclose(c, a @ c @ a.T + q, atol=1e-10)
    assert galan_modes(c)[0].min() > 0


def test_source_parameters_are_stable() -> None:
    """Numerical details: norm 1.03 with alpha = 1, sigma = 1, dt = 0.2 keeps
    system (3) stable on the 30 x 30 sheet: every eigenvalue of A lies
    inside the unit circle."""
    r = simulate(M, None, _params(), seed=1, max_steps=50)
    assert r.stop_reason == "step-limit"
    assert r.scalars["stable"] and 0.9 < r.scalars["spectral_radius"] < 1.0
    rng = np.random.default_rng(0)
    w = galan_kernel_matrix(30, 6.0, 3.0, 0.25, 1.03, rng)
    assert np.isclose(np.linalg.norm(w, 2), 1.03)


def test_simulated_covariance_matches_prediction() -> None:
    """Fig. 3: the covariance of the simulated activity, its eigenvalues and
    its dominant patterns agree with those predicted from W alone.  Run on a
    12 x 12 sheet for 20000 steps to keep the test short."""
    r = simulate(M, None, _params(side=12), seed=1, max_steps=20_000)
    s = r.scalars
    assert s["samples"] == 20_000
    assert s["covariance_correlation"] > 0.95
    assert s["eigenvalue_correlation"] > 0.98
    assert s["dominant_modes"] >= 2
    assert s["dominant_subspace_overlap"] > 0.9
    ratio = r.node["observed_variance"] / r.node["predicted_variance"]
    assert 0.8 < float(np.median(ratio)) < 1.2


def test_unstable_gain_is_reported() -> None:
    """With a large norm, A has an eigenvalue outside the unit circle; the
    prediction of Eq. (10) does not exist and the activity grows."""
    r = simulate(M, None, _params(side=10, gain=8.0), seed=2, max_steps=400)
    assert not r.scalars["stable"] and r.scalars["spectral_radius"] > 1.0
    assert "covariance_correlation" not in r.scalars
    assert np.abs(r.node["activity"]).max() > 1e3 or r.stop_reason == "diverged"
