"""Verification of PM-558, Foschini and Miljanic's distributed power control
(IEEE Trans. Veh. Technol., 1993)."""

from __future__ import annotations

import numpy as np
import pytest

from unde import simulate
from unde.analytic_power_control import (
    fm_matrices,
    fm_rate,
    fm_sir,
    fm_step,
    fm_target,
    fm_two_user_eigenvalues,
)
from unde.engines.e3_power_control import layout_gains
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-558")
RHO = 10 ** 1.2
NU = 1e-10


def _run(a: np.ndarray, beta: float, k: int, rho: float = RHO) -> np.ndarray:
    p = np.zeros(a.shape[0])
    for _ in range(k):
        p = fm_step(a, p, rho, NU, beta)
    return p


def test_two_user_case() -> None:
    """Sec. III.B: lambda_+- = (1 - beta) +- beta alpha rho; convergence needs
    1 > alpha rho and beta < 2 / (1 + alpha rho); beta = 1 is fastest."""
    a = np.array([[1.0, 0.004], [0.009, 1.0]])
    rho = 10.0
    alpha = np.sqrt(a[0, 1] * a[1, 0] / (a[0, 0] * a[1, 1]))
    assert alpha * rho < 1
    for beta in (0.3, 1.0, 1.5):
        lp, lm = fm_two_user_eigenvalues(alpha, rho, beta)
        b, _, _ = fm_matrices(a, rho, 1.0)
        eig = np.sort(np.linalg.eigvals(np.eye(2) - beta * b).real)
        assert eig == pytest.approx(sorted([lp, lm]))
        assert (max(abs(lp), abs(lm)) < 1) == (beta < 2 / (1 + alpha * rho))
    rates = {beta: fm_rate(a, rho, 1.0, beta) for beta in (0.5, 0.9, 1.0, 1.1, 1.5)}
    assert min(rates, key=rates.get) == 1.0 and rates[1.0] == pytest.approx(alpha * rho)
    # beta above 2 / (1 + alpha rho) diverges, though the genie has a solution
    beta_bad = 2 / (1 + alpha * rho) + 0.05
    p = np.full(2, 1e-3)
    for _ in range(400):
        p = fm_step(a, p, rho, 1.0, beta_bad)
    assert fm_target(a, rho, 1.0) is not None and np.abs(p).max() > 1e6


def test_beta_one_converges_whenever_the_genie_can() -> None:
    """Sec. III.B: with beta = 1 (and any beta in (0, 1]), Eq. (13a) converges
    to p* = B^-1 eta from zero power whenever p* exists, and then every
    ratio equals rho."""
    tried = 0
    for seed in range(60):
        a = layout_gains(6, 4.0, 8.0, np.random.default_rng(seed))
        target = fm_target(a, RHO, NU)
        if target is None:
            continue
        tried += 1
        b, eta, r0 = fm_matrices(a, RHO, NU)
        assert np.allclose(b @ target, eta)
        assert max(abs(np.linalg.eigvals(r0))) < 1
        for beta in (0.5, 1.0):
            p = _run(a, beta, 3000)
            assert p == pytest.approx(target, rel=1e-6)
            assert fm_sir(a, p, NU) == pytest.approx(np.full(6, RHO), rel=1e-6)
    assert tried >= 20


def test_error_shrinks_by_the_eigenvalue_modulus() -> None:
    """Eqs. (14)-(15): the error P(k) - p* is C^k (P(0) - p*), so in the long
    run it shrinks by the largest eigenvalue modulus of C per step."""
    for seed in range(40):
        a = layout_gains(6, 4.0, 8.0, np.random.default_rng(seed))
        target = fm_target(a, RHO, NU)
        if target is None:
            continue
        rate = fm_rate(a, RHO, NU, 1.0)
        if not 0.8 < rate < 0.95:
            continue
        e1 = np.linalg.norm(_run(a, 1.0, 60) - target)
        e2 = np.linalg.norm(_run(a, 1.0, 120) - target)
        assert e2 > 1e-12
        assert (e2 / e1) ** (1 / 60) == pytest.approx(rate, rel=0.01)
        return
    pytest.fail("no slowly converging layout found")


def test_infeasible_powers_grow() -> None:
    """When no power vector meets rho for all (spectral radius of R0 at least
    one), the powers grow without bound and the engine reports that a link
    hit the maximum power."""
    for seed in range(100):
        a = layout_gains(6, 4.0, 8.0, np.random.default_rng(seed))
        if fm_target(a, RHO, NU) is None:
            p = _run(a, 1.0, 400)
            assert p.max() > 1e3
            break
    else:
        pytest.fail("no infeasible layout")
    seen = 0
    for seed in range(40):
        r = simulate(M, None, {}, seed=seed)
        s = r.scalars
        assert s["met_target"] != s["coexistence_impossible"]
        if s["feasible"] and r.events["target_power"].max() < 1.0:
            assert s["met_target"]
        if s["coexistence_impossible"]:
            seen += 1
    assert seen > 0


def test_larger_step_converges_faster() -> None:
    """Sec. IV, Fig. 1(a): over layouts where six users can coexist at 12 dB,
    the mean number of iterations to come within 1% of the target falls as
    beta grows towards 1."""
    means = []
    for beta in (0.25, 0.5, 1.0):
        its = []
        for seed in range(150):
            s = simulate(M, None, {"beta": beta, "p_max": 0.0}, seed=seed, max_steps=5000).scalars
            if s["feasible"]:
                assert s["met_target"]
                its.append(s["iterations"])
        means.append(np.mean(its))
    assert means[0] > means[1] > means[2]
