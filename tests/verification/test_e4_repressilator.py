"""Verification of the repressilator (PM-068) against Elowitz and Leibler, 'A
synthetic oscillatory network of transcriptional regulators', Nature 403, 335
(2000), Box 1:

    dm_i/dt = -m_i + alpha / (1 + p_j^n) + alpha0,    dp_i/dt = -beta (p_i - m_i),

with one steady state, p = alpha / (1 + p^n) + alpha0, which is unstable when
(beta + 1)^2 / beta < 3 X^2 / (4 + 2 X), X = -alpha n p^(n-1) / (1 + p^n)^2.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.linalg import expm

from unde import analytic, simulate
from unde.models import get


def _rhs(y: np.ndarray, alpha: float, alpha0: float, beta: float, n: float) -> np.ndarray:
    """The six equations written out gene by gene (independent of the engine's code)."""
    m1, m2, m3, p1, p2, p3 = y
    return np.array([-m1 + alpha / (1.0 + p3 ** n) + alpha0,     # lacI is repressed by CI
                     -m2 + alpha / (1.0 + p1 ** n) + alpha0,     # tetR by LacI
                     -m3 + alpha / (1.0 + p2 ** n) + alpha0,     # cI by TetR
                     -beta * (p1 - m1), -beta * (p2 - m2), -beta * (p3 - m3)])


def _leading(alpha: float, alpha0: float, beta: float, n: float) -> complex:
    """Eigenvalue with the largest real part of the equations linearised at the
    steady state, the matrix being built here by finite differences of ``_rhs``."""
    p = analytic.repressilator_steady_state(alpha, alpha0, n)
    y0 = np.full(6, p)
    jac = np.empty((6, 6))
    for k in range(6):
        h = 1e-6 * max(p, 1.0)
        up, down = y0.copy(), y0.copy()
        up[k] += h
        down[k] -= h
        jac[:, k] = (_rhs(up, alpha, alpha0, beta, n) - _rhs(down, alpha, alpha0, beta, n)) / (2 * h)
    values = np.linalg.eigvals(jac)
    return complex(values[np.argmax(values.real)])


def test_defaults_are_the_values_of_box_1() -> None:
    """alpha0 and alpha + alpha0 are the proteins per cell, in K_M, of a repressed
    and a free promoter: transcripts/s x proteins per transcript x protein lifetime / K_M."""
    spec = get("PM-068")
    d = {p.name: p.default for p in spec.params}
    lifetime = 600.0 / math.log(2.0)
    assert d["alpha"] + d["alpha0"] == pytest.approx(0.5 * 20.0 * lifetime / 40.0, rel=1e-12)
    assert d["alpha0"] == pytest.approx(5e-4 * 20.0 * lifetime / 40.0, rel=1e-12)
    assert d["beta"] == pytest.approx(2.0 / 10.0) and d["hill"] == 2.0


@pytest.mark.parametrize(("alpha", "alpha0", "beta", "n"),
                         [(2.0, 0.0, 1.0, 2.0), (10.0, 0.5, 0.2, 2.0), (50.0, 1.0, 100.0, 2.0),
                          (1.2, 0.1, 5.0, 4.0)])
def test_settles_on_the_steady_state_of_box_1(alpha: float, alpha0: float, beta: float, n: float) -> None:
    """Where Box 1 says the steady state is stable, every level ends at the root of
    p = alpha / (1 + p^n) + alpha0."""
    assert not analytic.repressilator_unstable(alpha, alpha0, beta, n)
    p = analytic.repressilator_steady_state(alpha, alpha0, n)
    assert p == pytest.approx(alpha / (1.0 + p ** n) + alpha0, rel=1e-13)
    slowest = -_leading(alpha, alpha0, beta, n).real
    run = simulate("PM-068", max_time=40.0 / slowest, alpha=alpha, alpha0=alpha0, beta=beta, hill=n)
    final = np.array([run.series[name][-1] for name in run.series])
    assert np.allclose(final, p, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize(("alpha", "beta"), [(3.0, 1.0), (12.0, 1.0)])
def test_small_departures_follow_the_linearised_equations(alpha: float, beta: float) -> None:
    """Close to the steady state the solution is exp(J t) applied to the
    departure, J being the linearisation: decaying swings on one side of the
    border (alpha = 3; the border is at 4.243), growing ones on the other (alpha = 12)."""
    n, alpha0 = 2.0, 0.0
    p = analytic.repressilator_steady_state(alpha, alpha0, n)
    jac = analytic.repressilator_jacobian(alpha, alpha0, beta, n)
    eps = 1e-6 * np.array([1.0, -0.5, 0.3, 0.2, -1.0, 0.7])
    t_end = 12.0
    run = simulate("PM-068", initial=list(p + eps), max_time=t_end, alpha=alpha, alpha0=alpha0, beta=beta, hill=n)
    got = np.array([run.series[name] for name in run.series]).T - p
    for k in (50, 100, 200):
        want = expm(jac * float(run.t[k])) @ eps
        # what the linearisation leaves out is of the order of the departure squared
        assert np.allclose(got[k], want, rtol=0, atol=2e-10)
    growth = _leading(alpha, alpha0, beta, n).real
    assert (growth > 0) == analytic.repressilator_unstable(alpha, alpha0, beta, n) == (alpha == 12.0)


def test_instability_condition_of_box_1_against_eigenvalues() -> None:
    """The printed condition agrees with the sign of the leading eigenvalue of
    the linearised equations over a grid of parameters, and for X <= -2, where
    the printed inequality cannot be used, the state is unstable for every beta."""
    rng = np.random.default_rng(11)
    checked = {True: 0, False: 0}
    for _ in range(400):
        alpha = 10 ** rng.uniform(-1, 4)
        alpha0 = float(rng.choice([0.0, 1e-3 * alpha, 10 ** rng.uniform(-3, 1)]))
        beta = 10 ** rng.uniform(-3, 3)
        n = float(rng.choice([1.0, 1.5, 2.0, 2.1, 3.0, 4.0]))
        real = _leading(alpha, alpha0, beta, n).real
        if abs(real) < 1e-7:      # on the border to within the accuracy of the finite differences
            continue
        said = analytic.repressilator_unstable(alpha, alpha0, beta, n)
        assert said == (real > 0), (alpha, alpha0, beta, n)
        checked[said] += 1
    assert min(checked.values()) > 50
    # X below -2: the denominator 4 + 2X of the printed condition is negative
    for beta in (1e-3, 1.0, 1e3):
        x = analytic.repressilator_feedback(1e4, 0.0, 2.1)
        assert x < -2 and _leading(1e4, 0.0, beta, 2.1).real > 0
        assert analytic.repressilator_unstable(1e4, 0.0, beta, 2.1)
    # on the border the frequency is sqrt(beta (1 + X / 2))
    # beta = 1: (beta + 1)^2 / beta = 4 = 3 X^2 / (4 + 2 X) at X = -4/3, i.e. p = sqrt(2), alpha = 3 sqrt(2)
    alpha, beta, n = 3.0 * math.sqrt(2.0), 1.0, 2.0
    assert analytic.repressilator_feedback(alpha, 0.0, n) == pytest.approx(-4.0 / 3.0, rel=1e-12)
    lead = _leading(alpha, 0.0, beta, n)
    assert abs(lead.real) < 1e-8
    assert abs(lead.imag) == pytest.approx(analytic.repressilator_hopf_frequency(alpha, 0.0, beta, n), rel=1e-8)


@pytest.mark.parametrize(("alpha", "oscillates"), [(3.9, False), (4.6, True)])
def test_oscillates_exactly_where_box_1_says(alpha: float, oscillates: bool) -> None:
    """n = 2, alpha0 = 0, beta = 1: the border is at alpha = 3 sqrt(2) = 4.243.
    Just below it the swings of the proteins die away, just above it they
    persist, with a period near 2 pi / sqrt(beta (1 + X / 2))."""
    assert analytic.repressilator_unstable(alpha, 0.0, 1.0, 2.0) == oscillates
    run = simulate("PM-068", max_time=3000.0, alpha=alpha, alpha0=0.0, beta=1.0, hill=2.0)
    late = run.series["p_lacI"][150:]
    swing = float(late.max() - late.min())
    p = analytic.repressilator_steady_state(alpha, 0.0, 2.0)
    if oscillates:
        assert swing > 0.2 and run.scalars["last_peak_p_lacI"] - run.scalars["last_trough_p_lacI"] > 0.2
        border_period = 2.0 * math.pi / analytic.repressilator_hopf_frequency(alpha, 0.0, 1.0, 2.0)
        assert run.scalars["period"] == pytest.approx(border_period, rel=0.02)
    else:
        assert swing < 1e-8 and late[-1] == pytest.approx(p, rel=1e-9)


def test_agrees_with_a_second_integrator() -> None:
    """The default run (the parameters of Fig. 1c) against classical Runge-Kutta
    steps of the equations written out in this file."""
    spec = get("PM-068")
    d = {p.name: p.default for p in spec.params}
    args = (float(d["alpha"]), float(d["alpha0"]), float(d["beta"]), float(d["hill"]))
    t_end, steps = 60.0, 120_000
    run = simulate("PM-068", max_time=t_end)
    y = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    h = t_end / steps
    rows = [y.copy()]
    for k in range(steps):
        k1 = _rhs(y, *args)
        k2 = _rhs(y + 0.5 * h * k1, *args)
        k3 = _rhs(y + 0.5 * h * k2, *args)
        k4 = _rhs(y + h * k3, *args)
        y = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (k + 1) % (steps // 200) == 0:
            rows.append(y.copy())
    got = np.array([run.series[name] for name in run.series]).T
    assert got.shape == (201, 6)
    assert np.allclose(got, np.array(rows), rtol=1e-8, atol=1e-9)


def test_three_proteins_a_third_of_a_period_apart() -> None:
    """With the parameters of Fig. 1c the steady state is unstable (Box 1) and
    the solution is a sustained oscillation in which the three genes do the
    same thing a third of a period apart, in the order of repression."""
    spec = get("PM-068")
    d = {p.name: p.default for p in spec.params}
    assert analytic.repressilator_unstable(d["alpha"], d["alpha0"], d["beta"], d["hill"])
    first = simulate("PM-068", max_time=600.0)
    period = first.scalars["period"]
    assert first.scalars["maxima_p_lacI"] >= 10
    # start on the limit cycle and record two periods exactly, 100 rows per period
    on_cycle = [float(first.series[name][-1]) for name in first.series]
    run = simulate("PM-068", initial=on_cycle, max_time=2.0 * period)
    assert run.scalars["period"] == pytest.approx(period, rel=1e-7)
    p1, p2, p3 = (run.series[name] for name in ("p_lacI", "p_tetR", "p_cI"))
    assert np.allclose(p1[100:], p1[:101], rtol=1e-6)                 # periodic
    # 100 rows per period: a third of a period is 33.33 rows, so compare by interpolation
    rows = np.arange(201.0)
    def shifted(series: np.ndarray, by: float) -> np.ndarray:
        from scipy.interpolate import CubicSpline
        return np.asarray(CubicSpline(rows, series)(rows[:100] + by))
    # LacI represses tetR and TetR represses cI: CI follows LacI, and TetR follows CI
    assert np.allclose(shifted(p3, 100.0 / 3.0), p1[:100], rtol=2e-4, atol=1e-4)
    assert np.allclose(shifted(p2, 200.0 / 3.0), p1[:100], rtol=2e-4, atol=1e-4)
    # the levels swing by far more than a factor of ten
    assert run.scalars["last_peak_p_lacI"] > 10 * run.scalars["last_trough_p_lacI"]


def test_statements_about_figure_1b() -> None:
    """What Box 1 says about the border between the stable and unstable regions.

    * n = 2, alpha0 = 0 (curve B): for a given alpha the state is unstable only
      for beta inside a bounded interval, which widens with alpha.
    * n = 2.1 (curve A): for large enough alpha no limit on beta remains.
    * alpha0 / alpha = 1e-3 (curve C): the unstable region is inside that of
      curve B and closes again at large alpha, where alpha0 is comparable to 1.
    Each statement is checked on the printed condition and, at the points
    named, on the eigenvalues.
    """
    betas = np.logspace(-4, 4, 161)
    def unstable_betas(alpha: float, alpha0: float, n: float) -> np.ndarray:
        return np.array([analytic.repressilator_unstable(alpha, alpha0, float(b), n) for b in betas])
    widths = []
    for alpha in (10.0, 100.0, 1000.0):
        mask = unstable_betas(alpha, 0.0, 2.0)
        assert mask.any() and not mask[0] and not mask[-1]            # bounded on both sides
        inside = np.flatnonzero(mask)
        assert np.all(np.diff(inside) == 1)                           # one interval
        widths.append(inside.size)
    assert widths[0] < widths[1] < widths[2]
    assert unstable_betas(1e4, 0.0, 2.1).all()                         # curve A: no limit left
    assert not unstable_betas(1e4, 0.0, 2.0).all()
    # curve C lies inside curve B, and closes at large alpha
    for alpha in (10.0, 100.0, 1000.0, 1e4):
        leaky, tight = unstable_betas(alpha, 1e-3 * alpha, 2.0), unstable_betas(alpha, 0.0, 2.0)
        assert not np.any(leaky & ~tight)
    assert unstable_betas(100.0, 0.1, 2.0).any() and not unstable_betas(1e4, 10.0, 2.0).any()
    assert _leading(1e4, 10.0, 1.0, 2.0).real < 0 < _leading(1e4, 0.0, 1.0, 2.0).real
    assert _leading(100.0, 0.1, 1.0, 2.0).real > 0
