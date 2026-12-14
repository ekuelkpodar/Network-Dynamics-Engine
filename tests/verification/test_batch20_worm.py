"""The two-factor worm model (PM-100) against its source: Zou, Gong and
Towsley, 'Code Red worm propagation modeling and analysis', CCS 2002.
Equation and figure numbers are that paper's.

The engine integrates Eq. (17).  It is compared with results it does not use
to advance the state: closed-form solutions of the limits the source names
(the simple epidemic model, Eq. 1; the Kermack-McKendrick model, Eq. 5, with
the threshold of Eq. 6), closed forms of two further limits (own algebra from
the source's equations), the condition for the peak of the infectious hosts
(Eq. 18), a classical Runge-Kutta integration written out here, and values
read from the source's Fig. 7.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from unde import analytic, simulate
from unde.models import get

N = 1_000_000.0
NAMES = ("susceptible", "infectious", "removed_infectious", "removed_susceptible")


def _state(run: Any) -> np.ndarray:
    return np.column_stack([run.series[n] for n in NAMES])


def test_simple_epidemic_limit_is_the_logistic_curve() -> None:
    """Section 6: 'The classical simple epidemic model (1) can be derived from
    the two-factor worm model (17) by simply setting eta = 0, gamma = 0 and
    mu = 0.'  Eq. (1) has the logistic curve as its solution."""
    run = simulate("PM-100", sensitivity=0.0, removal_rate=0.0, immunisation_rate=0.0, max_time=40.0)
    exact = analytic.worm_simple_epidemic(run.t, N, 1.0, 0.8)
    assert exact[0] == 1.0 and exact[-1] == pytest.approx(N, rel=1e-6)
    assert np.max(np.abs(run.series["infected"] - exact) / exact) < 1e-8
    assert np.max(np.abs(run.series["infectious"] - exact) / exact) < 1e-8
    # the comparison curve the model reports is the same solution, whatever the other parameters
    full = simulate("PM-100", max_time=40.0)
    assert np.max(np.abs(full.series["simple_epidemic"] - exact) / exact) < 1e-8
    assert np.all(run.series["removed_susceptible"] == 0) and np.all(run.series["removed_infectious"] == 0)
    # Eq. (3): the curve is unchanged by a half turn about the point where J = S = N/2
    half = np.log(N - 1.0) / 0.8
    t = np.linspace(0.0, half, 50)
    assert np.allclose(analytic.worm_simple_epidemic(half + t, N, 1.0, 0.8),
                       N - analytic.worm_simple_epidemic(half - t, N, 1.0, 0.8), rtol=1e-12)


@pytest.mark.parametrize("driver", ["infected", "infectious"])
def test_no_removal_closed_form_with_immunisation(driver: str) -> None:
    """gamma = 0 and eta = 0 with immunisation of susceptible hosts (Eqs. 8 and
    15): S + (1 + mu/beta) J is constant and J follows a logistic curve that
    ends below N (own algebra).  Without removal J = I, so both readings of
    the immunisation term give the same curve."""
    run = simulate("PM-100", hosts=5000.0, infectious_0=3.0, infection_rate=0.5, immunisation_rate=0.2,
                   sensitivity=0.0, removal_rate=0.0, immunisation_driver=driver, max_time=60.0)
    exact = analytic.worm_no_removal_infected(run.t, 5000.0, 3.0, 0.5, 0.2)
    assert np.max(np.abs(run.series["infected"] - exact) / exact) < 1e-8
    q = run.series["removed_susceptible"]
    assert np.allclose(q, 0.2 / 0.5 * (exact - 3.0), rtol=1e-8, atol=1e-8)
    # the final size: all hosts are infected or immunised, J = C/k with k = 1.4, C = 4997 + 1.4 * 3
    assert run.scalars["final_infected"] == pytest.approx((4997.0 + 4.2) / 1.4, rel=1e-8)
    assert run.scalars["final_susceptible"] < 1e-6


def test_kermack_mckendrick_limit_and_threshold_of_eq_6() -> None:
    """Section 6: with a constant infection rate and Q = 0 the model is the
    Kermack-McKendrick model, Eq. (5).  Its classical invariant is
    S = S0 exp(-beta R / gamma); Eq. (6): dI/dt > 0 if and only if S > rho =
    gamma / beta, and no outbreak when S(0) < rho."""
    p = {"hosts": 20_000.0, "infectious_0": 5.0, "infection_rate": 0.6, "removal_rate": 0.25,
         "sensitivity": 0.0, "immunisation_rate": 0.0}
    run = simulate("PM-100", max_time=300.0, **p)
    s, i, r, q = _state(run).T
    assert np.all(q == 0)
    assert np.allclose(s, analytic.worm_susceptible_given_removed(r, 19_995.0, 20_000.0, 0.6, 0.25), rtol=1e-8)
    assert np.max(np.abs(s + i + r - 20_000.0)) < 1e-6
    rho = 0.25 / (0.6 / 20_000.0)
    assert analytic.worm_peak_susceptible(0.0, 20_000.0, 0.6, 0.25, 0.0) == pytest.approx(rho)
    growing = np.diff(i) > 0
    assert np.all(s[:-1][growing] > rho) and np.all(s[1:][~growing] < rho)
    # the final size solves S = S0 exp(-(N - S)/rho) once no infectious host is left
    assert i[-1] < 1e-6 and s[-1] == pytest.approx(19_995.0 * np.exp(-(20_000.0 - s[-1]) / rho), rel=1e-7)
    # below the threshold: S(0) < rho, the infectious hosts only decline
    none = simulate("PM-100", max_time=100.0, **{**p, "removal_rate": 0.7})
    assert none.scalars["initial_growth_rate"] < 0
    assert np.all(np.diff(none.series["infectious"]) < 0) and none.scalars["peak_time"] == 0.0
    # while S stays near N each infectious host infects beta/(gamma - beta) others in all, so
    # J ends just below I0 gamma / (gamma - beta) = 5 * 0.7 / 0.1 = 35 (own algebra)
    assert 0.99 * 35.0 < none.scalars["final_infected"] < 35.0


def test_infectious_driver_closed_form() -> None:
    """eta = 0 with dQ/dt = mu S I (the reading of Fig. 7): S = S0 exp(-(beta +
    mu) R / gamma) and Q = mu/(beta + mu) (S0 - S) (own algebra)."""
    run = simulate("PM-100", hosts=8000.0, infectious_0=2.0, infection_rate=0.9, removal_rate=0.2,
                   immunisation_rate=0.3, sensitivity=0.0, immunisation_driver="infectious", max_time=200.0)
    s, i, r, q = _state(run).T
    exact = analytic.worm_susceptible_given_removed(r, 7998.0, 8000.0, 0.9, 0.2, 0.3)
    assert np.allclose(s, exact, rtol=1e-8)
    assert np.allclose(q, 0.3 / 1.2 * (7998.0 - s), rtol=1e-8, atol=1e-8)
    assert np.max(np.abs(s + i + r + q - 8000.0)) < 1e-7
    # the printed equation (driven by J = I + R) immunises more and is a different curve
    printed = simulate("PM-100", hosts=8000.0, infectious_0=2.0, infection_rate=0.9, removal_rate=0.2,
                       immunisation_rate=0.3, sensitivity=0.0, max_time=200.0)
    assert printed.scalars["final_removed_susceptible"] > q[-1] + 100.0


@pytest.mark.parametrize("driver", ["infected", "infectious"])
def test_peak_condition_of_eq_18(driver: str) -> None:
    """Eq. (18): dI/dt = [beta(t) S - gamma] I, so the infectious hosts are at
    their maximum when S(tc) = gamma / beta(tc).  The state at the reported
    peak time is found by a second run that ends there."""
    run = simulate("PM-100", immunisation_driver=driver, max_time=80.0)
    tc, top = run.scalars["peak_time"], run.scalars["peak_infectious"]
    at = simulate("PM-100", immunisation_driver=driver, max_time=tc)
    assert at.scalars["final_infectious"] == pytest.approx(top, rel=1e-6)
    need = analytic.worm_peak_susceptible(at.scalars["final_infectious"], N, 0.8, 0.05, 3.0)
    assert at.scalars["final_susceptible"] == pytest.approx(need, rel=2e-3)
    # S falls and the bracket of Eq. (18) changes sign once, there
    for before, sign in ((True, 1.0), (False, -1.0)):
        other = simulate("PM-100", immunisation_driver=driver, max_time=tc + (-1.0 if before else 1.0))
        s, i = other.scalars["final_susceptible"], other.scalars["final_infectious"]
        assert sign * (analytic.worm_infection_rate(i, N, 0.8, 3.0) * s / N - 0.05) > 0
        assert i < top
    assert np.all(np.diff(run.series["susceptible"]) < 0)
    assert np.all(np.diff(run.series["infected"]) > 0)


def _rk4(driver: str, t_end: float, steps: int, p: dict[str, float]) -> np.ndarray:
    """Eq. (17) integrated with the classical fourth-order Runge-Kutta scheme,
    written from the paper and sharing no code with the library."""
    n, beta0, mu = p["N"], p["beta0N"] / p["N"], p["muN"] / p["N"]

    def f(y: np.ndarray) -> np.ndarray:
        s, i, r, _q = y
        beta = beta0 * (1.0 - i / n) ** p["eta"]
        dq = mu * s * ((i + r) if driver == "infected" else i)
        return np.array([-beta * s * i - dq, beta * s * i - p["gamma"] * i, p["gamma"] * i, dq])

    y, h = np.array([n - p["I0"], p["I0"], 0.0, 0.0]), t_end / steps
    for _ in range(steps):
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        k4 = f(y + h * k3)
        y = y + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


@pytest.mark.parametrize("driver", ["infected", "infectious"])
def test_full_model_against_an_independent_integration(driver: str) -> None:
    """Both factors at work, with the source's values (Section 6) and with
    another set: the engine's state at the end against the Runge-Kutta
    integration above (20 000 steps; halving the step changes it by less
    than the tolerance)."""
    source = {"N": N, "I0": 1.0, "beta0N": 0.8, "eta": 3.0, "gamma": 0.05, "muN": 0.06}
    other = {"N": 3000.0, "I0": 30.0, "beta0N": 1.5, "eta": 1.5, "gamma": 0.3, "muN": 0.4}
    for p, t_end in ((source, 80.0), (other, 40.0)):
        run = simulate("PM-100", hosts=p["N"], infectious_0=p["I0"], infection_rate=p["beta0N"],
                       sensitivity=p["eta"], removal_rate=p["gamma"], immunisation_rate=p["muN"],
                       immunisation_driver=driver, max_time=t_end)
        fine, coarse = _rk4(driver, t_end, 20_000, p), _rk4(driver, t_end, 10_000, p)
        assert np.allclose(fine, coarse, rtol=1e-8, atol=1e-8 * p["N"])
        assert np.allclose(_state(run)[-1], fine, rtol=1e-7, atol=1e-8 * p["N"])
        assert np.max(np.abs(_state(run).sum(axis=1) - p["N"])) < 1e-9 * p["N"]
        assert run.series["infection_rate"][-1] == pytest.approx(
            float(analytic.worm_infection_rate(fine[1], p["N"], p["beta0N"], p["eta"])), rel=1e-7)


def test_figure_7_values_are_matched_by_the_infectious_driver() -> None:
    """Fig. 7 (N = 1,000,000, I0 = 1, eta = 3, gamma = 0.05, mu = 0.06/N,
    beta0 = 0.8/N), read from the figure of the paper at 300 dots per inch
    (63 pixels per 10^5 hosts; the curves are about 6 pixels thick, read at
    their centre, so to about 0.03 x 10^5): at the right edge, t = 80, the
    infected hosts J are 8.18 x 10^5 and the hosts removed while susceptible,
    Q, 1.79 x 10^5; the infectious hosts peak at 4.0 x 10^5.

    These are the values of the model with dQ/dt = mu S I.  With the equation
    as printed, dQ/dt = mu S J (Eqs. 15 and 17, the default), J and Q at
    t = 80 differ from the figure by 0.5 x 10^5 (REGISTRY_ISSUES 23.A.3).
    The time of the peak, which the text gives as t = 29, is not checked: the
    time axis of the figure appears to be shifted by one unit."""
    spec = get("PM-100")
    assert spec.param("immunisation_driver").default == "infected"  # the printed equation
    assert [spec.param(n).default for n in ("hosts", "infectious_0", "sensitivity", "removal_rate",
                                            "immunisation_rate", "infection_rate")] == [1e6, 1.0, 3.0, 0.05, 0.06, 0.8]
    figure = simulate("PM-100", immunisation_driver="infectious", max_time=80.0)
    assert figure.scalars["final_infected"] == pytest.approx(8.18e5, abs=0.03e5)
    assert figure.scalars["final_removed_susceptible"] == pytest.approx(1.79e5, abs=0.03e5)
    assert figure.scalars["peak_infectious"] == pytest.approx(4.0e5, abs=0.03e5)
    # points along the curves, read at the figure's abscissa minus the shift of one unit
    for name, points in (("infected", ((19.4, 3.03e5), (27.4, 5.83e5), (39.4, 7.40e5), (59.5, 8.10e5))),
                         ("removed_susceptible", ((19.4, 0.38e5), (23.4, 0.80e5), (35.4, 1.56e5), (51.4, 1.76e5))),
                         ("infectious", ((43.4, 2.93e5), (59.5, 1.60e5), (75.5, 0.78e5)))):
        for t, value in points:
            assert np.interp(t, figure.t, figure.series[name]) == pytest.approx(value, abs=0.06e5), (name, t)
    printed = simulate("PM-100", max_time=80.0)
    assert abs(printed.scalars["final_infected"] - 8.18e5) > 0.5e5
    assert abs(printed.scalars["final_removed_susceptible"] - 1.79e5) > 0.5e5
