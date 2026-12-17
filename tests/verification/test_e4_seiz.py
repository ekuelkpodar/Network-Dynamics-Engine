"""The SEIZ model (PM-165) against its source: Jin, Dougherty, Saraf, Cao,
Ramakrishnan, 'Epidemiological modeling of news and rumors on Twitter',
SNA-KDD 2013.  Equation and table numbers are that paper's.

The source prints no parameter value and no curve that could be compared (its
results are fits to tweet counts that are not published), so the checks are
of the equations themselves: conservation and the signs of the flows of
Eq. 2; two special cases in which Eq. 2 reduces to a logistic equation with a
known solution; the source's own numerical method (forward Euler with a step
of at most 0.05, Section 4.4), written here independently; and the ratio of
Eq. 3.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.models import get

GENERAL = {"contact_rate": 1.3, "skeptic_contact_rate": 0.7, "exposed_contact_rate": 0.4,
           "incubation_rate": 0.15, "adoption_probability": 0.3, "skeptic_probability": 0.6,
           "susceptible_0": 900.0, "exposed_0": 30.0, "infected_0": 50.0, "skeptic_0": 20.0}
NAMES = ("susceptible", "exposed", "infected", "skeptic")


def _table(run: Any) -> NDArray[np.float64]:
    return np.column_stack([run.series[name] for name in NAMES])


def _euler(p: dict[str, float], end: float, dt: float) -> NDArray[np.float64]:
    """Eq. 2a-2d advanced by forward Euler, written out term by term."""
    s, e, i, z = p["susceptible_0"], p["exposed_0"], p["infected_0"], p["skeptic_0"]
    n = s + e + i + z
    beta, b, rho, eps = p["contact_rate"], p["skeptic_contact_rate"], p["exposed_contact_rate"], p["incubation_rate"]
    prob, ell = p["adoption_probability"], p["skeptic_probability"]
    for _ in range(round(end / dt)):
        ds = -beta * s * i / n - b * s * z / n
        de = (1 - prob) * beta * s * i / n + (1 - ell) * b * s * z / n - rho * e * i / n - eps * e
        di = prob * beta * s * i / n + rho * e * i / n + eps * e
        dz = ell * b * s * z / n
        s, e, i, z = s + dt * ds, e + dt * de, i + dt * di, z + dt * dz
    return np.array([s, e, i, z])


def test_population_is_conserved_and_flows_have_the_signs_of_eq_2() -> None:
    """The four right-hand sides of Eq. 2 add up to zero ('N is a constant',
    Section 4.3); S can only fall, I and Z can only rise; in the end nobody is
    susceptible or exposed."""
    run = simulate("PM-165", max_time=200.0, **GENERAL)
    table = _table(run)
    assert np.allclose(table.sum(axis=1), 1000.0, rtol=0, atol=1e-7)
    assert run.scalars["population"] == 1000.0
    assert np.all(np.diff(table[:, 0]) <= 0) and np.all(np.diff(table[:, 2]) >= 0)
    assert np.all(np.diff(table[:, 3]) >= 0) and np.all(table > -1e-9)
    assert table[-1, 0] < 1e-6 and table[-1, 1] < 1e-6
    assert run.scalars["peak_exposed"] == table[:, 1].max() > 30.0
    assert run.scalars["final_infected_share"] == pytest.approx(table[-1, 2] / 1000.0)
    # no randomness: another seed gives the same numbers
    assert np.array_equal(_table(simulate("PM-165", max_time=200.0, seed=9, **GENERAL)), table)
    # without anyone infected or skeptic nothing happens (every term of Eq. 2 has I, Z or E)
    still = _table(simulate("PM-165", max_time=50.0, infected_0=0.0, skeptic_0=0.0, exposed_0=0.0))
    assert np.all(still == [980.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("ell", [1.0, 0.6, 0.25])
def test_skeptics_follow_a_logistic_curve_without_infected_contact(ell: float) -> None:
    """beta = 0: Eqs. 2a and 2d contain S and Z only, Z + l S is constant, and Z
    follows dZ/dt = (b C / N) Z (1 - Z / C) with C = Z(0) + l S(0).  The
    exposed and infected numbers do not enter, whatever rho and epsilon."""
    p = {**GENERAL, "contact_rate": 0.0, "skeptic_probability": ell}
    run = simulate("PM-165", max_time=60.0, **p)
    t, table = run.t, _table(run)
    z = analytic.seiz_skeptic_logistic(t, 0.7, ell, 900.0, 20.0, 1000.0)
    assert np.allclose(table[:, 3], z, rtol=1e-8, atol=1e-8)
    assert np.allclose(table[:, 0], (20.0 + ell * 900.0 - z) / ell, rtol=1e-8, atol=1e-7)
    assert np.allclose(table[:, 1] + table[:, 2], 1000.0 - table[:, 0] - table[:, 3], rtol=0, atol=1e-7)
    # in the long run every susceptible individual has become a skeptic (share l) or exposed
    late = _table(simulate("PM-165", max_time=600.0, **p))[-1]
    assert late[3] == pytest.approx(20.0 + ell * 900.0, rel=1e-9) and late[0] < 1e-6
    # the closed form solves its equation (checked by differences, independently of the engine)
    fine = np.linspace(0.0, 60.0, 600001)
    zf = analytic.seiz_skeptic_logistic(fine, 0.7, ell, 900.0, 20.0, 1000.0)
    c = 20.0 + ell * 900.0
    slope = np.gradient(zf, fine)[1:-1]
    # absolute tolerance: a difference of two numbers near 1000 over a step of 1e-4 is only
    # known to about 1e-13 / 1e-4 = 1e-9; 1e-7 leaves a margin (the slopes are up to 160)
    assert np.allclose(slope, 0.7 * c / 1000.0 * zf[1:-1] * (1 - zf[1:-1] / c), rtol=1e-6, atol=1e-7)


def test_adoption_is_logistic_when_everyone_adopts_at_once() -> None:
    """p = 1 and neither skeptics nor exposed individuals: Eq. 2 is
    dI/dt = beta S I / N with S + I = N, the logistic equation, whose solution
    is I = N I0 e^(beta t) / (S0 + I0 e^(beta t))."""
    run = simulate("PM-165", max_time=25.0, contact_rate=0.8, adoption_probability=1.0,
                   susceptible_0=4990.0, infected_0=10.0, skeptic_0=0.0, exposed_0=0.0)
    t, table = run.t, _table(run)
    by_hand = 5000.0 * 10.0 * np.exp(0.8 * t) / (4990.0 + 10.0 * np.exp(0.8 * t))
    assert np.allclose(table[:, 2], by_hand, rtol=1e-8)
    assert np.allclose(analytic.seiz_adoption_logistic(t, 0.8, 4990.0, 10.0), by_hand, rtol=1e-12)
    assert np.all(table[:, 1] == 0.0) and np.all(table[:, 3] == 0.0)
    # half the population at t = ln(S0 / I0) / beta
    half = np.log(499.0) / 0.8
    assert np.interp(half, t, table[:, 2]) == pytest.approx(2500.0, rel=2e-3)


def test_forward_euler_of_the_source_converges_to_the_engine() -> None:
    """Section 4.4: the source integrates with forward Euler, step at most 0.05,
    and finds 'nearly identical solutions' with a Runge-Kutta solver.  The
    Euler solution written here approaches the engine's in proportion to the
    step (first order), and with the source's step differs by under 1%."""
    end = 12.0
    run = simulate("PM-165", max_time=end, **GENERAL)
    final = _table(run)[-1]
    errors = [float(np.abs(_euler(GENERAL, end, dt) - final).max()) for dt in (0.05, 0.025, 0.0125, 0.00625)]
    assert errors[0] < 0.01 * 1000.0
    ratios = [errors[k] / errors[k + 1] for k in range(3)]
    assert all(1.8 < r < 2.2 for r in ratios)
    # Richardson: two Euler runs extrapolated to step 0 agree with the engine far better
    extrapolated = 2 * _euler(GENERAL, end, 0.00625) - _euler(GENERAL, end, 0.0125)
    assert np.abs(extrapolated - final).max() < 0.02 * errors[3]
    # default parameters as well
    defaults = {p.name: float(str(p.default)) for p in get("PM-165").params}
    assert np.abs(_euler(defaults, 20.0, 0.001) - _table(simulate("PM-165", max_time=20.0))[-1]).max() < 0.5


def test_exposed_ratio_of_eq_3() -> None:
    """R_SI = [(1 - p) beta + (1 - l) b] / (rho + epsilon), Eq. 3."""
    run = simulate("PM-165", max_time=5.0, **GENERAL)
    by_hand = (0.7 * 1.3 + 0.4 * 0.7) / (0.4 + 0.15)
    assert run.scalars["exposed_ratio"] == pytest.approx(by_hand, rel=1e-12)
    assert analytic.seiz_exposed_ratio(1.3, 0.7, 0.4, 0.15, 0.3, 0.6) == pytest.approx(by_hand, rel=1e-12)
    # the ratios of Table 4 are ratios of the same effective rates: with any values that
    # give b l / (beta p) = 3.1e5 and b (1 - l) / (beta (1 - p)) = 1.0e4, R_SI follows
    beta, p, ell = 1.0, 0.5, 0.2
    b = 3.1e5 * beta * p / ell
    assert b * ell / (beta * p) == pytest.approx(3.1e5)
    assert analytic.seiz_exposed_ratio(beta, b, 1.0, 7.8, p, ell) == pytest.approx(
        ((1 - p) * beta + (1 - ell) * b) / 8.8)
    with pytest.raises(ValueError, match="must be positive"):
        analytic.seiz_exposed_ratio(1.0, 1.0, 0.0, 0.0, 0.5, 0.5)
    assert "exposed_ratio" not in simulate("PM-165", max_time=5.0, exposed_contact_rate=0.0,
                                           incubation_rate=0.0).scalars
