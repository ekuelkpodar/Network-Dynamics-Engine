"""Verification of the Ross-Macdonald model (PM-163) against Smith, Battle,
Hay, Barker, Scott, McKenzie, 'Ross, Macdonald, and a theory for the dynamics
and control of mosquito-transmitted pathogens', PLoS Pathogens 8(4), e1002588
(2012).  Box, table and figure numbers are that paper's."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate

FORMS = ("smith-mckenzie", "aron-may", "anderson-may")
PARAMS = {"m": 0.8, "a": 0.25, "b": 0.4, "c": 0.3, "g": 0.1, "v": 9.0, "r": 0.01}


def _box_7(form: str, m: float, a: float, b: float, c: float, g: float, v: float, r: float):  # type: ignore[no-untyped-def]
    """The equations of Box 7, written out form by form."""
    def rhs(t: float, y: np.ndarray) -> list[float]:
        x, z = y
        dx = m * a * b * z * (1 - x) - r * x
        if form == "smith-mckenzie":
            dz = a * c * x * (math.exp(-g * v) - z) - g * z
        elif form == "aron-may":
            dz = a * x * (1 - z) - g * z
        else:
            dz = a * c * x * (1 - z) - g * z
        return [dx, dz]
    return rhs


@pytest.mark.parametrize("form", FORMS)
def test_ross_macdonald_matches_independent_integration(form: str) -> None:
    """The engine's curves are those of the equations of Box 7 integrated by a
    different solver (LSODA) from the same start."""
    run = simulate("PM-163", **PARAMS, form=form, x0=0.02, max_time=1500.0)
    t = np.asarray(run.t)
    ref = solve_ivp(_box_7(form, **PARAMS), (0.0, 1500.0), [0.02, 0.0], method="LSODA", t_eval=t,
                    rtol=1e-11, atol=1e-13)
    assert np.allclose(run.series["infected_humans"], ref.y[0], rtol=0, atol=2e-8)
    assert np.allclose(run.series["infectious_mosquitoes"], ref.y[1], rtol=0, atol=2e-8)
    # the two derived series are the definitions of Box 2: E = m a z and h = m a b z
    z = np.asarray(run.series["infectious_mosquitoes"])
    assert np.allclose(run.series["inoculation_rate"], PARAMS["m"] * PARAMS["a"] * z, rtol=1e-13)
    assert np.allclose(run.series["force_of_infection"], PARAMS["b"] * PARAMS["m"] * PARAMS["a"] * z, rtol=1e-13)


@pytest.mark.parametrize("form", FORMS)
def test_ross_macdonald_threshold_is_r0(form: str) -> None:
    """Below R0 = 1 the infection dies out, above it settles on the steady state
    obtained by hand from the equations; just after a small start it grows at
    the rate of the linearised equations.  For the Smith-McKenzie form R0 is
    the source's formula m a^2 b c e^(-g v) / (g r) and the density of
    mosquitoes at which R0 = 1 is the source's critical density."""
    p = dict(PARAMS)
    a, b, c, g, v, r = (p[k] for k in ("a", "b", "c", "g", "v", "r"))
    if form == "smith-mckenzie":
        assert analytic.ross_macdonald_r0(**p) == pytest.approx(
            p["m"] * a * a * b * c * math.exp(-g * v) / (g * r), rel=1e-14)
        critical = analytic.ross_macdonald_critical_density(a, b, c, g, v, r)
        assert critical == pytest.approx(g * r / (a * a * b * c * math.exp(-g * v)), rel=1e-14)
        assert analytic.ross_macdonald_r0(**{**p, "m": critical}) == pytest.approx(1.0, rel=1e-13)
    per_mosquito = analytic.ross_macdonald_r0(**{**p, "m": 1.0}, form=form)
    for target in (0.8, 3.0):
        m = target / per_mosquito
        assert analytic.ross_macdonald_r0(**{**p, "m": m}, form=form) == pytest.approx(target)
        run = simulate("PM-163", **{**p, "m": m}, form=form, x0=0.3, max_time=40000.0)
        x, z = run.series["infected_humans"][-1], run.series["infectious_mosquitoes"][-1]
        if target < 1:
            assert x < 1e-9 and z < 1e-9
            assert run.scalars["endemic_infected_humans"] == 0.0
            continue
        # steady state by hand: z from dz/dt = 0, then x from dx/dt = 0
        uptake = a if form == "aron-may" else a * c
        ceiling = math.exp(-g * v) if form == "smith-mckenzie" else 1.0
        # (the run is integrated to a relative accuracy of 1e-10 and the rates are below 1 per day)
        assert uptake * x * (ceiling - z) - g * z == pytest.approx(0.0, abs=1e-10)
        assert m * a * b * z * (1 - x) - r * x == pytest.approx(0.0, abs=1e-10)
        assert x == pytest.approx((target - 1) / (target + uptake / g), rel=1e-9)
        assert run.scalars["endemic_infected_humans"] == pytest.approx(x, rel=1e-9)
        assert run.scalars["endemic_infectious_mosquitoes"] == pytest.approx(z, rel=1e-9)
        assert run.scalars["R0"] == pytest.approx(target)
        # early growth: the larger root of (s + r)(s + g) = r g R0
        early = simulate("PM-163", **{**p, "m": m}, form=form, x0=1e-9, max_time=600.0)
        xs, ts = np.asarray(early.series["infected_humans"]), np.asarray(early.t)
        late = slice(120, 200)
        slope = np.polyfit(ts[late], np.log(xs[late]), 1)[0]
        growth = 0.5 * (-(r + g) + math.sqrt((r + g) ** 2 + 4 * r * g * (target - 1)))
        assert slope == pytest.approx(growth, rel=1e-4)


def test_ross_macdonald_inoculation_rate_follows_the_sources_equation() -> None:
    """The source rewrites the Smith-McKenzie form as an equation for the
    inoculation rate E: (1/g) dE/dt = kappa (V - S E) - E, with kappa = c x, the
    vectorial capacity V = m a^2 e^(-g v) / g and the stability index S = a/g.
    The engine's series satisfies it (derivative by central differences)."""
    p = dict(PARAMS)
    # recorded every 0.2 days, a fiftieth of the mosquito lifespan, so that the
    # difference formula below is accurate to about 1e-8 of the derivative
    run = simulate("PM-163", **p, x0=0.02, max_time=40.0)
    t = np.asarray(run.t)
    e = np.asarray(run.series["inoculation_rate"])
    x = np.asarray(run.series["infected_humans"])
    capacity = analytic.ross_macdonald_vectorial_capacity(p["m"], p["a"], p["g"], p["v"])
    assert capacity == pytest.approx(p["m"] * p["a"] ** 2 * math.exp(-p["g"] * p["v"]) / p["g"], rel=1e-14)
    assert run.scalars["vectorial_capacity"] == pytest.approx(capacity, rel=1e-14)
    step = t[1] - t[0]
    # fourth-order central difference on the recorded rows
    de = (-e[4:] + 8 * e[3:-1] - 8 * e[1:-3] + e[:-4]) / (12 * step)
    right = p["g"] * (p["c"] * x[2:-2] * (capacity - p["a"] / p["g"] * e[2:-2]) - e[2:-2])
    assert np.allclose(de, right, rtol=0, atol=1e-7 * np.abs(right).max())
    assert np.abs(right).max() > 1e-4  # the comparison is not between zeros


# Table 2: factor by which R0 falls when a parameter is changed by the
# percentage in the first column.  Columns: m, b, c or 1/r; a; then g for
# v = 10, 15 and 20 days.
TABLE_2 = {
    0.5: (1.5, 2.25, 3.1, 3.7, 4.4),
    1.0: (2.0, 4.00, 7.8, 10.9, 15.2),
    1.5: (2.5, 6.25, 17.0, 28.0, 46.2),
    2.0: (3.0, 9.00, 34.1, 66.5, 129.5),
}


def test_ross_macdonald_effect_sizes_of_table_2() -> None:
    """The formula for R0 reproduces every entry of Table 2 to the printed
    digits: linear in m, b, c and 1/r, quadratic in a.  For the mosquito death
    rate g the table follows Box 8, where the number of mosquitoes per human is
    m = lambda / g for a fixed emergence rate lambda: raising g then also
    lowers m, and the factor is (1 + change)^2 e^(change g v).  The table does
    not state g; all twelve entries for g agree with g = 1/15 per day."""
    base = {"m": 0.5, "a": 0.3, "b": 0.5, "c": 0.2, "g": 1 / 15, "v": 15.0, "r": 0.005}
    r0 = analytic.ross_macdonald_r0(**base)
    for change, (linear, quadratic, *by_latency) in TABLE_2.items():
        factor = 1 + change
        for name in ("m", "b", "c"):
            assert r0 / analytic.ross_macdonald_r0(**{**base, name: base[name] / factor}) == pytest.approx(linear)
        assert r0 / analytic.ross_macdonald_r0(**{**base, "r": base["r"] * factor}) == pytest.approx(linear)
        assert r0 / analytic.ross_macdonald_r0(**{**base, "a": base["a"] / factor}) == pytest.approx(quadratic)
        for v, printed in zip((10.0, 15.0, 20.0), by_latency, strict=True):
            before = analytic.ross_macdonald_r0(**{**base, "v": v})
            after = analytic.ross_macdonald_r0(**{**base, "v": v, "g": base["g"] * factor,
                                                  "m": base["m"] / factor})
            assert abs(before / after - printed) <= 0.05 + 1e-9, (change, v, before / after, printed)
            # with m held fixed instead, the factor is the one of Macdonald's original formula
            fixed = analytic.ross_macdonald_r0(**{**base, "v": v, "g": base["g"] * factor})
            assert before / fixed == pytest.approx(factor * math.exp(change * base["g"] * v))


def test_ross_macdonald_steady_states_of_figure_1() -> None:
    """Fig. 1: for R0 = 5 the epidemic (top left) settles at about 0.68 of the
    humans infected and 0.14 of the mosquitoes infectious; the steady states
    against R0 (top right) reach about 0.83 and 0.155 at R0 = 10.

    Values read off the figure, to about 0.01.  The defaults were chosen so
    that the first pair fits (two free combinations, a c / g and e^(-g v)); the
    second pair then follows without further choice.  Only the Smith-McKenzie
    form fits: with the other mosquito equations no choice gives both pairs."""
    spec_defaults = {"m": 0.5, "a": 0.3, "b": 0.5, "c": 0.2, "g": 1 / 15, "v": 15.0, "r": 0.005}
    assert analytic.ross_macdonald_r0(**spec_defaults) == pytest.approx(5.0, abs=0.05)
    run = simulate("PM-163", max_time=5 * 365.0)
    assert run.scalars["R0"] == pytest.approx(5.0, abs=0.05)
    assert run.series["infected_humans"][-1] == pytest.approx(0.68, abs=0.01)
    assert run.series["infectious_mosquitoes"][-1] == pytest.approx(0.14, abs=0.01)
    # the epidemic of the figure is over after about two years
    two_years = int(np.searchsorted(run.t, 2 * 365.0))
    assert run.series["infected_humans"][two_years] > 0.95 * run.series["infected_humans"][-1]
    # R0 = 10 with more mosquitoes per human (R0 is proportional to m)
    more = simulate("PM-163", m=0.5 * 10 / run.scalars["R0"], max_time=10 * 365.0)
    assert more.scalars["R0"] == pytest.approx(10.0)
    assert more.series["infected_humans"][-1] == pytest.approx(0.83, abs=0.01)
    assert more.series["infectious_mosquitoes"][-1] == pytest.approx(0.155, abs=0.01)
    # the Anderson-May form fitted to the first pair misses the second
    # (z = u x / (1 + u x) gives u = 0.24 for x = 0.68, z = 0.14; then x = 9 / 10.24 at R0 = 10)
    u = 0.14 / (0.68 * (1 - 0.14))
    assert (5 - 1) / (5 + u) > 0.68 + 0.05 and (10 - 1) / (10 + u) > 0.83 + 0.03
