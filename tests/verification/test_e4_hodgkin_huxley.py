"""Verification of the Hodgkin-Huxley model (PM-069) against Hodgkin and Huxley,
'A quantitative description of membrane current and its application to
conduction and excitation in nerve', J. Physiol. 117, 500 (1952).  Equation,
table, figure and page numbers below are that paper's.  As in the paper V is
measured from the resting potential with depolarisation negative, and units
are mV, msec, µA/cm², mmho/cm², µF/cm²."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from unde import analytic, simulate

Vec = NDArray[np.float64]

#: Table 3, column 'value chosen'
G_NA, G_K, G_L, V_NA, V_K, V_L, C_M = 120.0, 36.0, 0.3, -115.0, 12.0, -10.613, 1.0


def _rates(v: float) -> tuple[float, float, float, float, float, float]:
    """Eqs. 12, 13, 20, 21, 23, 24 as printed, in scalar arithmetic.  The two
    expressions of the form x / (exp(x) - 1) are 0/0 at V = -10 and V = -25; their
    limit there is 1."""
    def ratio(x: float) -> float:
        return 1.0 if x == 0.0 else x / (math.exp(x) - 1.0)

    alpha_n = 0.1 * ratio((v + 10.0) / 10.0)
    beta_n = 0.125 * math.exp(v / 80.0)
    alpha_m = ratio((v + 25.0) / 10.0)
    beta_m = 4.0 * math.exp(v / 18.0)
    alpha_h = 0.07 * math.exp(v / 20.0)
    beta_h = 1.0 / (math.exp((v + 30.0) / 10.0) + 1.0)
    return alpha_n, beta_n, alpha_m, beta_m, alpha_h, beta_h


def _steady(v: float) -> tuple[float, float, float]:
    """(m, h, n) at their steady values for the potential v."""
    an, bn, am, bm, ah, bh = _rates(v)
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


def _reference(temperature: float, depolarisation: float, held: bool = False,
               t_end: float = 30.0) -> dict[str, Any]:
    """Eq. 26 with Eqs. 7, 15, 16, written independently of the engine and
    integrated with SciPy's LSODA; returns the solution and the measurements
    of Table 4 taken from it on a grid of 20 000 points per msec."""
    phi = 3.0 ** ((temperature - 6.3) / 10.0)

    def f(t: float, y: Vec) -> list[float]:
        v, m, h, n = (float(x) for x in y)
        an, bn, am, bm, ah, bh = _rates(v)
        dv = -(G_K * n ** 4 * (v - V_K) + G_NA * m ** 3 * h * (v - V_NA) + G_L * (v - V_L)) / C_M
        return [dv, phi * (am * (1 - m) - bm * m), phi * (ah * (1 - h) - bh * h),
                phi * (an * (1 - n) - bn * n)]

    v0 = -depolarisation
    sol = solve_ivp(f, (0.0, t_end), [v0, *_steady(v0 if held else 0.0)], method="LSODA",
                    rtol=1e-11, atol=1e-13, dense_output=True, max_step=0.01)
    t = np.linspace(0.0, t_end, round(t_end * 20000) + 1)
    y = sol.sol(t)
    v = y[0]
    g = G_NA * y[1] ** 3 * y[2] + G_K * y[3] ** 4 + G_L
    peak = int(v.argmin())
    above_20 = np.flatnonzero(v[:peak] > -20.0)
    back = peak + int(np.flatnonzero(v[peak:] >= 0.0)[0])       # end of the falling phase
    again = back + 1 + np.flatnonzero(v[back + 1:] <= 0.0)     # end of the positive phase
    slopes = -np.array([f(0.0, y[:, i])[0] for i in range(0, peak, 2)])
    return {
        "sol": sol, "f": f,
        "height": float(-v[peak]), "positive": float(v[peak:].max()), "conductance": float(g.max()),
        "rising": float(t[peak] - t[above_20[-1]]) if above_20.size else math.nan,
        "falling": float(t[back] - t[peak]),
        "positive_duration": float(t[again[0]] - t[back]) if again.size else math.nan,
        "interval": float(t[int(g.argmax())] - t[peak]),
        "rate": float(slopes.max()),
    }


def test_hodgkin_huxley_matches_independent_integration() -> None:
    """The engine against an independent integration of Eq. 26 for the action
    potential after a 15 mV depolarisation at 6.3 °C (Fig. 12) and at 18.5 °C
    (Fig. 14).

    The reference uses scalar arithmetic, the rate expressions typed from the
    paper, and SciPy's LSODA; the engine an explicit Runge-Kutta method.  Both
    run at relative tolerance 1e-10 or tighter; 1e-6 mV is allowed on a swing of
    100 mV at all 201 output times, and 1e-8 on m, h and n."""
    for temperature, t_end in ((6.3, 25.0), (18.5, 6.0)):
        r = simulate("PM-069", temperature=temperature, max_time=t_end)
        ref = _reference(temperature, 15.0, t_end=t_end)
        y = ref["sol"].sol(r.t)
        assert r.t.size == 201 and r.stop_reason == "time-limit"
        assert np.max(np.abs(r.series["depolarisation"] + y[0])) < 1e-6
        for i, name in ((1, "m"), (2, "h"), (3, "n")):
            assert np.max(np.abs(r.series[name] - y[i])) < 1e-8
        g = G_NA * y[1] ** 3 * y[2] + G_K * y[3] ** 4 + G_L
        assert np.max(np.abs(r.series["conductance"] - g)) < 1e-6


#: Table 4, the six membrane action potentials: (temperature, depolarisation,
#: held), then the printed columns: spike height (mV), amplitude of positive
#: phase (mV), peak conductance (mmho/cm²), duration of rising phase 20 mV to
#: peak (msec), duration of falling phase peak to V = 0 (msec), duration of
#: positive phase (msec), interval from peak of potential to peak of
#: conductance (msec), maximum rate of rise (V/sec).  None: the table has a dash.
TABLE_4: tuple[tuple[tuple[float, float, bool], tuple[float | None, ...]], ...] = (
    ((18.5, 15.0, False), (96.8, 10.5, 30.7, 0.275, 0.61, 5.09, 0.012, 564.0)),
    ((6.3, 100.0, False), (108.8, None, 45.5, None, None, None, 0.16, None)),
    ((6.3, 90.0, False), (108.5, None, 44.8, None, None, None, 0.15, None)),
    ((6.3, 15.0, False), (105.4, 11.2, 37.0, 0.59, 2.21, 14.15, 0.15, 311.0)),
    ((6.3, 7.0, False), (102.1, None, 33.4, 0.62, None, None, 0.16, 277.0)),
    ((6.3, -30.0, True), (112.1, 11.2, 53.4, 0.50, 2.54, 14.4, 0.14, 414.0)),
)
#: one unit of the last printed digit of each column
LAST_DIGIT = (0.1, 0.1, 0.1, 0.01, 0.01, 0.1, 0.01, 1.0)
#: Printed entries that a modern integration misses by more than one unit of
#: their last digit (row, column): computed 96.92 for 96.8; 5.103 for 5.09;
#: 0.0041 for 0.012; 14.217 for 14.15.  They are not asserted; see
#: docs/REGISTRY_ISSUES.md, section 10.A.
NOT_REPRODUCED = {(0, 0), (0, 5), (0, 6), (3, 5)}


def test_hodgkin_huxley_table_4_action_potentials() -> None:
    """Published numbers.  Table 4, 'Characteristics of calculated action
    potentials': the six membrane action potentials (the propagated one is not
    implemented).  The last row is the anode break of p. 536: 'V = +30 mV, and
    m, n and h have their steady state values for V = +30 mV, when t = 0'.

    The authors integrated by hand (p. 523, steps of 0.01 to 1 msec).  A printed
    entry counts as reproduced when the value computed here is within one unit of
    its last printed digit.  31 of the 35 printed entries are; the four that are
    not are listed in NOT_REPRODUCED above and are not asserted.

    The engine's own scalars give five of the eight columns and are compared
    with the table directly; the three durations are measured on the independent
    integration, which the engine matches (previous test).  The engine finds a
    maximum by a parabola through eight samples of each solver step; its values
    must agree with the finely sampled reference to 1e-5 of their size
    (times: to two steps of the reference's grid)."""
    units = list(LAST_DIGIT)
    reproduced = 0
    for row, ((temperature, depolarisation, held), printed) in enumerate(TABLE_4):
        ref = _reference(temperature, depolarisation, held)
        s = simulate("PM-069", temperature=temperature, initial_depolarisation=depolarisation,
                     initial_gates="initial-potential" if held else "resting", max_time=30.0).scalars
        engine = (s["spike_height"], s["positive_phase"], s["peak_conductance"], None, None, None,
                  s["peak_conductance_time"] - s["spike_time"], s["max_rate_of_rise"])
        computed = (ref["height"], ref["positive"], ref["conductance"], ref["rising"], ref["falling"],
                    ref["positive_duration"], ref["interval"], ref["rate"])
        for col, value in enumerate(printed):
            if engine[col] is not None:
                if col == 6:   # a difference of two times, each on the reference's grid of 5e-5 msec
                    assert engine[col] == pytest.approx(computed[col], abs=1e-4), (row, col)
                else:
                    assert engine[col] == pytest.approx(computed[col], rel=1e-5), (row, col)
            if value is None or (row, col) in NOT_REPRODUCED:
                continue
            assert computed[col] == pytest.approx(value, abs=units[col]), (row, col)
            reproduced += 1
    assert reproduced == 31


def test_hodgkin_huxley_threshold_of_fig_12() -> None:
    """Published result.  Fig. 12, upper family: 'solutions of eqn. (26) for
    initial depolarizations of 90, 15, 7 and 6 mV'; the first three are action
    potentials of about 100 mV, the 6 mV one is 'a stimulus just below
    threshold' (p. 525); p. 530: the threshold is 'shown by Fig. 12A to be about
    6 mV'.  The 7 mV spike comes later than the 15 mV one, which comes later
    than the 90 mV one."""
    runs = {d: simulate("PM-069", initial_depolarisation=d, max_time=25.0).scalars
            for d in (6.0, 7.0, 15.0, 90.0)}
    assert runs[6.0]["spike_height"] < 10.0            # never rises far above the 6 mV it starts at
    for d in (7.0, 15.0, 90.0):
        assert 100.0 < runs[d]["spike_height"] < 110.0
    assert runs[90.0]["spike_time"] < runs[15.0]["spike_time"] < runs[7.0]["spike_time"]
    # the threshold lies between 6 and 7 mV: bisect it with the independent integration
    low, high = 6.0, 7.0
    for _ in range(12):
        mid = 0.5 * (low + high)
        if _reference(6.3, mid, t_end=25.0)["height"] > 50.0:
            high = mid
        else:
            low = mid
    for d, fires in ((low, False), (high, True)):
        height = simulate("PM-069", initial_depolarisation=d, max_time=25.0).scalars["spike_height"]
        assert (height > 50.0) is fires


def test_hodgkin_huxley_resting_state() -> None:
    """Exact case.  At rest (V = 0, m, h, n at alpha / (alpha + beta)) nothing
    changes when the ionic currents cancel.  Table 3 says V_l was 'chosen to
    make the total ionic current zero at the resting potential'; that value is
    computed here from the printed equations (-10.599 mV) and the engine must
    then stay exactly at rest.  With the printed -10.613 the membrane settles
    0.004 µA/cm² / 0.677 mmho/cm² = 0.006 mV away instead."""
    m, h, n = _steady(0.0)
    gates = analytic.hodgkin_huxley_steady_gates(0.0)
    assert (gates["m"], gates["h"], gates["n"]) == pytest.approx((m, h, n), rel=1e-12)
    exact = -(G_K * n ** 4 * V_K + G_NA * m ** 3 * h * V_NA) / G_L
    assert analytic.hodgkin_huxley_leak_potential() == pytest.approx(exact, rel=1e-12)
    assert exact == pytest.approx(-10.599, abs=5e-4)

    r = simulate("PM-069", initial_depolarisation=0.0, V_l=exact, max_time=50.0)
    assert np.max(np.abs(r.series["depolarisation"])) < 1e-10
    assert np.max(np.abs(r.series["m"] - m)) < 1e-12
    assert np.max(np.abs(r.series["n"] - n)) < 1e-12

    printed = simulate("PM-069", initial_depolarisation=0.0, max_time=200.0)
    conductance = G_NA * m ** 3 * h + G_K * n ** 4 + G_L
    # first-order estimate of the shift; the slope conductance differs from the chord one
    assert abs(printed.series["depolarisation"][-1]) < 3 * G_L * abs(V_L - exact) / conductance
    assert abs(printed.series["depolarisation"][-1]) > 1e-4


def test_hodgkin_huxley_passive_membrane_closed_form() -> None:
    """Closed form.  Without sodium and potassium conductance Eq. 26 is
    C_M dV/dt = I - g_l (V - V_l), so V(t) = V_inf + (V(0) - V_inf) exp(-g_l t / C_M)
    with V_inf = V_l + I / g_l."""
    g_l, c_m, current, v_l, depol = 0.4, 1.5, -3.0, -10.613, 20.0
    r = simulate("PM-069", g_Na=0.0, g_K=0.0, g_l=g_l, C_M=c_m, current=current, V_l=v_l,
                 initial_depolarisation=depol, max_time=30.0)
    level = v_l + current / g_l
    v = level + (-depol - level) * np.exp(-g_l * r.t / c_m)
    assert np.max(np.abs(r.series["depolarisation"] + v)) < 1e-9
    assert np.max(np.abs(r.series["conductance"] - g_l)) < 1e-12


def test_hodgkin_huxley_clamped_gates_closed_form() -> None:
    """Closed form.  With the potential held fixed (the voltage clamp from
    which the equations were built) each of m, h and n relaxes exponentially,
    Eqs. 8-10, 17-18: x(t) = x_inf - (x_inf - x_0) exp(-t / tau) with
    x_inf = alpha / (alpha + beta), tau = 1 / (alpha + beta), from the resting
    values, both taken at the clamped potential; at another temperature tau is
    divided by 3^((T - 6.3) / 10).  A membrane capacity of 1e15 µF/cm² holds
    the potential (an ionic current below 2e4 µA/cm² for 20 msec moves it by
    less than 4e-10 mV); 1e-9 is allowed on m, h, n."""
    # 25 mV and 10 mV are the potentials at which alpha_m and alpha_n are printed as 0/0
    for temperature, depol in ((6.3, 60.0), (16.3, 25.0), (6.3, 10.0), (6.3, -20.0)):
        phi = 3.0 ** ((temperature - 6.3) / 10.0)
        r = simulate("PM-069", C_M=1e15, initial_depolarisation=depol, temperature=temperature,
                     max_time=20.0)
        assert np.max(np.abs(r.series["depolarisation"] - depol)) < 1e-8
        an, bn, am, bm, ah, bh = _rates(-depol)
        start = dict(zip("mhn", _steady(0.0), strict=True))
        for name, alpha, beta in (("m", am, bm), ("h", ah, bh), ("n", an, bn)):
            level = alpha / (alpha + beta)
            curve = level - (level - start[name]) * np.exp(-phi * (alpha + beta) * r.t)
            assert np.max(np.abs(r.series[name] - curve)) < 1e-9
            start[name + "_curve"] = curve  # type: ignore[assignment]
        g = G_NA * np.asarray(start["m_curve"]) ** 3 * np.asarray(start["h_curve"]) \
            + G_K * np.asarray(start["n_curve"]) ** 4 + G_L
        assert np.max(np.abs(r.series["conductance"] - g)) < 1e-6


def test_hodgkin_huxley_temperature_rule() -> None:
    """Exact relation stated by the source, p. 523: multiplying all rate
    constants by phi = 3^((T' - 6.3) / 10) gives the same result as 'calculating
    the action potential at 6.3 °C with a membrane capacity of phi C_M µF/cm²,
    the unit of time being 1/phi msec'.  The engine at 18.5 °C must therefore
    equal the engine at 6.3 °C with capacity phi and the time axis stretched by
    phi (phi = 3.82; the paper rounds it to 3.84 on p. 526)."""
    phi = 3.0 ** ((18.5 - 6.3) / 10.0)
    assert phi == pytest.approx(3.82, abs=0.005)
    warm = simulate("PM-069", temperature=18.5, max_time=6.0)
    cold = simulate("PM-069", temperature=6.3, C_M=phi, max_time=6.0 * phi)
    assert np.allclose(cold.t, warm.t * phi, rtol=1e-12)
    for name in ("depolarisation", "m", "h", "n", "conductance"):
        assert np.max(np.abs(warm.series[name] - cold.series[name])) < 1e-6
    # tracked maxima: found by a parabola through samples, good to 1e-5 of their size
    assert warm.scalars["spike_height"] == pytest.approx(cold.scalars["spike_height"], rel=1e-5)
    assert warm.scalars["spike_time"] * phi == pytest.approx(cold.scalars["spike_time"], abs=1e-3)
    # in V/sec the rise is phi times faster when warm
    assert warm.scalars["max_rate_of_rise"] == pytest.approx(phi * cold.scalars["max_rate_of_rise"], rel=1e-5)
