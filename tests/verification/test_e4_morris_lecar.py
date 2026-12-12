"""Verification of the Morris-Lecar model (PM-187) against Morris and Lecar,
'Voltage oscillations in the barnacle giant muscle fiber', Biophys. J. 35, 193
(1981).  Equation and figure numbers below are that paper's.  Parameter sets
are copied from its figure captions; units are mV, msec, µA/cm², mmho/cm²,
µF/cm²."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from unde import analytic, simulate

Vec = NDArray[np.float64]

#: Fig. 9 caption (with V2 = +15, see test_morris_lecar_fig_9_in_and_out_of_oscillation)
FIG_9 = {"g_L": 2.0, "g_Ca": 4.0, "g_K": 8.0, "V_L": -50.0, "V_Ca": 100.0, "V_K": -70.0,
         "lambda_M": 0.1, "lambda_N": 1.0 / 15.0, "V1": 10.0, "V2": 15.0, "V3": -1.0, "V4": 14.5, "C": 20.0}
#: Fig. 6 caption, without the two conductances that differ between its curves
FIG_6 = {"g_L": 2.0, "V_L": -50.0, "V_Ca": 100.0, "V_K": -70.0, "lambda_M": 1.0, "lambda_N": 0.1,
         "V1": 0.0, "V2": 15.0, "V3": 10.0, "V4": 10.0, "C": 20.0}


def _reference(p: dict[str, float], current: float, full: bool) -> Any:
    """Eqs. 1-2 (full) or Eq. 9 (reduced), written independently of the engine."""
    def m_inf(v: float) -> float:
        return 0.5 * (1.0 + math.tanh((v - p["V1"]) / p["V2"]))

    def n_inf(v: float) -> float:
        return 0.5 * (1.0 + math.tanh((v - p["V3"]) / p["V4"]))

    def f(t: float, y: Vec) -> list[float]:
        v = float(y[0])
        m, n = (float(y[1]), float(y[2])) if full else (m_inf(v), float(y[1]))
        dv = (current - p["g_L"] * (v - p["V_L"]) - p["g_Ca"] * m * (v - p["V_Ca"])
              - p["g_K"] * n * (v - p["V_K"])) / p["C"]
        dn = p["lambda_N"] * math.cosh((v - p["V3"]) / (2.0 * p["V4"])) * (n_inf(v) - n)
        if not full:
            return [dv, dn]
        dm = p["lambda_M"] * math.cosh((v - p["V1"]) / (2.0 * p["V2"])) * (m_inf(v) - m)
        return [dv, dm, dn]
    return f, m_inf, n_inf


def test_morris_lecar_matches_independent_integration() -> None:
    """The engine against an independent integration, for the V, N-reduced
    system (Eq. 9, parameters of Fig. 9, I = 300) and for the full system
    (Eqs. 1-2, parameters of Fig. 6 with g_Ca = 6, g_K = 12, I = 50), both
    started at -50 mV with the channels at their steady state.

    The reference uses scalar arithmetic and SciPy's LSODA; the engine an
    explicit Runge-Kutta method.  Both at relative tolerance 1e-10 or tighter;
    1e-6 mV is allowed on values of tens of mV at all 201 output times
    (measured: below 1e-7)."""
    f, m_inf, n_inf = _reference(FIG_9, 300.0, full=False)
    r = simulate("PM-187", max_time=200.0)
    ref = solve_ivp(f, (0.0, 200.0), [-50.0, n_inf(-50.0)], method="LSODA", t_eval=r.t,
                    rtol=1e-12, atol=1e-13)
    assert ref.success and r.t.size == 201 and r.stop_reason == "time-limit"
    assert np.max(np.abs(r.series["V"] - ref.y[0])) < 1e-6
    assert np.max(np.abs(r.series["N"] - ref.y[1])) < 1e-8
    assert np.max(np.abs(r.series["M"] - np.array([m_inf(v) for v in ref.y[0]]))) < 1e-8

    p = {**FIG_6, "g_Ca": 6.0, "g_K": 12.0}
    f, m_inf, n_inf = _reference(p, 50.0, full=True)
    r = simulate("PM-187", **p, current=50.0, calcium_activation="dynamic", max_time=200.0)
    ref = solve_ivp(f, (0.0, 200.0), [-50.0, m_inf(-50.0), n_inf(-50.0)], method="LSODA", t_eval=r.t,
                    rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(r.series["V"] - ref.y[0])) < 1e-6
    assert np.max(np.abs(r.series["M"] - ref.y[1])) < 1e-8
    assert np.max(np.abs(r.series["N"] - ref.y[2])) < 1e-8


def test_morris_lecar_passive_membrane_closed_form() -> None:
    """Closed form.  Without calcium and potassium conductance Eq. 1 is a
    resistor and a capacitor: C dV/dt = I - g_L (V - V_L), so
    V(t) = V_inf + (V(0) - V_inf) exp(-g_L t / C) with V_inf = V_L + I / g_L.
    Both forms of the model must give it."""
    g_l, c, current, v_l, v0 = 2.5, 20.0, 60.0, -50.0, -35.0
    for form in ("instantaneous", "dynamic"):
        r = simulate("PM-187", g_Ca=0.0, g_K=0.0, g_L=g_l, C=c, current=current, V_L=v_l,
                     initial_potential=v0, calcium_activation=form, max_time=60.0)
        level = v_l + current / g_l
        assert np.max(np.abs(r.series["V"] - (level + (v0 - level) * np.exp(-g_l * r.t / c)))) < 1e-9


def test_morris_lecar_fig_9_in_and_out_of_oscillation() -> None:
    """Published result.  Fig. 9: 'How system goes in and out of oscillation as
    current (I) is varied between 100 and 500', V, N-reduced system.  Fig. 9a
    shows the voltage settling at I = 100 and I = 200 (after a few damped
    swings), oscillating without decay at I = 300 and I = 400, and settling again
    at the largest current.  Read off Fig. 9a for I = 300: the voltage swings
    between about -10 and +10 mV, about seven times in 200 msec, after a first
    peak near +45 mV.  Fig. 10 calls the I = 300 curve 'sinusoids'.

    The caption prints V2 = -15.  With that value the calcium channels would
    close on depolarisation and the engine shows no oscillation at any of these
    currents; with V2 = +15 (as in the captions of Figs. 3, 6 and 11) it shows
    exactly the sequence of the figure.  The sign is taken as a misprint.

    Each outcome is also compared with the source's own criterion (Eqs. 13-16):
    a limit cycle if and only if the single singular point is unstable.  The
    eigenvalues are computed here from a numerical Jacobian of the reference
    equations, not with :mod:`unde.analytic`."""
    f, _m_inf, n_inf = _reference(FIG_9, 0.0, full=False)   # only used for the Jacobian below

    def unstable(current: float) -> bool:
        g, _m, n_of = _reference(FIG_9, current, full=False)
        vs = brentq(lambda v: g(0.0, np.array([v, n_of(v)]))[0], -60.0, 90.0, xtol=1e-13)
        y, h = np.array([vs, n_of(vs)]), 1e-6
        jac = np.column_stack([(np.array(g(0.0, y + h * e)) - np.array(g(0.0, y - h * e))) / (2 * h)
                               for e in np.eye(2)])
        return bool(np.linalg.eigvals(jac).real.max() > 0)

    sizes = {}
    for current in (100.0, 200.0, 300.0, 400.0, 500.0):
        s = simulate("PM-187", current=current, max_time=3000.0).scalars
        sizes[current] = s["cycle_size_V"]
        assert (s["cycle_size_V"] > 1.0) == unstable(current), current
    assert [sizes[c] > 1.0 for c in (100.0, 200.0, 300.0, 400.0, 500.0)] == [False, False, True, True, False]
    assert all(sizes[c] < 1e-6 for c in (100.0, 200.0, 500.0))

    r = simulate("PM-187", current=300.0, max_time=200.0)
    v = r.series["V"]
    assert v[:30].max() == pytest.approx(45.0, abs=3.0)            # first peak, figure read to +-3 mV
    late = simulate("PM-187", current=300.0, max_time=3000.0).scalars
    assert late["cycle_size_V"] == pytest.approx(20.0, abs=3.0)    # -10 to +10 mV
    assert 200.0 / late["cycle_period"] == pytest.approx(7.0, abs=0.5)
    assert late["cycle_mean_V"] == pytest.approx(0.0, abs=2.0)

    # the caption's V2 = -15: nothing oscillates
    for current in (100.0, 200.0, 300.0, 400.0, 500.0):
        assert simulate("PM-187", V2=-15.0, current=current, max_time=3000.0).scalars["cycle_size_V"] < 1e-6
    assert f is not None and n_inf(0.0) > 0


def test_morris_lecar_fig_2b_potassium_plateaus() -> None:
    """Published result.  Fig. 2b, 'computed voltage response of model to
    increasing currents' with potassium only: g_Ca = 0, g_K = 8, g_L = 3,
    V_K = -70, V_L = -50, lambda_N = 1/15, C = 20, V3 = -1.0, V4 = 14.5,
    V(0) = -50, N(0) = N_inf(-50), for I = 25, 100 and 400.

    Read off the figure (to about +-2 mV): the three curves level off near -41,
    -22 and -1 mV; the curve for I = 400 first peaks near +21 mV within the first
    10 msec and the curve for I = 100 passes a slight early peak; the one for
    I = 25 rises without a peak (p. 203: 'For the larger currents (I = 100,
    I = 400), the trajectories reach a voltage peak')."""
    common = {"g_Ca": 0.0, "g_K": 8.0, "g_L": 3.0, "V_K": -70.0, "V_L": -50.0, "lambda_N": 1.0 / 15.0,
              "C": 20.0, "V3": -1.0, "V4": 14.5}
    seen = {}
    for current in (25.0, 100.0, 400.0):
        r = simulate("PM-187", **common, current=current, max_time=200.0)
        seen[current] = (float(r.series["V"].max()), float(r.t[int(np.argmax(r.series["V"]))]),
                         r.scalars["final_V"])
    assert [seen[c][2] for c in (25.0, 100.0, 400.0)] == pytest.approx([-41.0, -22.0, -1.0], abs=2.0)
    assert seen[400.0][0] == pytest.approx(21.0, abs=2.0) and seen[400.0][1] <= 10.0
    assert seen[100.0][0] > seen[100.0][2] + 1.0 and seen[100.0][1] < 40.0     # early peak
    assert seen[25.0][0] == pytest.approx(seen[25.0][2], abs=1e-3)             # no peak
    # the plateau is the single singular point of Eq. 4 with mu = N: solve it directly
    for current in (25.0, 100.0, 400.0):
        level = brentq(lambda v, i=current: i - 3.0 * (v + 50.0)
                       - 8.0 * 0.5 * (1.0 + math.tanh((v + 1.0) / 14.5)) * (v + 70.0), -60.0, 60.0, xtol=1e-13)
        assert seen[current][2] == pytest.approx(level, abs=1e-5)


def test_morris_lecar_fig_10_parameter_changes() -> None:
    """Published result.  Fig. 10: the effect of single parameter changes on the
    oscillation of Fig. 9 at I = 300 (the 'control').  From its caption:
    (a) g_Ca = 8 'changes shape of voltage oscillations from sinusoids to more
    rectangular spikes, and decreases the frequency'; (b) V3 = 12 'increases the
    frequency of the oscillations and lowers the amplitude'; (c) lambda_N = 1/30
    'slows the oscillation'; (d) g_L = 1 'increases amplitude ... with little or
    no change in frequency'."""
    control = simulate("PM-187", max_time=3000.0).scalars
    more_calcium = simulate("PM-187", g_Ca=8.0, max_time=3000.0).scalars
    assert more_calcium["cycle_period"] > 1.5 * control["cycle_period"]
    assert more_calcium["cycle_size_V"] > 2.0 * control["cycle_size_V"]
    # over the 200 msec the figure shows (the swings are still shrinking there)
    shifted = simulate("PM-187", V3=12.0, max_time=200.0).scalars
    assert shifted["cycle_period"] < 0.9 * control["cycle_period"]
    assert shifted["cycle_size_V"] < 0.7 * control["cycle_size_V"]
    slower = simulate("PM-187", lambda_N=1.0 / 30.0, max_time=3000.0).scalars
    assert slower["cycle_period"] > 1.3 * control["cycle_period"]
    less_leak = simulate("PM-187", g_L=1.0, max_time=3000.0).scalars
    assert less_leak["cycle_size_V"] > 1.3 * control["cycle_size_V"]
    assert less_leak["cycle_period"] == pytest.approx(control["cycle_period"], rel=0.06)


def test_morris_lecar_fig_12b_bistability() -> None:
    """Published result.  Fig. 12b (I = 0, other parameters of Fig. 9): the plane
    of g_K and g_Ca is divided by a line into a 'bistable' part with three
    singular points, 'two stable nodes and a saddle point', and a 'monostable
    (K resting)' part.  Read off the figure, the line runs from about
    (g_K, g_Ca) = (0, 2) to (13, 19) and passes near (6, 10) and (10, 15).

    Engine: at points well on either side of the line, runs started at -50 mV
    and at +40 mV end at two different voltages (bistable) or at the same one."""
    def ends(g_k: float, g_ca: float) -> tuple[float, float]:
        low = simulate("PM-187", current=0.0, g_K=g_k, g_Ca=g_ca, max_time=3000.0).scalars["final_V"]
        high = simulate("PM-187", current=0.0, g_K=g_k, g_Ca=g_ca, initial_potential=40.0,
                        max_time=3000.0).scalars["final_V"]
        return low, high

    for g_k, g_ca in ((2.0, 10.0), (5.0, 15.0), (8.0, 19.0), (1.0, 5.0)):      # left of the line
        low, high = ends(g_k, g_ca)
        assert low < -40.0 and high > 0.0, (g_k, g_ca)
        points = analytic.morris_lecar_singular_points(**{**_reduced(FIG_9), "g_K": g_k, "g_Ca": g_ca}, current=0.0)
        assert [bool(q["eigenvalues"].real.max() < 0) for q in points] == [True, False, True]
        assert all(abs(q["eigenvalues"].imag).max() == 0.0 for q in points)     # two nodes and a saddle
        assert (low, high) == pytest.approx((points[0]["V"], points[2]["V"]), abs=1e-5)
    for g_k, g_ca in ((10.0, 10.0), (14.0, 15.0), (18.0, 19.0), (5.0, 3.0)):   # right of the line
        low, high = ends(g_k, g_ca)
        assert low == pytest.approx(high, abs=1e-5) and low < -40.0, (g_k, g_ca)


def _reduced(p: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in p.items() if k != "lambda_M"}


def test_morris_lecar_fig_6_full_system() -> None:
    """Published figure, with one inferred value.  Fig. 6 shows two curves
    'computed from the full V, M, N third-order system (Eq. 1)' from a resting
    potential of -50 mV: one oscillating without decay, one damped.  The caption
    gives every parameter except the current.

    With I = 50 both curves are reproduced.  The solid curve's maxima were
    measured on the page scan against the axis ticks (0.64 msec per pixel, the
    line two pixels wide and drawn in steps of about 2 msec, so +-2 msec):
    t = 30.4, 61.9, 89.7, 119.2, 147.4, 176.0, 204.5, all near +24 mV.
    The '+' curve was read by eye (to about +-3 msec and +-2 mV): maxima at
    t = 41, 70, 96, 120, 144, 167, 188, 210 with heights 20, 18, 16, 13.5, 12, 11,
    10, 9.5 mV.

    The caption assigns g_Ca = 4, g_K = 8 to the sustained (solid) curve and
    g_Ca = 6, g_K = 12 to the damped one (+).  The engine and an independent
    integration both give the opposite: 6 and 12 oscillate, 4 and 8 are damped.
    I = 50 is not stated in the source; it is the round value at which fifteen
    maxima of the two curves fall where the figure has them."""
    def maxima(g_ca: float, g_k: float) -> list[tuple[float, float]]:
        f, m_inf, n_inf = _reference({**FIG_6, "g_Ca": g_ca, "g_K": g_k}, 50.0, full=True)

        def top(t: float, y: Vec) -> float:
            return f(t, y)[0]
        top.direction = -1.0  # type: ignore[attr-defined]
        ref = solve_ivp(f, (0.0, 215.0), [-50.0, m_inf(-50.0), n_inf(-50.0)], method="LSODA",
                        events=top, rtol=1e-12, atol=1e-13)
        return [(float(t), float(y[0])) for t, y in zip(ref.t_events[0], ref.y_events[0], strict=True)]

    sustained, damped = maxima(6.0, 12.0), maxima(4.0, 8.0)
    assert [t for t, _ in sustained] == pytest.approx(
        [30.4, 61.9, 89.7, 119.2, 147.4, 176.0, 204.5], abs=2.0)
    assert [v for _, v in sustained[1:]] == pytest.approx([24.0] * 6, abs=2.0)
    assert [t for t, _ in damped] == pytest.approx([41, 70, 96, 120, 144, 167, 188, 210], abs=3.0)
    assert [v for _, v in damped] == pytest.approx([20, 18, 16, 13.5, 12, 11, 10, 9.5], abs=2.0)

    # the engine: same maxima as the reference (its tracked last cycle), and the same verdicts
    for (g_ca, g_k), ref_maxima in (((6.0, 12.0), sustained), ((4.0, 8.0), damped)):
        s = simulate("PM-187", **FIG_6, g_Ca=g_ca, g_K=g_k, current=50.0, calcium_activation="dynamic",
                     max_time=215.0).scalars
        assert s["cycle_period"] == pytest.approx(ref_maxima[-1][0] - ref_maxima[-2][0], rel=1e-6)
    long_run = simulate("PM-187", **FIG_6, g_Ca=6.0, g_K=12.0, current=50.0,
                        calcium_activation="dynamic", max_time=3000.0).scalars
    assert long_run["cycle_size_V"] == pytest.approx(38.0, abs=3.0)        # about -13 to +24 mV
    settled = simulate("PM-187", **FIG_6, g_Ca=4.0, g_K=8.0, current=50.0,
                       calcium_activation="dynamic", max_time=3000.0).scalars
    assert settled["cycle_size_V"] < 1e-6


def test_morris_lecar_fast_calcium_limit() -> None:
    """The source's justification of the reduced system (p. 205, Tikhonov's
    theorem): when the calcium channels are much faster than the potassium
    channels the full system (Eq. 1) behaves as the V, N-reduced system (Eq. 9).
    With lambda_M raised to 1000 per msec the full system must follow the reduced
    one closely; the difference must shrink in proportion to 1/lambda_M."""
    reduced = simulate("PM-187", max_time=200.0)
    gaps = []
    for rate in (100.0, 1000.0):
        full = simulate("PM-187", calcium_activation="dynamic", lambda_M=rate, max_time=200.0)
        gaps.append(float(np.max(np.abs(full.series["V"] - reduced.series["V"]))))
    assert gaps[1] < 0.2 and gaps[1] < gaps[0] / 5.0
    # with the caption's slow lambda_M = 0.1 the full system does not oscillate at all
    slow = simulate("PM-187", calcium_activation="dynamic", max_time=3000.0).scalars
    assert slow["cycle_size_V"] < 1e-6


def test_morris_lecar_singular_point_and_bounds() -> None:
    """Closed forms.  Eq. 10: the voltage stays between
    V_min = (g_L V_L + g_K V_K + I)/(g_L + g_K) and
    V_max = (g_L V_L + g_Ca V_Ca + I)/(g_L + g_Ca).  Eq. 11: where the voltage
    settles, N_s = N_inf(V_s) equals
    [I - g_L (V_s - V_L) - g_Ca M_inf(V_s)(V_s - V_Ca)] / [g_K (V_s - V_K)].
    (Eq. 11 as printed has g_L (V_s - V_K) in the numerator; the leak current of
    Eqs. 3 and 9 is g_L (V - V_L), which is what holds.)

    Checked on engine runs at five currents, for the limits, and at the two
    currents where the voltage settles, for Eq. 11."""
    p = FIG_9
    for current in (100.0, 200.0, 300.0, 400.0, 500.0):
        r = simulate("PM-187", current=current, max_time=600.0)
        v_min = (p["g_L"] * p["V_L"] + p["g_K"] * p["V_K"] + current) / (p["g_L"] + p["g_K"])
        v_max = (p["g_L"] * p["V_L"] + p["g_Ca"] * p["V_Ca"] + current) / (p["g_L"] + p["g_Ca"])
        assert analytic.morris_lecar_voltage_bounds(current, 2.0, 4.0, 8.0, -50.0, 100.0, -70.0) \
            == pytest.approx((v_min, v_max))
        inside = r.series["V"][r.series["V"] >= v_min]     # the run starts at -50 mV, below V_min for large I
        assert inside.size > 150 and inside.max() < v_max
        first = int(np.argmax(r.series["V"] >= v_min))
        assert np.all(r.series["V"][first:] >= v_min)      # once inside, it stays inside
    for current in (100.0, 500.0):
        s = simulate("PM-187", current=current, max_time=3000.0).scalars
        vs, ns = s["final_V"], s["final_N"]
        m_inf = 0.5 * (1.0 + math.tanh((vs - p["V1"]) / p["V2"]))
        assert ns == pytest.approx(0.5 * (1.0 + math.tanh((vs - p["V3"]) / p["V4"])), abs=1e-9)
        assert ns == pytest.approx((current - p["g_L"] * (vs - p["V_L"]) - p["g_Ca"] * m_inf * (vs - p["V_Ca"]))
                                   / (p["g_K"] * (vs - p["V_K"])), abs=1e-9)
        points = analytic.morris_lecar_singular_points(**_reduced(p), current=current)
        assert len(points) == 1 and points[0]["V"] == pytest.approx(vs, abs=1e-6)
