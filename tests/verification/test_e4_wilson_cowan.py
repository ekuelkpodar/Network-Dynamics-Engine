"""Verification of the Wilson-Cowan model (PM-072) against Wilson and Cowan,
'Excitatory and inhibitory interactions in localized populations of model
neurons', Biophys. J. 12, 1 (1972).  Equation, figure and page numbers below
are that paper's.  Parameter sets are copied from its figure captions."""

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


def _set(c1: float, c2: float, c3: float, c4: float, a_e: float, theta_e: float, a_i: float,
         theta_i: float) -> dict[str, float]:
    return {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "a_e": a_e, "theta_e": theta_e, "a_i": a_i,
            "theta_i": theta_i}


FIG_4 = _set(12, 4, 13, 11, 1.2, 2.8, 1, 4)      # also Fig. 5
FIG_6 = _set(13, 4, 20, 2, 1.2, 2.7, 5, 3.7)
FIG_7 = _set(13, 4, 22, 2, 1.5, 2.5, 6, 4.3)     # also Fig. 8
FIG_11 = _set(16, 12, 15, 3, 1.3, 4, 2, 3.7)     # also Fig. 12


def _logistic(x: float, a: float, theta: float) -> float:
    """Eq. 15, written out."""
    return 1.0 / (1.0 + math.exp(-a * (x - theta))) - 1.0 / (1.0 + math.exp(a * theta))


def _rhs(p: dict[str, float], big_p: float, big_q: float, tau: float) -> Any:
    """Eqs. 11-12 with r_e = r_i = 1, written independently of the engine."""
    k_e = 1.0 - 1.0 / (1.0 + math.exp(p["a_e"] * p["theta_e"]))
    k_i = 1.0 - 1.0 / (1.0 + math.exp(p["a_i"] * p["theta_i"]))

    def f(t: float, y: Vec) -> list[float]:
        e, i = float(y[0]), float(y[1])
        return [(-e + (k_e - e) * _logistic(p["c1"] * e - p["c2"] * i + big_p, p["a_e"], p["theta_e"])) / tau,
                (-i + (k_i - i) * _logistic(p["c3"] * e - p["c4"] * i + big_q, p["a_i"], p["theta_i"])) / tau]
    return f


def _steady_states_by_isoclines(p: dict[str, float], big_p: float) -> list[tuple[float, float]]:
    """Intersections of the isoclines of Eqs. 13 and 14 (Q = 0, r = 1), found
    independently of :mod:`unde.analytic`: Eq. 13 gives I as a function of E
    through the inverse of the excitatory response function; that I is put into
    the equation dI/dt = 0 and zeros are located on a grid of E."""
    a_e, th_e = p["a_e"], p["theta_e"]
    s0 = 1.0 / (1.0 + math.exp(a_e * th_e))
    k_e = 1.0 - s0
    k_i = 1.0 - 1.0 / (1.0 + math.exp(p["a_i"] * p["theta_i"]))

    def inhibition(e: float) -> float:
        y = e / (k_e - e)                       # the value S_e must take
        x = th_e - math.log(1.0 / (y + s0) - 1.0) / a_e   # inverse of Eq. 15
        return (p["c1"] * e - x + big_p) / p["c2"]        # Eq. 13

    def di(e: float) -> float:
        i = inhibition(e)
        return -i + (k_i - i) * _logistic(p["c3"] * e - p["c4"] * i, p["a_i"], p["theta_i"])

    # S_e lies between -s0 and k_e, so E lies between these two values
    lo, hi = -s0 * k_e / (1.0 - s0), k_e * k_e / (1.0 + k_e)
    grid = np.linspace(lo, hi, 200001)[1:-1]
    values = np.array([di(float(e)) for e in grid])
    roots = [float(brentq(di, grid[k], grid[k + 1], xtol=1e-15)) for k in np.flatnonzero(values[:-1] * values[1:] < 0)]
    return [(e, inhibition(e)) for e in roots]


def test_wilson_cowan_matches_independent_integration() -> None:
    """The engine against an independent integration of Eqs. 11-12 with the
    parameters of Fig. 11 (P = 1.25, tau = 8 msec) from rest, and with those of
    Fig. 4 with inputs to both groups from a start away from rest.

    The reference right-hand side is written with scalar arithmetic and
    integrated with SciPy's LSODA (a multistep method; the engine uses an
    explicit Runge-Kutta method).  Both at relative tolerance 1e-10 or tighter;
    the comparison allows 1e-7 at all 201 output times (measured: below 1e-9)."""
    r = simulate("PM-072", max_time=300.0)
    ref = solve_ivp(_rhs(FIG_11, 1.25, 0.0, 8.0), (0.0, 300.0), [0.0, 0.0], method="LSODA",
                    t_eval=r.t, rtol=1e-12, atol=1e-14)
    assert ref.success and r.t.size == 201 and r.stop_reason == "time-limit"
    assert np.max(np.abs(r.series["E"] - ref.y[0])) < 1e-7
    assert np.max(np.abs(r.series["I"] - ref.y[1])) < 1e-7
    assert np.max(np.abs(r.series["E_minus_I"] - (ref.y[0] - ref.y[1]))) < 1e-7

    r = simulate("PM-072", **FIG_4, P=0.2, Q=-0.3, tau_e=5.0, tau_i=5.0, initial=[0.3, 0.1], max_time=100.0)
    ref = solve_ivp(_rhs(FIG_4, 0.2, -0.3, 5.0), (0.0, 100.0), [0.3, 0.1], method="LSODA",
                    t_eval=r.t, rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(r.series["E"] - ref.y[0])) < 1e-7
    assert np.max(np.abs(r.series["I"] - ref.y[1])) < 1e-7


def test_wilson_cowan_without_feedback_closed_form() -> None:
    """Closed form.  With c1 = c2 = 0 the excitatory input is the constant P, the
    response s = S_e(P) is constant and Eq. 11 is linear:
    tau dE/dt = -E + (k_e - r_e E) s, so
    E(t) = E_inf + (E_0 - E_inf) exp(-(1 + r_e s) t / tau), E_inf = k_e s / (1 + r_e s).
    With c3 = c4 = 0 the same holds for I with Q.  With no input at all (P = 0,
    S(0) = 0) the activity decays as exp(-t / tau)."""
    a_e, th_e, a_i, th_i, r_e, r_i, tau_e, tau_i = 1.3, 4.0, 2.0, 3.7, 0.7, 1.4, 8.0, 3.0
    big_p, big_q, e0, i0 = 5.0, 3.0, 0.05, 0.4
    r = simulate("PM-072", c1=0.0, c2=0.0, c3=0.0, c4=0.0, a_e=a_e, theta_e=th_e, a_i=a_i, theta_i=th_i,
                 r_e=r_e, r_i=r_i, P=big_p, Q=big_q, tau_e=tau_e, tau_i=tau_i, initial=[e0, i0],
                 max_time=40.0)
    for name, a, th, rr, tau, inp, start in (("E", a_e, th_e, r_e, tau_e, big_p, e0),
                                             ("I", a_i, th_i, r_i, tau_i, big_q, i0)):
        k = 1.0 - 1.0 / (1.0 + math.exp(a * th))
        s = _logistic(inp, a, th)
        level = k * s / (1.0 + rr * s)
        exact = level + (start - level) * np.exp(-(1.0 + rr * s) * r.t / tau)
        assert np.max(np.abs(r.series[name] - exact)) < 1e-9
    r = simulate("PM-072", c1=0.0, c2=0.0, P=0.0, tau_e=8.0, initial=[0.3, 0.0], max_time=40.0)
    assert np.max(np.abs(r.series["E"] - 0.3 * np.exp(-r.t / 8.0))) < 1e-9


def test_wilson_cowan_steady_states_of_figs_4_and_8() -> None:
    """Published result.  Fig. 4 (P = Q = 0): three steady states, the outer two
    stable (+) and the middle one unstable (-); read off the figure, they lie at
    E = 0, about 0.2 and about 0.45.  Fig. 8 (parameters of Fig. 7, P = 0):
    'three stable (+) and two unstable (-) steady states'.

    The steady states are computed in the test from the isoclines of Eqs. 13-14;
    the engine is then started close to each of them: it must stay at a stable
    one and leave an unstable one.  :func:`unde.analytic.wilson_cowan_steady_states`
    (a different parametrisation, along the other isocline) must give the same."""
    for params, n_states, stable_ones, read_off in (
            (FIG_4, 3, (0, 2), (0.0, 0.2, 0.45)), (FIG_7, 5, (0, 2, 4), None)):
        states = _steady_states_by_isoclines(params, 0.0)
        assert len(states) == n_states
        if read_off is not None:   # figure read to about +-0.02
            assert [e for e, _ in states] == pytest.approx(read_off, abs=0.02)
        from_analytic = analytic.wilson_cowan_steady_states(**params)
        assert np.allclose([(s["E"], s["I"]) for s in from_analytic], states, rtol=0.0, atol=1e-9)
        assert [k for k, s in enumerate(from_analytic) if s["stable"]] == list(stable_ones)
        for k, (e, i) in enumerate(states):
            r = simulate("PM-072", **params, P=0.0, initial=[e + 2e-4, i + 1e-4], max_time=1500.0)
            moved = math.hypot(r.scalars["final_E"] - e, r.scalars["final_I"] - i)
            if k in stable_ones:
                assert moved < 1e-6, (k, moved)
            else:
                assert moved > 0.05, (k, moved)
                # it ends at one of the stable states
                assert min(math.hypot(r.scalars["final_E"] - states[j][0], r.scalars["final_I"] - states[j][1])
                           for j in stable_ones) < 1e-6


def test_wilson_cowan_hysteresis_of_figs_5_and_6() -> None:
    """Published result.  Fig. 5 (parameters of Fig. 4, Q = 0, P from -0.6 to 0.6):
    one hysteresis loop; at the left end only the low state exists, at the right
    end only the high one, and around P = 0 both are stable.  Fig. 6: 'two simple
    hysteresis loops are separated by a region with a single stable state', on a
    P axis from -0.3 to 0.9.  Fig. 7: 'three stable states in an interval around
    P = 0'.

    Checked with the engine: P is moved up in steps and then down again, each
    run starting where the previous one ended (the slow sweep of Fig. 5's
    caption).  The number of distinct levels of E reached at each P is the number
    of stable states the sweep can tell apart."""
    def sweep(params: dict[str, float], inputs: list[float]) -> dict[float, set[float]]:
        seen: dict[float, set[float]] = {p: set() for p in inputs}
        state = None
        for p in [*inputs, *reversed(inputs)]:
            r = simulate("PM-072", **params, P=p, initial=state, max_time=3000.0)
            assert r.scalars["cycle_size_E"] == 0.0 or abs(r.series["E"][-1] - r.series["E"][-20]) < 1e-9
            state = [r.scalars["final_E"], r.scalars["final_I"]]
            seen[p].add(round(state[0], 4))
        return seen

    fig5 = sweep(FIG_4, [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])
    assert [len(fig5[p]) for p in (-0.6, 0.0, 0.2, 0.6)] == [1, 2, 2, 1]
    assert max(fig5[-0.6]) < 0.0 and min(fig5[0.6]) > 0.4          # low branch, high branch
    assert sorted(fig5[0.0]) == pytest.approx([0.0, 0.4398], abs=1e-4)

    fig6 = sweep(FIG_6, [-0.3, 0.0, 0.3, 0.6, 0.9])
    assert [len(fig6[p]) for p in (-0.3, 0.0, 0.3, 0.6, 0.9)] == [1, 2, 1, 2, 1]

    # Fig. 7: the middle state is not reached by a sweep that starts low and comes back high;
    # start one run at each of the three stable states at P = 0 instead
    stable = [s for s in analytic.wilson_cowan_steady_states(**FIG_7) if s["stable"]]
    assert len(stable) == 3
    ends = {round(simulate("PM-072", **FIG_7, P=0.0, initial=[s["E"] + 1e-3, s["I"]], max_time=3000.0)
                  .scalars["final_E"], 4) for s in stable}
    assert len(ends) == 3


def test_wilson_cowan_limit_cycle_of_figs_11_and_12() -> None:
    """Published result.  Figs. 11 and 12 (Q = 0): constant stimulation gives a
    limit cycle.  Read off the figures:

    * Fig. 11b (P = 1.25): E swings between about 0.10 and 0.28;
    * Fig. 12a: E averaged over one period is about 0.165 at P = 1.25 and 0.20 at
      P = 1.5 (the curve is read to about +-0.01);
    * p. 17, (a)-(c): no cycle below a threshold P (Fig. 12: about 1.07, with the
      frequency falling to zero there) and none at high P; in between, the
      frequency and the average of E both increase with P.

    Also checked: with a single steady state that is unstable there is a cycle
    (p. 16), using the steady states computed in this test's own way.

    Not checked, because they do not reproduce (docs/REGISTRY_ISSUES.md 10.A):
    the period itself (with the caption's tau = 8 msec it is 40.0 msec at
    P = 1.25; Fig. 11b shows about 50 msec and Fig. 12b about 23 Hz), and the
    upper end of the cycle (the steady state becomes stable at P = 1.879; the
    curves of Fig. 12 are drawn up to about P = 2.1.  At P = 2.0 the activity
    rings for a long time around E = 0.257, the value Fig. 12a shows there)."""
    by_p: dict[float, Any] = {}
    for p in (1.0, 1.06, 1.1, 1.25, 1.5, 1.75, 2.25):
        by_p[p] = simulate("PM-072", P=p, max_time=1500.0).scalars
    # outside the range the activity settles; any ringing left after 1500 msec is tiny
    # (at P = 2.25 a damped oscillation is still dying away: last swing 5e-8)
    assert all(by_p[p]["cycle_size_E"] < 1e-6 for p in (1.0, 1.06, 2.25))
    cycling = (1.1, 1.25, 1.5, 1.75)
    assert all(by_p[p]["cycle_size_E"] > 0.05 for p in cycling)
    # the frequency falls towards zero at the lower end (Fig. 12b, dashed part)
    assert by_p[1.1]["cycle_period"] > 1.8 * by_p[1.25]["cycle_period"]

    r = simulate("PM-072", P=1.25, max_time=1500.0)
    late = r.series["E"][r.t > 750.0]
    assert late.min() == pytest.approx(0.10, abs=0.015) and late.max() == pytest.approx(0.28, abs=0.015)
    assert by_p[1.25]["cycle_size_E"] == pytest.approx(late.max() - late.min(), abs=5e-3)

    for p, average in ((1.25, 0.165), (1.5, 0.20)):
        assert by_p[p]["cycle_mean_E"] == pytest.approx(average, abs=0.01)
    means = [by_p[p]["cycle_mean_E"] for p in cycling]
    periods = [by_p[p]["cycle_period"] for p in cycling]
    assert means == sorted(means) and periods == sorted(periods, reverse=True)

    states = _steady_states_by_isoclines(FIG_11, 1.25)
    assert len(states) == 1
    found = analytic.wilson_cowan_steady_states(**FIG_11, P=1.25)
    assert len(found) == 1 and not found[0]["stable"]
    assert (found[0]["E"], found[0]["I"]) == pytest.approx(states[0], abs=1e-9)

    # the cycle mean and period against an independent integration: the reference carries
    # the integral of E as a third variable and locates maxima of E from dE/dt = 0
    f = _rhs(FIG_11, 1.25, 0.0, 8.0)

    def top(t: float, y: Vec) -> float:
        return f(t, y)[0]
    top.direction = -1.0  # type: ignore[attr-defined]
    ref = solve_ivp(lambda t, y: [*f(t, y), y[0]], (0.0, 1500.0), [0.0, 0.0, 0.0], method="LSODA",
                    events=top, rtol=1e-12, atol=1e-14)
    t1, t2 = ref.t_events[0][-2:]
    a1, a2 = ref.y_events[0][-2:, 2]
    assert by_p[1.25]["cycle_period"] == pytest.approx(t2 - t1, rel=1e-6)
    assert by_p[1.25]["cycle_mean_E"] == pytest.approx((a2 - a1) / (t2 - t1), rel=1e-6)


def test_wilson_cowan_conditions_of_the_theorems() -> None:
    """Conditions (17)-(22) evaluated by hand for two of the source's parameter
    sets, against :func:`unde.analytic.wilson_cowan_conditions` and against what
    the source's Theorem 3 then says.

    Fig. 7 (c1 = 13, c2 = 4, c3 = 22, c4 = 2, a_e = 1.5, a_i = 6):
    (17) 13 > 9/1.5 = 6; (18) 6/10.5 = 0.571 > 21/132 = 0.159;
    (20) 19.5 > 30 is false.  Theorem 3: multiple hysteresis - Fig. 7 shows it.
    Fig. 11 (16, 12, 15, 3, a_e = 1.3, a_i = 2): (21) 15.6/11.8 = 1.32 > 15/30;
    (22) 11.8/15.6 = 0.756 < 1; (20) 20.8 > 24 is false: the sufficient condition
    for instability is not met, yet the steady state is unstable (previous test);
    the source calls (20) 'sufficient (but not necessary)'."""
    c = analytic.wilson_cowan_conditions(13, 4, 22, 2, 1.5, 6)
    assert c == {"eq17": True, "eq18": True, "eq20": False, "eq22": False}
    c = analytic.wilson_cowan_conditions(16, 12, 15, 3, 1.3, 2)
    assert c == {"eq17": True, "eq18": True, "eq20": False, "eq22": True}
    # Fig. 4: c1 = 12 > 9/1.2 = 7.5, simple hysteresis (Fig. 5)
    assert analytic.wilson_cowan_conditions(12, 4, 13, 11, 1.2, 1)["eq17"]
    assert not analytic.wilson_cowan_conditions(5, 4, 13, 11, 1.2, 1)["eq17"]
