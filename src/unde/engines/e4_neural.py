"""Three differential-equation systems of engine E4 from neuroscience.

* ``wilson-cowan``: the activities of an excitatory and an inhibitory
  population of neurons (Wilson and Cowan 1972, Eqs. 11, 12 and 15).
* ``morris-lecar``: the potential of a patch of muscle membrane with a calcium
  and a potassium conductance (Morris and Lecar 1981, Eqs. 1, 2 and 9).
* ``hodgkin-huxley``: the potential of a patch of nerve membrane with a sodium,
  a potassium and a leak conductance (Hodgkin and Huxley 1952, Eq. 26).

None of the three sources defines a network: each system describes one unit
and runs without a graph.  All three are deterministic; every realisation
starts from the same state unless initial values are given.

The systems are registered in :data:`unde.engines.e4_ode.SYSTEMS`.  Each uses
the engine's ``track`` hook: an action potential lasts about a millisecond and
an oscillation has a period, and neither can be read off the recorded rows.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]


# ------------------------------------------------------ shared: initial state
def _start(init: InitSpec, default: Vec, what: str) -> Vec:
    """The model's own starting state, or the values given.

    ``random`` is the mode a run has when nothing is said about the start; the
    models here have no random start, so it means the model's own.
    """
    if init.mode == "random":
        return default
    if init.mode == "values":
        if init.values is None or len(init.values) != default.size:
            raise ValueError(f"initial values must be {what}")
        return np.asarray(init.values, np.float64)
    raise ValueError(f"init mode {init.mode!r} is not available for this model")


def _positive(spec: ModelSpec, p: dict[str, Any], *names: str) -> None:
    for name in names:
        if not float(p[name]) > 0:
            raise ValueError(f"{spec.id}: {name} must be positive")


# ------------------------------------------------- shared: following a cycle
def _vertex(x: Arr, y: Arr) -> tuple[float, float]:
    """Position and height of the turning point of the parabola through three points."""
    d0, d2 = x[1] - x[0], x[1] - x[2]
    e0, e2 = y[1] - y[0], y[1] - y[2]
    den = d0 * e2 - d2 * e0
    if den == 0.0:
        return float(x[1]), float(y[1])
    xv = x[1] - 0.5 * (d0 * d0 * e2 - d2 * d2 * e0) / den
    # the parabola in Newton's form
    s01, s12 = e0 / d0, e2 / d2
    curve = (s12 - s01) / (x[2] - x[0])
    return float(xv), float(y[0] + s01 * (xv - x[0]) + curve * (xv - x[0]) * (xv - x[1]))


def _new_cycles() -> dict[str, Any]:
    empty = np.empty(0)
    return {"t": empty, "v": empty, "a": empty, "peaks": [], "troughs": []}


def _follow_cycles(k: dict[str, Any], ts: Arr, v: Arr, area: Arr) -> None:
    """Record the maxima and minima of ``v`` over time, each as (time, value,
    integral of v up to that time).  ``k`` keeps the last two samples of the
    previous call so that a turning point at the join is not missed."""
    if k["t"].size and ts[0] <= k["t"][-1]:
        ts, v, area = ts[1:], v[1:], area[1:]
    t, v, area = np.concatenate([k["t"], ts]), np.concatenate([k["v"], v]), np.concatenate([k["a"], area])
    mid, before, after = v[1:-1], v[:-2], v[2:]
    for found, store in (((mid > before) & (mid >= after), k["peaks"]),
                         ((mid < before) & (mid <= after), k["troughs"])):
        for i in np.flatnonzero(found) + 1:
            when, value = _vertex(t[i - 1:i + 2], v[i - 1:i + 2])
            store.append((when, value, float(area[i] + v[i] * (when - t[i]))))
    k["t"], k["v"], k["a"] = t[-2:], v[-2:], area[-2:]


def _last_cycle(k: dict[str, Any], scale: float) -> tuple[float, float, float]:
    """(peak-to-trough size, period, time average) of the stretch between the last
    two maxima.  A size below 1e-9 of ``scale`` counts as no oscillation: the
    size is then 0 and the other two are not defined."""
    nan = float("nan")
    peaks = k["peaks"]
    if len(peaks) < 2:
        return 0.0, nan, nan
    (t1, _v1, a1), (t2, v2, a2) = peaks[-2], peaks[-1]
    lows = [v for t, v, _a in k["troughs"] if t1 < t < t2]
    if not lows or t2 <= t1 or v2 - min(lows) <= 1e-9 * scale:
        return 0.0, nan, nan
    return v2 - min(lows), t2 - t1, (a2 - a1) / (t2 - t1)


# ---------------------------------------------------------- Wilson-Cowan
def wilson_cowan_response(x: Any, a: float, theta: float) -> Any:
    """Eq. 15: the logistic curve with slope parameter a and threshold theta,
    lowered so that it is 0 at x = 0."""
    return 1.0 / (1.0 + np.exp(-a * (x - theta))) - 1.0 / (1.0 + math.exp(a * theta))


def _wc_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _positive(spec, p, "a_e", "a_i", "tau_e", "tau_i")
    c = {name: float(p[name]) for name in ("c1", "c2", "c3", "c4", "a_e", "theta_e", "a_i", "theta_i",
                                           "r_e", "r_i", "P", "Q", "tau_e", "tau_i")}
    # the largest values the two response functions reach (text before Eq. 11)
    c["k_e"] = 1.0 - 1.0 / (1.0 + math.exp(c["a_e"] * c["theta_e"]))
    c["k_i"] = 1.0 - 1.0 / (1.0 + math.exp(c["a_i"] * c["theta_i"]))
    return c


def _wc_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    y = _start(init, np.zeros(2), "the two activities E and I")
    return {**shared, "cycles": _new_cycles()}, np.append(y, 0.0)


def _wc(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eqs. 11 and 12; the third component is the integral of E."""
    e, i = y[0], y[1]
    se = wilson_cowan_response(c["c1"] * e - c["c2"] * i + c["P"], c["a_e"], c["theta_e"])
    si = wilson_cowan_response(c["c3"] * e - c["c4"] * i + c["Q"], c["a_i"], c["theta_i"])
    return np.array([(-e + (c["k_e"] - c["r_e"] * e) * se) / c["tau_e"],
                     (-i + (c["k_i"] - c["r_i"] * i) * si) / c["tau_i"], e])


def _wc_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(y[0]), float(y[1]), float(y[0] - y[1])]


def _wc_track(ts: Arr, ys: Arr, c: dict[str, Any]) -> None:
    _follow_cycles(c["cycles"], ts, ys[0], ys[2])


def _wc_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    size, period, mean = _last_cycle(c["cycles"], 1.0)
    return {"cycle_size_E": size, "cycle_period": period, "cycle_mean_E": mean}


# ---------------------------------------------------------- Morris-Lecar
def _ml_open(v: Any, half: float, slope: float) -> Any:
    """Eq. 2: fraction of channels open at steady state, (1 + tanh((V - half)/slope))/2."""
    return 0.5 * (1.0 + np.tanh((v - half) / slope))


def _ml_rate(v: Any, top: float, half: float, slope: float) -> Any:
    """Eq. 2: rate constant for opening, top * cosh((V - half)/(2 slope))."""
    return top * np.cosh((v - half) / (2.0 * slope))


def _ml_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _positive(spec, p, "C")
    c: dict[str, Any] = {name: float(p[name]) for name in (
        "g_L", "g_Ca", "g_K", "V_L", "V_Ca", "V_K", "lambda_M", "lambda_N", "V1", "V2", "V3", "V4",
        "C", "current", "initial_potential")}
    if c["V2"] == 0.0 or c["V4"] == 0.0:
        raise ValueError(f"{spec.id}: V2 and V4 divide the potential and cannot be 0")
    c["full"] = p["calcium_activation"] == "dynamic"
    return c


def _ml_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    c = shared
    v0 = c["initial_potential"]
    m0, n0 = float(_ml_open(v0, c["V1"], c["V2"])), float(_ml_open(v0, c["V3"], c["V4"]))
    if c["full"]:
        y = _start(init, np.array([v0, m0, n0]), "V, M and N")
    else:
        y = _start(init, np.array([v0, n0]), "V and N")
    return {**shared, "cycles": _new_cycles()}, np.append(y, 0.0)


def _ml(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 1 (V, M, N) or Eq. 9 (V, N with M at its steady value); the last
    component is the integral of V."""
    v = y[0]
    if c["full"]:
        m, n = y[1], y[2]
    else:
        m, n = _ml_open(v, c["V1"], c["V2"]), y[1]
    dv = (c["current"] - c["g_L"] * (v - c["V_L"]) - c["g_Ca"] * m * (v - c["V_Ca"])
          - c["g_K"] * n * (v - c["V_K"])) / c["C"]
    dn = _ml_rate(v, c["lambda_N"], c["V3"], c["V4"]) * (_ml_open(v, c["V3"], c["V4"]) - n)
    if c["full"]:
        dm = _ml_rate(v, c["lambda_M"], c["V1"], c["V2"]) * (_ml_open(v, c["V1"], c["V2"]) - m)
        return np.array([dv, dm, dn, v])
    return np.array([dv, dn, v])


def _ml_series(y: Vec, c: dict[str, Any]) -> list[float]:
    if c["full"]:
        return [float(y[0]), float(y[1]), float(y[2])]
    return [float(y[0]), float(_ml_open(y[0], c["V1"], c["V2"])), float(y[1])]


def _ml_track(ts: Arr, ys: Arr, c: dict[str, Any]) -> None:
    _follow_cycles(c["cycles"], ts, ys[0], ys[-1])


def _ml_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    size, period, mean = _last_cycle(c["cycles"], 100.0)
    return {"cycle_size_V": size, "cycle_period": period, "cycle_mean_V": mean}


# -------------------------------------------------------- Hodgkin-Huxley
def _x_over_expm1(x: Any) -> Any:
    """x / (e^x - 1), with its limit 1 at x = 0."""
    x = np.asarray(x, np.float64)
    small = np.abs(x) < 1e-7
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x / 2.0, safe / np.expm1(safe))


def hodgkin_huxley_rates(v: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """(alpha_n, beta_n, alpha_m, beta_m, alpha_h, beta_h) in 1/msec at 6.3 °C,
    Eqs. 12, 13, 20, 21, 23 and 24, for V in mV measured from the resting
    potential with depolarisation negative."""
    v = np.asarray(v, np.float64)
    return (0.1 * _x_over_expm1((v + 10.0) / 10.0), 0.125 * np.exp(v / 80.0),
            _x_over_expm1((v + 25.0) / 10.0), 4.0 * np.exp(v / 18.0),
            0.07 * np.exp(v / 20.0), 1.0 / (np.exp((v + 30.0) / 10.0) + 1.0))


def _hh_steady(v: float) -> tuple[float, float, float]:
    """(m, h, n) at rest at the potential v: alpha / (alpha + beta) (Eqs. 9, 22, 25)."""
    an, bn, am, bm, ah, bh = (float(x) for x in hodgkin_huxley_rates(v))
    return am / (am + bm), ah / (ah + bh), an / (an + bn)


def _hh_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    _positive(spec, p, "C_M")
    c: dict[str, Any] = {name: float(p[name]) for name in (
        "C_M", "V_Na", "V_K", "V_l", "g_Na", "g_K", "g_l", "temperature", "initial_depolarisation",
        "current")}
    # the rate constants are for 6.3 °C and scale with a Q10 of 3 (p. 519)
    c["phi"] = 3.0 ** ((c["temperature"] - 6.3) / 10.0)
    c["gates_at_start"] = p["initial_gates"] == "initial-potential"
    return c


def _hh_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    c = shared
    v0 = -c["initial_depolarisation"]
    m0, h0, n0 = _hh_steady(v0 if c["gates_at_start"] else 0.0)
    y = _start(init, np.array([v0, m0, h0, n0]), "V, m, h and n")
    seen = {"peak": float(-y[0]), "peak_time": 0.0, "after": float(y[0]),
            "conductance": float(_hh_conductance(y, c)), "conductance_time": 0.0,
            "rise": float(-_hh_dv(y, c))}
    return {**shared, "seen": seen}, y


def _hh_conductance(y: Any, c: dict[str, Any]) -> Any:
    """g_Na m^3 h + g_K n^4 + g_l, the total conductance of the membrane."""
    return c["g_Na"] * y[1] ** 3 * y[2] + c["g_K"] * y[3] ** 4 + c["g_l"]


def _hh_dv(y: Any, c: dict[str, Any]) -> Any:
    """dV/dt from Eq. 26."""
    v, m, h, n = y[0], y[1], y[2], y[3]
    return (c["current"] - c["g_K"] * n ** 4 * (v - c["V_K"]) - c["g_Na"] * m ** 3 * h * (v - c["V_Na"])
            - c["g_l"] * (v - c["V_l"])) / c["C_M"]


def _hh(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 26 with Eqs. 7, 15 and 16."""
    an, bn, am, bm, ah, bh = hodgkin_huxley_rates(y[0])
    phi = c["phi"]
    return np.array([_hh_dv(y, c), phi * (am * (1.0 - y[1]) - bm * y[1]),
                     phi * (ah * (1.0 - y[2]) - bh * y[2]), phi * (an * (1.0 - y[3]) - bn * y[3])])


def _hh_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(-y[0]), float(y[1]), float(y[2]), float(y[3]), float(_hh_conductance(y, c))]


def _top(ts: Arr, values: Arr) -> tuple[float, float]:
    """(time, value) of the largest of ``values``, refined by a parabola when it is not at an end."""
    i = int(np.argmax(values))
    if 0 < i < values.size - 1:
        return _vertex(ts[i - 1:i + 2], values[i - 1:i + 2])
    return float(ts[i]), float(values[i])


def _hh_track(ts: Arr, ys: Arr, c: dict[str, Any]) -> None:
    """Keep the largest depolarisation, the largest conductance, the fastest
    rise and the largest hyperpolarisation after the largest depolarisation."""
    seen = c["seen"]
    depol = -ys[0]
    when, value = _top(ts, depol)
    if value > seen["peak"]:
        seen["peak"], seen["peak_time"] = value, when
        seen["after"] = -math.inf
    later = ts >= seen["peak_time"]
    if later.any():
        seen["after"] = max(seen["after"], float(ys[0][later].max()))
    when, value = _top(ts, _hh_conductance(ys, c))
    if value > seen["conductance"]:
        seen["conductance"], seen["conductance_time"] = value, when
    seen["rise"] = max(seen["rise"], _top(ts, -_hh_dv(ys, c))[1])


def _hh_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    seen = c["seen"]
    return {"spike_height": seen["peak"], "spike_time": seen["peak_time"],
            "positive_phase": seen["after"], "peak_conductance": seen["conductance"],
            "peak_conductance_time": seen["conductance_time"], "max_rate_of_rise": seen["rise"]}


SYSTEMS["wilson-cowan"] = OdeSystem(
    "none", _wc, ("E", "I", "E_minus_I"), _wc_series, _wc_begin, _wc_prepare,
    summary=_wc_summary, track=_wc_track)
SYSTEMS["morris-lecar"] = OdeSystem(
    "none", _ml, ("V", "M", "N"), _ml_series, _ml_begin, _ml_prepare,
    summary=_ml_summary, track=_ml_track)
SYSTEMS["hodgkin-huxley"] = OdeSystem(
    "none", _hh, ("depolarisation", "m", "h", "n", "conductance"), _hh_series, _hh_begin, _hh_prepare,
    summary=_hh_summary, track=_hh_track)
