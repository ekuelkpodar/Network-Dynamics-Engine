"""A system of engine E4: a price that accelerates towards a critical time
with oscillations that get faster and faster (the log-periodic power law of
Johansen, Ledoit and Sornette 2000).

In the source the price of an asset that may crash grows at the rate
kappa h(t), h being the hazard rate of the crash (their Eq. 3), and near the
critical time t_c the hazard rate is a power of t_c - t decorated by a cosine
of the logarithm of t_c - t (Eq. 17).  The equation integrated here is that
growth law, written in the constants of the solution the source fits to data
(Eq. 18): with tau = t_c - t and u = omega ln(tau) + phi,

    dy/dt = -tau^(m - 1) [B m + C (m cos u - omega sin u)],
    y = A + B tau^m + C tau^m cos u.

One equation, no network, no randomness.  The right-hand side grows without
bound at t_c, so a run must end before it.

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_markets import log_periodic_level, log_periodic_rate
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {name: float(p[name]) for name in (
        "critical_level", "power_law_amplitude", "oscillation_amplitude", "critical_time",
        "exponent", "omega", "phase", "start_time")}
    if not 0.0 < c["exponent"] < 1.0:
        raise ValueError(f"{spec.id}: exponent must lie strictly between 0 and 1")
    if not c["critical_time"] > c["start_time"]:
        raise ValueError(f"{spec.id}: critical_time must be later than start_time")
    return c


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The level at the starting time: the formula's, or the one given.  The
    second state is the date itself (dx/dt = 1), so that what is recorded can
    be computed from the state alone."""
    start = shared["start_time"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        level = float(_level(start, shared))
    elif init.mode == "values":
        if init.values is None or len(init.values) != 1:
            raise ValueError("initial values must be one number: the level at the starting time")
        level = float(init.values[0])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "level_0": level}, np.array([level, start])


def _level(date: Any, c: dict[str, Any]) -> Arr:
    return log_periodic_level(date, c["critical_level"], c["power_law_amplitude"],
                              c["oscillation_amplitude"], c["critical_time"], c["exponent"],
                              c["omega"], c["phase"])


def _rate(date: float, c: dict[str, Any]) -> float:
    if date >= c["critical_time"]:
        raise ValueError(
            "the run reaches the critical time, where the growth rate is infinite and the model "
            f"ends: give a max_time below {c['critical_time'] - c['start_time']:g} "
            "(critical_time - start_time)")
    return float(log_periodic_rate(date, c["power_law_amplitude"], c["oscillation_amplitude"],
                                   c["critical_time"], c["exponent"], c["omega"], c["phase"]))


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    return np.array([_rate(float(y[1]), c), 1.0])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    date = float(y[1])
    return [float(y[0]), _rate(date, c), c["critical_time"] - date]


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    rate = arr[:, 1]
    # a local maximum of the level between two recorded rows: the rate goes from + to -
    peaks = int(np.count_nonzero((rate[:-1] > 0) & (rate[1:] <= 0)))
    ratio = math.exp(2.0 * math.pi / c["omega"]) if c["omega"] > 0 else math.inf
    return {"end_date": c["start_time"] + float(times[-1]), "peaks_recorded": peaks,
            "scaling_ratio": ratio, "lowest_rate": float(rate.min())}


SYSTEMS["log-periodic"] = OdeSystem(
    "none", _rhs, ("level", "rate", "time_to_critical"), _series, _begin, _prepare, summary=_summary)
