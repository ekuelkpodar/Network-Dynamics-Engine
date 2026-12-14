"""A differential-equation system of engine E4: the two-factor worm model of
Zou, Gong and Towsley (2002), their Eq. (17).  It has no network: every host
can reach every other host directly (the source's 'worms without topology
constraint').

``two-factor-worm``  the numbers of hosts that are susceptible (S), infectious
(I), removed after having been infectious (R) and removed while still
susceptible (Q), with N = S + I + R + Q constant and J = I + R the hosts
infected so far:

    dS/dt = -beta(t) S I - dQ/dt
    dI/dt =  beta(t) S I - gamma I            (the source's Eq. 18)
    dR/dt =  gamma I                          (Eq. 14)
    dQ/dt =  mu S J                           (Eq. 15)
    beta(t) = beta0 (1 - I/N)^eta             (Eq. 16)

The parameters of this library are the rates of a whole population,
``infection_rate`` = beta0 N and ``immunisation_rate`` = mu N, because the
source gives its values in that form (beta0 = 0.8/N, mu = 0.06/N).

The source's Fig. 7 is not the solution of these equations with the printed
values; it is matched by the same equations with dQ/dt = mu S I (see
REGISTRY_ISSUES 23.A.3).  That reading is offered as the value ``infectious``
of the parameter ``immunisation_driver``; the printed equation, ``infected``,
is the default.

A fifth variable, not coupled to the others, is the number of infected hosts
of the classical simple epidemic model, the source's Eq. (1), dJ/dt =
beta0 J (N - J), from the same start: the curve the source draws for
comparison in its Fig. 7.

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

_RATES = ("infection_rate", "sensitivity", "removal_rate", "immunisation_rate")
DRIVERS = ("infected", "infectious")


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c: dict[str, Any] = {name: float(p[name]) for name in (*_RATES, "hosts", "infectious_0")}
    if not c["hosts"] > 0:
        raise ValueError(f"{spec.id}: hosts must be greater than 0")
    if c["infectious_0"] > c["hosts"]:
        raise ValueError(f"{spec.id}: infectious_0 must not exceed hosts")
    if p["immunisation_driver"] not in DRIVERS:
        raise ValueError(f"{spec.id}: immunisation_driver must be one of {', '.join(DRIVERS)}")
    c["by_infected"] = p["immunisation_driver"] == "infected"
    return c


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The state is (S, I, R, Q, J of the simple epidemic model)."""
    n = shared["hosts"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        i0 = shared["infectious_0"]
        start = [n - i0, i0, 0.0, 0.0]
    elif init.mode == "values":
        v = init.values
        if v is None or len(v) != 4 or min(v) < 0 or abs(sum(v) - n) > 1e-9 * n:
            raise ValueError("initial values: the numbers of susceptible, infectious, removed "
                             "infectious and removed susceptible hosts, none negative, adding up "
                             "to the parameter hosts")
        start = [float(x) for x in v]
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    y = np.array([*start, start[1] + start[2]])
    return {**shared, "start": y.copy(), "peak": (0.0, float(y[1]))}, y


def _beta(i: float, c: dict[str, Any]) -> float:
    """beta(t) of Eq. (16): the rate per pair of hosts."""
    n = c["hosts"]
    slowed: float = max(0.0, 1.0 - i / n) ** c["sensitivity"] if c["sensitivity"] > 0 else 1.0
    return float(c["infection_rate"]) / float(n) * slowed


def worm_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. (17) of the source, and its Eq. (1) for the last component."""
    s, i, r, _q, simple = y
    n = c["hosts"]
    new = _beta(float(i), c) * s * i
    immunised = c["immunisation_rate"] / n * s * (i + r if c["by_infected"] else i)
    removed = c["removal_rate"] * i
    return np.array([-new - immunised, new - removed, removed, immunised,
                     c["infection_rate"] / n * simple * (n - simple)])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    s, i, r, q, simple = (float(x) for x in y)
    return [s, i, r, q, i + r, _beta(i, c) * c["hosts"], simple]


def _track(times: Vec, states: NDArray[np.float64], c: dict[str, Any]) -> None:
    """Keep the largest number of infectious hosts seen between recorded times,
    with its time (a parabola through the three samples around the largest)."""
    i = states[1]
    k = int(np.argmax(i))
    t_top, top = float(times[k]), float(i[k])
    if 0 < k < i.size - 1:
        t3, i3 = times[k - 1:k + 2] - times[k], i[k - 1:k + 2]
        a, b, _c0 = np.polyfit(t3, i3, 2)
        if a < 0 and t3[0] <= -b / (2 * a) <= t3[2]:
            shift = -b / (2 * a)
            t_top, top = t_top + float(shift), float(np.polyval([a, b, _c0], shift))
    if top > c["peak"][1]:
        c["peak"] = (t_top, top)


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    n = c["hosts"]
    s0, i0 = float(c["start"][0]), float(c["start"][1])
    return {"peak_infectious": c["peak"][1], "peak_time": c["peak"][0],
            "infected_share": float(arr[-1, 4]) / n,
            "immunised_share": float(arr[-1, 3]) / n,
            "initial_growth_rate": _beta(i0, c) * s0 - c["removal_rate"]}


SYSTEMS["two-factor-worm"] = OdeSystem(
    "none", worm_rhs,
    ("susceptible", "infectious", "removed_infectious", "removed_susceptible", "infected",
     "infection_rate", "simple_epidemic"),
    _series, _begin, _prepare, summary=_summary, track=_track)
