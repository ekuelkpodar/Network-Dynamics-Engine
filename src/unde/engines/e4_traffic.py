"""A differential-equation system of engine E4 for road traffic: vehicles in
one lane that follow each other (``car-following``).

Every vehicle has a position x (its front bumper, in metres along the road)
and a speed v.  Its acceleration is the intelligent driver model of Treiber,
Hennecke and Helbing (2000), Eqs. 6 and 7:

    dv/dt = a [1 - (v/v0)^delta - (s*/s)^2],
    s* = s0 + s1 sqrt(v/v0) + T v + v dv / (2 sqrt(a b)),

where s is the gap to the rear of the vehicle in front and dv the rate at
which the vehicle approaches it (its own speed minus that of the one in
front).  All vehicles are identical.

Two roads, neither of them a network:

``ring``  a circular road of given length; vehicle i follows vehicle i - 1 and
vehicle 0 follows the last one.  The run starts with equal gaps and every
vehicle at the speed at which that gap is kept (the equilibrium of Eq. 8),
except that vehicle 0 is slower by the amount ``perturbation``.

``line``  vehicle 0 is in front; ahead of it an obstacle travels at a constant
speed (0: a standing obstacle).  The vehicles start at a common speed, the
first at a given gap behind the obstacle, the others each at the equilibrium
gap of that speed behind the one in front.

The system is deterministic: every realisation is the same.  It is registered
in :data:`unde.engines.e4_ode.SYSTEMS` and uses the engine's ``track`` hook to
follow the hardest braking, the smallest gap and the lowest speed between the
recorded times.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

Arr = NDArray[np.float64]

_NAMES = ("desired_speed", "time_headway", "max_acceleration", "comfortable_deceleration",
          "acceleration_exponent", "jam_distance", "jam_distance_1", "vehicle_length")


def idm_acceleration(v: Any, gap: Any, approach: Any, *, desired_speed: float, time_headway: float,
                     max_acceleration: float, comfortable_deceleration: float,
                     acceleration_exponent: float, jam_distance: float, jam_distance_1: float = 0.0,
                     **_unused: Any) -> Any:
    """Eq. 6 with the desired gap of Eq. 7, for speed ``v``, gap ``gap`` and rate
    of approach ``approach`` (arrays or numbers).

    The source assumes speeds between 0 and the desired speed.  For a negative
    speed, which Eq. 6 can produce when a gap is below the jam distance, the
    power is taken of the absolute value and the square root of 0; for the
    exponent 4 of the source the first is Eq. 6 as written.
    """
    v = np.asarray(v, np.float64)
    ratio = np.abs(v) / desired_speed
    wanted = (jam_distance + jam_distance_1 * np.sqrt(np.maximum(v, 0.0) / desired_speed)
              + time_headway * v
              + v * approach / (2.0 * math.sqrt(max_acceleration * comfortable_deceleration)))
    return max_acceleration * (1.0 - ratio ** acceleration_exponent - (wanted / gap) ** 2)


def idm_equilibrium_gap(v: Any, *, desired_speed: float, time_headway: float,
                        acceleration_exponent: float, jam_distance: float,
                        jam_distance_1: float = 0.0, **_unused: Any) -> Any:
    """Eq. 8: the gap at which a vehicle keeps the speed ``v`` behind one
    driving at the same speed, s*(v, 0) / sqrt(1 - (v/v0)^delta).  Infinite at
    the desired speed."""
    v = np.asarray(v, np.float64)
    wanted = jam_distance + jam_distance_1 * np.sqrt(v / desired_speed) + time_headway * v
    room = 1.0 - (v / desired_speed) ** acceleration_exponent
    with np.errstate(divide="ignore"):
        return np.where(room > 0.0, wanted / np.sqrt(np.maximum(room, 1e-300)), np.inf)


def idm_equilibrium_speed(gap: float, **p: float) -> float:
    """The speed at which the gap ``gap`` is kept: Eq. 8 solved for the speed
    (0 when the gap is not above the jam distance)."""
    if gap <= p["jam_distance"]:
        return 0.0
    v0 = p["desired_speed"]
    top = v0 * (1.0 - 1e-15)
    if float(idm_equilibrium_gap(top, **p)) <= gap:
        return v0
    return float(brentq(lambda v: float(idm_equilibrium_gap(v, **p)) - gap, 0.0, top, xtol=1e-13, rtol=1e-14))


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c: dict[str, Any] = {name: float(p[name]) for name in _NAMES}
    for name in ("desired_speed", "max_acceleration", "comfortable_deceleration", "acceleration_exponent",
                 "vehicle_length"):
        if not c[name] > 0:
            raise ValueError(f"{spec.id}: {name} must be positive")
    n = float(p["vehicles"])
    if n != int(n) or n < 1:
        raise ValueError(f"{spec.id}: vehicles must be a whole number, at least 1")
    n = int(n)
    c.update(n=n, ring=p["road"] == "ring", model={name: c[name] for name in _NAMES})
    if c["ring"]:
        length = float(p["road_length"])
        gap = length / n - c["vehicle_length"]
        if gap <= 0:
            raise ValueError(f"{spec.id}: {n} vehicles of length {c['vehicle_length']:g} do not fit on a "
                             f"road of length {length:g}")
        c.update(road_length=length, gap0=gap, speed0=idm_equilibrium_speed(gap, **c["model"]),
                 perturbation=float(p["perturbation"]))
    else:
        speed = float(p["initial_speed"])
        if not float(p["obstacle_gap"]) > 0:
            raise ValueError(f"{spec.id}: obstacle_gap must be positive")
        if n > 1 and speed >= c["desired_speed"]:
            raise ValueError(f"{spec.id}: with more than one vehicle on a line initial_speed must be "
                             "below desired_speed (the gap kept at the desired speed is infinite)")
        c.update(speed0=speed, obstacle_gap=float(p["obstacle_gap"]),
                 obstacle_speed=float(p["obstacle_speed"]),
                 gap0=float(idm_equilibrium_gap(speed, **c["model"])) if n > 1 else 0.0)
    return c


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    c, n = shared, shared["n"]
    step = c["gap0"] + c["vehicle_length"]
    x = -step * np.arange(n, dtype=np.float64)
    v = np.full(n, c["speed0"])
    if c["ring"]:
        v[0] = max(0.0, v[0] - c["perturbation"])
    y = np.concatenate([x, v])
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values: the positions of the {n} vehicles, front vehicle first, "
                             f"followed by their speeds ({2 * n} numbers)")
        y = np.asarray(init.values, np.float64)
    elif init.mode != "random":  # the mode of a run that says nothing about its start
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    seen = {"braking": -math.inf, "gap": math.inf, "speed": math.inf}
    ctx = {**shared, "seen": seen}
    _track(np.zeros(1), y[:, None], ctx)
    if not seen["gap"] > 0:
        raise ValueError("the vehicles overlap at the start")
    return ctx, y


def _gaps(t: Any, x: Arr, v: Arr, c: dict[str, Any]) -> tuple[Arr, Arr]:
    """(gap, rate of approach) of every vehicle; ``x`` and ``v`` have one row
    per vehicle and may have a second axis of times ``t``."""
    ahead_x, ahead_v = np.roll(x, 1, axis=0), np.roll(v, 1, axis=0)
    if c["ring"]:
        ahead_x[0] = ahead_x[0] + c["road_length"]
    else:
        ahead_x[0] = c["obstacle_gap"] + c["obstacle_speed"] * t + c["vehicle_length"]
        ahead_v[0] = c["obstacle_speed"]
    return ahead_x - x - c["vehicle_length"], v - ahead_v


def _accel(t: Any, x: Arr, v: Arr, c: dict[str, Any]) -> tuple[Arr, Arr]:
    gap, approach = _gaps(t, x, v, c)
    return np.asarray(idm_acceleration(v, gap, approach, **c["model"])), gap


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    n = c["n"]
    acc, _gap = _accel(t, y[:n], y[n:], c)
    return np.concatenate([y[n:], acc])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    v = y[n:]
    acc, gap = _accel(c.get("now", 0.0), y[:n], v, c)
    last = float(v.mean()) * n / c["road_length"] if c["ring"] else float(acc[0])
    return [float(v.mean()), float(v.min()), float(v.max()), float(gap.min()), last]


def _names(shared: dict[str, Any]) -> tuple[str, ...]:
    return ("mean_speed", "lowest_speed", "highest_speed", "smallest_gap",
            "flow" if shared["ring"] else "acceleration_of_first_vehicle")


def _track(ts: Arr, ys: Arr, c: dict[str, Any]) -> None:
    """Keep the hardest braking, the smallest gap and the lowest speed, and the
    time reached (the obstacle of a line moves with time)."""
    n, seen = c["n"], c["seen"]
    acc, gap = _accel(ts, ys[:n], ys[n:], c)
    seen["braking"] = max(seen["braking"], float(-acc.min()))
    seen["gap"] = min(seen["gap"], float(gap.min()))
    seen["speed"] = min(seen["speed"], float(ys[n:].min()))
    c["now"] = float(ts[-1])


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    seen = c["seen"]
    late = arr[arr.shape[0] // 2:]
    return {"hardest_braking": seen["braking"], "smallest_gap_seen": seen["gap"],
            "lowest_speed_seen": seen["speed"],
            "late_speed_range": float((late[:, 2] - late[:, 1]).max()),
            "late_mean_speed": float(late[:, 0].mean())}


def _vehicles(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    gap, _approach = _gaps(elapsed, y[:n], y[n:], c)
    x = y[:n] % c["road_length"] if c["ring"] else y[:n]
    return {"vehicle": np.arange(n), "position": np.array(x), "speed": y[n:].copy(), "gap": gap}


SYSTEMS["car-following"] = OdeSystem(
    "none", _rhs, (), _series, _begin, _prepare, names=_names, summary=_summary, track=_track,
    events=_vehicles)

__all__ = ["idm_acceleration", "idm_equilibrium_gap", "idm_equilibrium_speed"]
