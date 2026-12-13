"""Two systems of engine E4 without a network of links.

``lorenz96`` (Lorenz and Emanuel 1998, Eq. 1): J variables X_1 ... X_J at
equally spaced sites around a circle,

    dX_j/dt = (X_{j+1} - X_{j-2}) X_{j-1} - X_j + F,

with the indices counted around the circle.  The quadratic terms stand for
advection and conserve the energy sum_j X_j^2 / 2, the linear term is
dissipation, F is a constant forcing.  The site number increases eastward.
Besides the J variables the state holds the time and the time integrals of
the mean over the sites of X and of X^2, from which the long-term mean and
standard deviation are reported, and, when asked for, a second solution that starts a
small distance away (a twin), from which the growth of a small error is read.

``stommel`` (Stommel 1961, the two-vessel experiment): the dimensionless
salinity x and temperature y of one of two stirred vessels that exchange
water at a rate set by their density difference,

    dy/dtau = 1 - y - |f| y,
    dx/dtau = delta (1 - x) - |f| x,        lambda f = -y + R x.

The flow f through the capillary enters with its absolute value: the exchange
does not depend on its direction.

Both are deterministic; realisations differ only in a start drawn at random.
The systems are registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec
from .stepped import generator

Arr = NDArray[np.float64]
#: most sites a run accepts (the right-hand side costs one pass over the sites)
MAX_SITES = 100_000
#: accumulated quantities after the variables: time, integral of mean X, of mean X^2
EXTRA = 3
#: the error of the twin counts as small, for the doubling time, below this value
SMALL_ERROR = 1.0


# ------------------------------------------------------------- lorenz96
def lorenz96_tendency(x: Arr, forcing: float) -> Arr:
    """Eq. 1 for the sites along the first axis of ``x``:
    (X_{j+1} - X_{j-2}) X_{j-1} - X_j + F."""
    return np.asarray((np.roll(x, -1, axis=0) - np.roll(x, 2, axis=0)) * np.roll(x, 1, axis=0)
                      - x + forcing)


def _lorenz_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = float(p["sites"])
    if n != int(n) or not 4 <= n <= MAX_SITES:
        raise ValueError(f"{spec.id}: sites must be a whole number between 4 and {MAX_SITES} "
                         "(the equation of a site involves four different sites)")
    return {"n": int(n), "F": float(p["forcing"]), "start": p["start"],
            "offset": float(p["twin_offset"])}


def _lorenz_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The start of the source's Sec. 4 (every X_j drawn from a Gaussian with
    mean F/4 and standard deviation F/2), the start of its Fig. 1 (X_j = F with
    one variable multiplied by 1.001), or the J values given.  The twin is the
    same state with ``twin_offset`` added to one variable (Fig. 4)."""
    n, forcing = shared["n"], shared["F"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial values must be one number per site ({n})")
        x = np.asarray(init.values, np.float64)
    elif init.mode != "random":  # "random" is the mode of a run that says nothing about its start
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    elif shared["start"] == "random":
        x = generator(seed).normal(forcing / 4.0, abs(forcing) / 2.0, n)
    else:
        x = np.full(n, forcing)
        x[n // 2 - 1] *= 1.001  # site J/2 counted from 1: site 20 of 40, as in Fig. 1
    parts = [x]
    if shared["offset"] != 0.0:
        twin = x.copy()
        twin[min(10, n) - 1] += shared["offset"]  # site 10 counted from 1, as in Fig. 4
        parts.append(twin)
    return dict(shared), np.concatenate([*parts, np.zeros(EXTRA)])


def _lorenz_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 1 for the solution and for the twin, then the three accumulated
    quantities: the time itself and the integrals of the site means of X and X^2."""
    n = c["n"]
    copies = (y.size - EXTRA) // n
    x = y[:n * copies].reshape(copies, n).T
    out = np.empty_like(y)
    out[:n * copies] = lorenz96_tendency(x, c["F"]).T.ravel()
    first = x[:, 0]
    out[-3] = 1.0
    out[-2] = first.mean()
    out[-1] = (first * first).mean()
    return out


def _lorenz_error(y: Vec, n: int) -> float:
    """Root-mean-square difference between the twin and the solution; 0 without a twin."""
    if y.size < 2 * n + EXTRA:
        return 0.0
    return float(np.sqrt(np.mean((y[n:2 * n] - y[:n]) ** 2)))


def _lorenz_series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    x = y[:n]
    mean, sd = float(x.mean()), float(x.std())
    elapsed = float(y[-3])
    if elapsed > 0:  # averages over the sites and over the time since the start
        running_mean = float(y[-2]) / elapsed
        running_sd = math.sqrt(max(float(y[-1]) / elapsed - running_mean ** 2, 0.0))
    else:
        running_mean, running_sd = mean, sd
    return [mean, sd, running_mean, running_sd, _lorenz_error(y, n)]


def _lorenz_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    """Averages over the sites and over the second half of the run, the
    doubling time of the twin's error while it is small, and its
    root-mean-square size over the second half of the run."""
    out: dict[str, Any] = {"late_mean": math.nan, "late_sd": math.nan,
                           "late_energy_ratio": math.nan, "error_doubling_time": math.nan,
                           "late_twin_error": math.nan}
    half = arr.shape[0] // 2
    span = float(times[-1] - times[half]) if arr.shape[0] > 1 else 0.0
    if span > 0:
        # the integrals of the mean and of the mean square, back from the running averages
        first = arr[:, 2] * times
        second = (arr[:, 3] ** 2 + arr[:, 2] ** 2) * times
        mean = float(first[-1] - first[half]) / span
        square = float(second[-1] - second[half]) / span
        out["late_mean"] = mean
        out["late_sd"] = math.sqrt(max(square - mean * mean, 0.0))
        if c["F"] * mean != 0:
            out["late_energy_ratio"] = square / (c["F"] * mean)
    error = arr[:, 4]
    if c["offset"] != 0.0:
        out["late_twin_error"] = float(np.sqrt(np.mean(error[half:] ** 2)))
        large = np.flatnonzero(error >= SMALL_ERROR)
        last = int(large[0]) if large.size else error.size
        if last >= 3 and np.all(error[:last] > 0):
            slope = float(np.polyfit(times[:last], np.log(error[:last]), 1)[0])
            if slope > 0:
                out["error_doubling_time"] = math.log(2.0) / slope
    return out


def _lorenz_events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    out: dict[str, NDArray[Any]] = {"x": y[:n].copy()}
    if y.size >= 2 * n + EXTRA:
        out["twin_x"] = y[n:2 * n].copy()
    return out


# -------------------------------------------------------------- stommel
def stommel_tendency(x: float, y: float, ratio: float, delta: float, lam: float) -> tuple[float, float]:
    """(dx/dtau, dy/dtau) of the two-vessel experiment, with the flow
    f = (-y + R x) / lambda eliminated."""
    exchange = abs(-y + ratio * x) / lam
    return delta * (1.0 - x) - exchange * x, 1.0 - y - exchange * y


def _stommel_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    out = {"R": float(p["density_ratio"]), "delta": float(p["transfer_ratio"]),
           "lam": float(p["resistance"]), "start": p["start"],
           "x0": float(p["salinity_start"]), "y0": float(p["temperature_start"])}
    if not out["lam"] > 0:
        raise ValueError(f"{spec.id}: resistance (lambda) must be positive; the source defines it so")
    if not out["delta"] > 0:
        raise ValueError(f"{spec.id}: transfer_ratio (delta) must be positive")
    return out


def _stommel_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """(x, y) at the start: the two parameters, a point drawn uniformly from the
    unit square, or the two values given."""
    if init.mode == "values":
        if init.values is None or len(init.values) != 2:
            raise ValueError("initial values must be two numbers: salinity x, then temperature y")
        start = np.asarray(init.values, np.float64)
    elif init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    elif shared["start"] == "random":
        start = generator(seed).random(2)
    else:
        start = np.array([shared["x0"], shared["y0"]])
    return dict(shared), start


def _stommel_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    return np.array(stommel_tendency(float(y[0]), float(y[1]), c["R"], c["delta"], c["lam"]))


def _stommel_series(y: Vec, c: dict[str, Any]) -> list[float]:
    x, temp = float(y[0]), float(y[1])
    return [x, temp, (-temp + c["R"] * x) / c["lam"]]


def _stommel_summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    tail = arr[arr.shape[0] - max(arr.shape[0] // 10, 1) - 1:, :2]
    return {"salinity_dominated": int(arr[-1, 2] > 0),
            "late_change": float((tail.max(axis=0) - tail.min(axis=0)).max())}


SYSTEMS["lorenz96"] = OdeSystem(
    "none", _lorenz_rhs, ("mean", "sd", "running_mean", "running_sd", "twin_error"),
    _lorenz_series, _lorenz_begin, _lorenz_prepare, summary=_lorenz_summary, events=_lorenz_events)
SYSTEMS["stommel"] = OdeSystem(
    "none", _stommel_rhs, ("salinity", "temperature", "flow"), _stommel_series, _stommel_begin,
    _stommel_prepare, summary=_stommel_summary)
