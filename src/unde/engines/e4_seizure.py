"""A differential-equation system of engine E4 without a network: the
Epileptor, five state variables that produce seizure-like events (Jirsa,
Stacey, Quilichini, Ivanov, Bernard 2014).

``epileptor``  the equations of the source's section 'The Epileptor':

    dx1/dt = y1 - f1(x1, x2) - z + I_rest1
    dy1/dt = y0 - 5 x1^2 - y1
    dz/dt  = (4 (x1 - x0) - z) / tau0
    dx2/dt = -y2 + x2 - x2^3 + I_rest2 + 0.002 g(x1) - 0.3 (z - 3.5)
    dy2/dt = (-y2 + f2(x2)) / tau2

    g(x1)  = integral from t0 to t of exp(-gamma (t - s)) x1(s) ds
    f1     = x1^3 - 3 x1^2                  if x1 < 0
             (x2 - 0.6 (z - 4)^2) x1        if x1 >= 0
    f2     = 0                              if x2 < -0.25
             6 (x2 + 0.25)                  if x2 >= -0.25

(x1, y1) is the first subsystem (fast discharges), (x2, y2) the second
(spike-and-wave events), z the slow permittivity variable.  The integral is
carried as a sixth variable u with du/dt = -gamma (u - 0.1 x1) and
0.002 g = 2 u, the form given in the source's supplementary material; u(0) = 0
because the integral starts at the start of the run.

The source adds Gaussian white noise to the equations of the two subsystems.
Without noise the system is integrated by the engine's adaptive method; with
noise by the fixed-step stochastic Heun scheme of :mod:`unde.engines.sde` (the
source uses Euler-Maruyama; the noise is additive, so both schemes converge to
the same solution).

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import ATOL, OUTPUT_STEPS, RTOL, SYSTEMS, OdeSystem, Vec
from .sde import heun_steps, heun_stratonovich
from .stepped import generator

#: initial values of (x1, y1, z, x2, y2) in the source's section 'The Epileptor'
SOURCE_START = (0.0, 5.0, 3.0, 0.0, 0.0)
#: a seizure-like event is counted from the time the running mean of x1 rises
#: above the first value until it falls below the second (this library's measure)
SEIZURE_ON, SEIZURE_OFF = -0.5, -1.0
#: most fixed steps of one run with noise
MOST_STEPS = 20_000_000


def epileptor_rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Right-hand side for the state (x1, y1, z, x2, y2, u)."""
    x1, y1, z, x2, y2, u = (float(v) for v in y)
    f1 = x1 ** 3 - 3.0 * x1 * x1 if x1 < 0.0 else (x2 - 0.6 * (z - 4.0) ** 2) * x1
    f2 = 0.0 if x2 < -0.25 else 6.0 * (x2 + 0.25)
    return np.array([
        y1 - f1 - z + c["i_rest1"],
        c["y0"] - 5.0 * x1 * x1 - y1,
        (4.0 * (x1 - c["x0"]) - z) / c["tau0"],
        -y2 + x2 - x2 ** 3 + c["i_rest2"] + 2.0 * u - 0.3 * (z - 3.5),
        (-y2 + f2) / c["tau2"],
        -c["gamma"] * (u - 0.1 * x1),
    ])


def _amplitude(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    return np.asarray(c["amplitude"], np.float64)


def resting_state(x0: float, y0: float, i_rest1: float) -> tuple[float, float, float]:
    """The equilibrium (x1, y1, z) of the first subsystem and z with x1 < 0.

    There f1 = x1^3 - 3 x1^2 does not involve the second subsystem, and the
    three equations give x1^3 + 2 x1^2 + 4 x1 - 4 x0 - y0 - I_rest1 = 0, whose
    left side increases with x1: exactly one real root.  Raises ``ValueError``
    if that root is not negative.
    """
    roots = np.roots([1.0, 2.0, 4.0, -4.0 * x0 - y0 - i_rest1])
    x1 = float(roots[np.argmin(np.abs(roots.imag))].real)
    if x1 >= 0.0:
        raise ValueError("the equilibrium of these equations does not lie at x1 < 0")
    return x1, y0 - 5.0 * x1 * x1, 4.0 * (x1 - x0)


def critical_excitability(y0: float, i_rest1: float) -> float:
    """The x0 at which the resting state sits on the fold of the fast subsystem.

    For fixed z the first subsystem rests where z = y0 + I_rest1 - x1^3 - 2 x1^2;
    this curve turns at x1 = -4/3.  The resting state of the whole system lies
    on the stable branch (x1 < -4/3) when x0 is below the value returned, up
    to a correction of the order of 1/tau0 (own calculation from the source's
    equations).
    """
    x1 = -4.0 / 3.0
    z = y0 + i_rest1 - x1 ** 3 - 2.0 * x1 * x1
    return x1 - z / 4.0


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c: dict[str, Any] = {name: float(p[name]) for name in (
        "x0", "y0", "tau0", "tau2", "i_rest1", "i_rest2", "gamma", "noise1", "noise2", "dt")}
    for name in ("tau0", "tau2", "gamma", "dt"):
        if not c[name] > 0.0:
            raise ValueError(f"{spec.id}: {name} must be greater than 0")
    s1, s2 = math.sqrt(c["noise1"]), math.sqrt(c["noise2"])
    c["amplitude"] = (s1, s1, 0.0, s2, s2, 0.0)
    c["noisy"] = s1 > 0.0 or s2 > 0.0
    return c


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Explicit values (x1, y1, z, x2, y2) win; otherwise the source's start."""
    if init.mode == "values":
        if init.values is None or len(init.values) != 5:
            raise ValueError("initial values: the five numbers x1, y1, z, x2, y2")
        start = [float(v) for v in init.values]
    elif init.mode == "random":
        start = list(SOURCE_START)
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "rng": generator(seed)}, np.array([*start, 0.0])


def _advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    if not c["noisy"]:
        sol = solve_ivp(epileptor_rhs, (t0, t1), y, method="DOP853", rtol=RTOL, atol=ATOL, args=(c,))
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        return np.asarray(sol.y[:, -1])
    n = heun_steps(t0, t1, c["dt"])
    # every recorded interval has the same length: refuse before any work is done
    if n * OUTPUT_STEPS > MOST_STEPS:
        raise ValueError(f"a run with noise takes at most {MOST_STEPS} steps of length dt: "
                         "shorten the run or raise dt")
    return heun_stratonovich(epileptor_rhs, _amplitude, y, t0, t1, n, c["rng"], c)


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    x1, y1, z, x2, y2, u = (float(v) for v in y)
    return [x1, y1, z, x2, y2, x1 + x2, 10.0 * u]


def seizure_intervals(times: NDArray[np.float64], running_mean: NDArray[np.float64],
                      skip: float = 0.0) -> list[tuple[float, float]]:
    """(start, end) of every seizure-like event among the recorded rows: from
    the first row at which the running mean of x1 is above ``SEIZURE_ON`` to
    the first later row at which it is below ``SEIZURE_OFF``.  An event still
    going on at the last row has end NaN.  Rows before the time ``skip`` are
    not used: the running mean starts at 0 whatever x1 is, and needs a few of
    its time constants to mean anything."""
    out: list[tuple[float, float]] = []
    start: float | None = None
    for t, m in zip(times, running_mean, strict=True):
        if t < skip:
            continue
        if start is None and m > SEIZURE_ON:
            start = float(t)
        elif start is not None and m < SEIZURE_OFF:
            out.append((start, float(t)))
            start = None
    if start is not None:
        out.append((start, float("nan")))
    return out


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    found = seizure_intervals(times, arr[:, 6], 3.0 / c["gamma"])
    starts = np.array([a for a, _ in found])
    lengths = np.array([b - a for a, b in found if not math.isnan(b)])
    out: dict[str, Any] = {
        "seizures": len(found),
        "mean_seizure_length": float(lengths.mean()) if lengths.size else float("nan"),
        "mean_time_between_seizure_starts": float(np.diff(starts).mean()) if starts.size > 1
        else float("nan"),
        "critical_x0": critical_excitability(c["y0"], c["i_rest1"]),
    }
    try:
        out["resting_x1"] = resting_state(c["x0"], c["y0"], c["i_rest1"])[0]
    except ValueError:
        out["resting_x1"] = float("nan")
    return out


SYSTEMS["epileptor"] = OdeSystem(
    "none", epileptor_rhs, ("x1", "y1", "z", "x2", "y2", "x1_plus_x2", "x1_running_mean"),
    _series, _begin, _prepare, summary=_summary, advance=_advance)
