"""Limit-cycle oscillators with all-to-all coupling, for engine E4.

``stuart-landau``  N oscillators, each a point z_j of the complex plane,

    dz_j/dt = (1 - |z_j|^2 + i omega_j) z_j + (K/N) sum_i (z_i - z_j)
            = (1 - |z_j|^2 + i omega_j) z_j + K (zbar - z_j),

where zbar is the centroid of all the points (Matthews, Mirollo and Strogatz
1991, Eqs. 2.2-2.4).  Alone, an oscillator settles on the unit circle and turns
at its natural frequency omega_j.  The frequencies are the fixed quantiles of
one of four distributions (their Table 1), so nothing is random except the
starting points.  There is no network of links: the source defines the model
for coupling of every oscillator to every other only.

The state integrated is the 2N real numbers (Re z_1..N, Im z_1..N).  The
source integrated with a fourth-order Runge-Kutta scheme of step 0.25; here the
adaptive scheme of the engine (DOP853) is used, to the engine's tolerances.

The solver's steps shorten in proportion to the fastest natural frequency, and
the outermost quantiles of the Lorentzian grow in proportion to the number of
oscillators, so the work of a run has no bound set by its time limit alone.
The system therefore drives the solver itself and counts oscillator updates
(evaluations of the right-hand side times N); a run that reaches ``MAX_WORK``
of them ends there with the reason ``size-limit``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import DOP853

from ..analytic_oscillators3 import stuart_landau_frequencies
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import ATOL, RTOL, SYSTEMS, OdeSystem, Vec
from .stepped import generator

#: the largest population accepted (the work per step grows in proportion to it)
MAX_OSCILLATORS = 100_000
#: ceiling on the oscillator updates of one run (the default run of 800
#: oscillators for 100 time units needs about 5e6; the ceiling is a few minutes)
MAX_WORK = 5_000_000_000


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n, k, width = float(p["oscillators"]), float(p["coupling"]), float(p["width"])
    if n != int(n):
        raise ValueError(f"{spec.id}: oscillators must be a whole number")
    if not 2 <= n <= MAX_OSCILLATORS:
        raise ValueError(f"{spec.id}: oscillators must be from 2 to {MAX_OSCILLATORS}")
    if k < 0 or width < 0:
        raise ValueError(f"{spec.id}: coupling and width must not be negative")
    if p["start"] == "circle" and k >= 1:
        raise ValueError(f"{spec.id}: the start 'circle' places the oscillators on the circle of radius "
                         "sqrt(1 - coupling), which needs a coupling below 1")
    return {"n": int(n), "k": k, "start": p["start"],
            "omega": stuart_landau_frequencies(p["frequencies"], int(n), width)}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """The three kinds of initial condition of the source's Sec. 3, or given values."""
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 * n:
            raise ValueError(f"initial values: the {n} real parts, then the {n} imaginary parts")
        return {**shared, "work": 0}, np.asarray(init.values, np.float64).copy()
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    rng = generator(seed)
    if shared["start"] == "square":
        y = rng.uniform(-1.0, 1.0, 2 * n)
    elif shared["start"] == "aligned":
        y = np.concatenate([np.ones(n), np.zeros(n)])
    else:
        angle = rng.uniform(0.0, 2 * math.pi, n)
        y = math.sqrt(1.0 - shared["k"]) * np.concatenate([np.cos(angle), np.sin(angle)])
    return {**shared, "work": 0}, y


def _advance(y: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Integrate from ``t0`` to ``t1`` as ``solve_ivp`` would, step by step, and
    stop the run where the ceiling on the work is reached."""
    solver = DOP853(lambda t, state: _rhs(t, state, c), t0, y, t1, rtol=RTOL, atol=ATOL)
    n, done = c["n"], 0
    status = "running"
    while status == "running":
        message = solver.step()
        status = str(solver.status)  # 'running', 'finished' (the end reached) or 'failed'
        if status == "failed":
            raise RuntimeError(f"integration failed: {message}")
        c["work"] += (solver.nfev - done) * n
        done = solver.nfev
        if c["work"] >= MAX_WORK and status == "running":
            c["ended"], c["ended_at"] = "size-limit", float(solver.t)
            break
    return np.asarray(solver.y, np.float64)


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 2.4 in real and imaginary parts."""
    n, k, omega = c["n"], c["k"], c["omega"]
    x, v = y[:n], y[n:]
    grow = 1.0 - k - x * x - v * v
    return np.concatenate([grow * x - omega * v + k * x.mean(), grow * v + omega * x + k * v.mean()])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    x, v = y[:n], y[n:]
    radius = np.hypot(x, v)
    rate = _rhs(0.0, y, c)
    cx, cy = float(x.mean()), float(v.mean())
    return [math.hypot(cx, cy), cx, cy, float(radius.mean()), float(radius.max()),
            float(np.hypot(rate[:n], rate[n:]).max())]


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    late = arr[arr.shape[0] // 2:, 0]
    return {"late_mean_R": float(late.mean()), "late_min_R": float(late.min()),
            "late_max_R": float(late.max()), "oscillator_updates": int(c["work"])}


def _events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    x, v = y[:n], y[n:]
    rate = _rhs(0.0, y, c)
    return {"natural_frequency": c["omega"].copy(), "x": x.copy(), "y": v.copy(),
            "amplitude": np.hypot(x, v), "phase": np.arctan2(v, x),
            "speed": np.hypot(rate[:n], rate[n:])}


SYSTEMS["stuart-landau"] = OdeSystem(
    "none", _rhs, ("R", "X", "Y", "mean_amplitude", "max_amplitude", "max_speed"), _series, _begin,
    _prepare, summary=_summary, events=_events, advance=_advance)
