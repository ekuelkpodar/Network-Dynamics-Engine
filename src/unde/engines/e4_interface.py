"""A stochastic differential-equation system of engine E4 without a network:
the height of a growing interface (Kardar, Parisi, Zhang 1986).

``interface-growth``  the source's Eq. (1) in one dimension,

    dh/dt = nu d2h/dx2 + (lambda / 2) (dh/dx)^2 + eta(x, t),
    <eta(x, t) eta(x', t')> = 2 D delta(x - x') delta(t - t'),

for the height h(x, t) of an interface above a line.  The source states the
equation for a continuous line and does no simulation of it.  Here the line is
a ring of L sites a distance dx apart (periodic boundary), and with
a_i = h_(i+1) - h_i and b_i = h_i - h_(i-1) the equation of site i is

    dh_i/dt = nu (a_i - b_i) / dx^2
              + (lambda / 2) (a_i^2 + a_i b_i + b_i^2) / (3 dx^2)
              + sqrt(2 D / dx) xi_i(t),

with independent unit white noises xi_i.  Both differences are accurate to
second order in dx.  The form of the nonlinear term is this library's choice
among the second-order ones, made for a property the source states for one
dimension: the nonlinear term does not change the stationary distribution of
the height differences, which is that of the linear equation (lambda = 0).
For the sites of a ring this holds exactly with this form: the stationary
density P of the linear equation is proportional to
exp(-(nu / (2 D dx)) sum_i a_i^2), and the nonlinear term N_i adds to dP/dt
the amount - sum_i d(N_i P)/dh_i, which is a combination of

    sum_i (b_i - a_i) P      and      sum_i N_i (a_i - b_i) P.

Both sums vanish on a ring, the second because
(a^2 + a b + b^2)(a - b) = a^3 - b^3.

The noise does not depend on the height, so the Ito and Stratonovich readings
agree and the Heun scheme of :mod:`unde.engines.sde` applies as it is.  The
scheme is explicit: the step must be short against the relaxation time of
neighbouring sites, dx^2 / nu.

The system is registered in :data:`unde.engines.e4_ode.SYSTEMS`.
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

#: largest nu dt / dx^2 accepted.  The Heun step applied to the linear part is
#: stable up to 0.5; a quarter of that keeps the fastest mode accurate as well
MAX_DIFFUSION_NUMBER = 0.125
#: most sites of the ring
MOST_SITES = 1_000_000


def growth_rate(h: Vec, nu: float, lam: float, dx: float) -> Vec:
    """The deterministic part of dh_i/dt on a ring (see the module docstring)."""
    a = np.roll(h, -1) - h
    b = h - np.roll(h, 1)
    return np.asarray((nu * (a - b) + lam * (a * a + a * b + b * b) / 6.0) / (dx * dx), np.float64)


def interface_width(h: Vec) -> float:
    """Root mean square deviation of the heights from their mean."""
    return float(np.sqrt(np.mean((h - h.mean()) ** 2)))


def _check(spec: ModelSpec, p: dict[str, Any]) -> dict[str, Any]:
    sites = float(p["sites"])
    if sites != int(sites) or not 3 <= sites <= MOST_SITES:
        raise ValueError(f"{spec.id}: sites must be a whole number between 3 and {MOST_SITES}")
    nu, lam, noise, dx, dt = (float(p[k]) for k in ("nu", "lam", "D", "dx", "dt"))
    if not (nu > 0 and dx > 0 and dt > 0):
        raise ValueError(f"{spec.id}: nu, dx and dt must be greater than 0")
    if nu * dt / (dx * dx) > MAX_DIFFUSION_NUMBER:
        raise ValueError(
            f"{spec.id}: the step dt = {dt:g} is too long for the explicit scheme: nu dt / dx^2 = "
            f"{nu * dt / (dx * dx):.3g} must not exceed {MAX_DIFFUSION_NUMBER}; lower dt to "
            f"{MAX_DIFFUSION_NUMBER * dx * dx / nu:.3g} or less")
    return {"n": int(sites), "nu": nu, "lam": lam, "D": noise, "dx": dx, "dt": dt,
            "amplitude": math.sqrt(2.0 * noise / dx)}


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    return _check(spec, p)


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """A flat interface at height 0, or the heights given.  The generator of
    the realisation drives the noise."""
    n = shared["n"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        h = np.zeros(n)
    elif init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial heights need one value per site ({n})")
        h = np.asarray(init.values, np.float64).copy()
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return {**shared, "rng": generator(seed)}, h


def _rhs(t: float, h: Vec, c: dict[str, Any]) -> Vec:
    return growth_rate(h, c["nu"], c["lam"], c["dx"])


def _noise(t: float, h: Vec, c: dict[str, Any]) -> Vec:
    """sqrt(2 D / dx) on every site: the noise of strength 2 D averaged over one cell."""
    return np.full(h.size, c["amplitude"])


def _series(h: Vec, c: dict[str, Any]) -> list[float]:
    if not np.all(np.isfinite(h)):
        raise RuntimeError("the interface heights grew beyond all bounds: the explicit scheme is "
                           "unstable for these values; lower dt (or lambda, or the noise strength)")
    slope = np.abs(np.roll(h, -1) - h).max() / c["dx"]
    return [interface_width(h), float(h.mean()), float(slope)]


def fitted_growth_exponent(times: Arr, width: Arr) -> float:
    """Slope of log width against log time over the last nine tenths of the
    record (least squares); ``nan`` when fewer than three usable points."""
    use = (times >= 0.1 * times[-1]) & (times > 0) & (width > 0) if times.size else np.zeros(0, bool)
    if np.count_nonzero(use) < 3:
        return math.nan
    return float(np.polyfit(np.log(times[use]), np.log(width[use]), 1)[0])


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    n, dx = c["n"], c["dx"]
    elapsed = float(times[-1])
    return {"growth_exponent": fitted_growth_exponent(times, arr[:, 0]),
            # stationary width of the linear equation on this ring, which the
            # nonlinear term leaves unchanged: w^2 = (D dx / nu) (n^2 - 1) / (12 n)
            "stationary_width": math.sqrt(c["D"] * dx / c["nu"] * (n * n - 1.0) / (12.0 * n)),
            "mean_velocity": float(arr[-1, 1] - arr[0, 1]) / elapsed if elapsed > 0 else math.nan}


def _sites(h: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    return {"site": np.arange(h.size, dtype=np.int64), "height": h.copy()}


SYSTEMS["interface-growth"] = OdeSystem(
    "none", _rhs, ("width", "mean_height", "steepest_slope"), _series, _begin, _prepare,
    summary=_summary, noise=_noise, events=_sites)
