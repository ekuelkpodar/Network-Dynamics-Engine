"""A system of engine E4: the fire-diffuse-fire model of calcium waves (Dawson,
Keizer, Pearson 1999), registered in :data:`unde.engines.e4_ode.SYSTEMS` when
this module is imported.

``fire-diffuse-fire``  release sites at the points x_i = i d of a line, in a
medium in which calcium diffuses.  The concentration c(x, t), averaged over
the directions across the line, obeys the source's Eq. 9,

    dc/dt = D d2c/dx2 + (sigma / (d^2 tau)) sum_i delta(x - x_i) H(t - t_i) H(t_i + tau - t),

where t_i is the first time at which the concentration at site i reaches the
threshold c_T: from then on the site releases at the constant rate sigma / tau
for a time tau, once.  Before any release c equals the basal level c_b.

Nothing is discretised.  The equation is linear between firings, so its
solution is a sum over the sites that have fired.  In the units of the source
(lengths in d, times in d^2 / D, u = (c - c_b) / (c_T - c_b)),

    u(x, t) = Gamma sum_i K(x - i, t - t_i),
    K(x, s) = (1 / beta) int_{max(s - beta, 0)}^{s} G(x, r) dr,
    G(x, r) = exp(-x^2 / 4 r) / sqrt(4 pi r),

with Gamma = (sigma / d^3) / (c_T - c_b) and beta = D tau / d^2 (Eqs. 1-2), and
the integral of the heat kernel is known in closed form
(:func:`fdf_released`).  For beta = 0 a site releases everything at once and
K = G.  The engine scans time in steps of ``scan_step``; in a step at whose
end the level at the next unfired site is at or above 1 the crossing is located with
Brent's method and the site fires at its crossing time.  A crossing would be
missed only if a level rose above 1 and fell below it again inside one scan
step.

The array is finite (``sites`` sites) on an unbounded line.  The wave is
started at its first ``initial_sites`` sites, which either all fire at time 0
(``start`` = "block") or have fired one after the other at the pace of the
steady wave, the last of them at time 0 (``start`` = "steady-wave").
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import erfc

from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

#: the largest array accepted (the cost of a scan step grows with its square)
MAX_SITES = 2000
#: micromoles per cubic micrometre, in micromolar (1 um^3 = 1e-15 litre)
UMOL_PER_UM3 = 1e15
#: below this ratio of the release time to the time since firing, the release
#: is taken as instantaneous at the middle of its duration (see ``fdf_kernel``)
_SHORT = 1e-5


def fdf_released(x: Any, t: Any) -> NDArray[np.float64]:
    """int_0^t exp(-x^2 / 4 r) / sqrt(4 pi r) dr
    = sqrt(t / pi) exp(-x^2 / 4 t) - (|x| / 2) erfc(|x| / (2 sqrt(t))), and 0 for t <= 0:
    the level at distance x from a unit source that has been releasing at unit
    rate for a time t (diffusion coefficient 1)."""
    x, t = np.abs(np.asarray(x, np.float64)), np.asarray(t, np.float64)
    safe = np.where(t > 0, t, 1.0)
    value = np.sqrt(safe / math.pi) * np.exp(-x * x / (4.0 * safe)) - 0.5 * x * erfc(x / (2.0 * np.sqrt(safe)))
    return np.asarray(np.where(t > 0, value, 0.0), np.float64)


def _heat(x: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
    safe = np.where(s > 0, s, 1.0)
    return np.asarray(np.where(s > 0, np.exp(-x * x / (4.0 * safe)) / np.sqrt(4.0 * math.pi * safe), 0.0))


def fdf_kernel(x: Any, s: Any, beta: float) -> NDArray[np.float64]:
    """K(x, s): the level at distance x, a time s after a site began to release a
    unit amount at a constant rate during a time ``beta`` (all in the source's
    units).  ``beta`` = 0 is an instantaneous release.

    For beta > 0 it is the difference of two values of :func:`fdf_released`
    divided by beta.  When beta is below 1e-5 of s that difference loses digits
    to rounding, and the release is put at the middle of its duration instead,
    K = G(x, s - beta / 2); the relative error of that is of order (beta / s)^2.
    """
    x, s = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(s, np.float64))
    if beta == 0.0:
        return _heat(x, s)
    exact = (fdf_released(x, s) - fdf_released(x, s - beta)) / beta
    return np.asarray(np.where(beta < _SHORT * s, _heat(x, s - 0.5 * beta), exact))


def fdf_level(x: Any, t: float, fired_at: NDArray[np.float64], gamma: float, beta: float) -> NDArray[np.float64]:
    """u(x, t) = (c - c_b) / (c_T - c_b) at the positions ``x`` (in site spacings;
    site i is at x = i) at time ``t`` (in units of d^2 / D), given the times at
    which the sites began to fire (infinite for a site that has not)."""
    x = np.atleast_1d(np.asarray(x, np.float64))
    done = np.flatnonzero(fired_at <= t)
    if done.size == 0:
        return np.zeros(x.shape)
    kernel = fdf_kernel(x[..., None] - done.astype(np.float64), t - fired_at[done], beta)
    return np.asarray(gamma * kernel.sum(axis=-1), np.float64)


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n, first = float(p["sites"]), float(p["initial_sites"])
    if n != int(n) or not 2 <= n <= MAX_SITES:
        raise ValueError(f"{spec.id}: sites must be a whole number from 2 to {MAX_SITES}")
    if first != int(first) or not 1 <= first <= n:
        raise ValueError(f"{spec.id}: initial_sites must be a whole number from 1 to the number of sites")
    d, diffusion, tau = float(p["spacing"]), float(p["diffusion"]), float(p["open_time"])
    threshold, basal, release = float(p["threshold"]), float(p["basal"]), float(p["release"])
    scan = float(p["scan_step"])
    if not (d > 0 and diffusion > 0):
        raise ValueError(f"{spec.id}: spacing and diffusion must be positive")
    if tau < 0 or release < 0 or basal < 0:
        raise ValueError(f"{spec.id}: open_time, release and basal must not be negative")
    if not threshold > basal:
        raise ValueError(f"{spec.id}: threshold must be above the basal concentration")
    if not scan > 0:
        raise ValueError(f"{spec.id}: scan_step must be positive")
    unit = d * d / diffusion
    beta, gamma = tau / unit, release / d ** 3 * UMOL_PER_UM3 / (threshold - basal)
    pace = 0.0
    if p["start"] == "steady-wave":
        from ..analytic_transients import fdf_wave_speed
        try:
            pace = 1.0 / fdf_wave_speed(gamma, beta)
        except ValueError as err:
            raise ValueError(f"{spec.id}: start 'steady-wave' is not possible: {err}") from None
    return {"n": int(n), "first": int(first), "d": d, "unit": unit, "beta": beta, "gamma": gamma,
            "scan": scan, "basal": basal, "span": threshold - basal, "pace": pace}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model: the wave is "
                         "started by the parameter initial_sites")
    first = shared["first"]
    fired_at = np.full(shared["n"], np.inf)
    # a block: all at time 0 (pace 0); otherwise one interval of the steady wave apart
    fired_at[:first] = (np.arange(first) - (first - 1.0)) * shared["pace"] + 0.0
    return dict(shared), fired_at


def _advance(fired_at: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    """Fire, in order of time, every site whose level reaches 1 between t0 and t1 (seconds).

    The sites that have fired are always the first m of the array, and only
    site m has to be watched: every kernel falls with distance, so beyond the
    last site that has fired the level falls with distance too, and site m
    reaches the threshold before any site further on.
    """
    gamma, beta, scan = c["gamma"], c["beta"], c["scan"]
    t, end = t0 / c["unit"], t1 / c["unit"]

    def excess(s: float, j: int) -> float:
        return float(fdf_level(float(j), s, fired_at, gamma, beta)[0]) - 1.0

    m = int(np.count_nonzero(np.isfinite(fired_at)))
    while t < end and m < c["n"]:
        nxt = min(t + scan, end)
        if excess(nxt, m) < 0.0:
            t = nxt
            continue
        t = t if excess(t, m) >= 0.0 else float(brentq(excess, t, nxt, args=(m,), xtol=1e-14))
        fired_at[m] = t
        m += 1
    return fired_at


def _series(fired_at: Vec, c: dict[str, Any]) -> list[float]:
    """One row.  The engine does not pass the time, so ``_advance_and_stamp`` keeps it."""
    t = c.get("now", 0.0) / c["unit"]
    done = np.flatnonzero(fired_at <= t)
    is_open = int(np.count_nonzero(t < fired_at[done] + c["beta"])) if c["beta"] > 0 else 0
    waiting = np.flatnonzero(np.isinf(fired_at))
    ahead = int(waiting[0]) if waiting.size else c["n"] - 1
    level = float(fdf_level(float(ahead), t, fired_at, c["gamma"], c["beta"])[0])
    return [float(done.size), float(is_open), c["d"] * float(done.max()), c["basal"] + c["span"] * level]


def _advance_and_stamp(fired_at: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    out = _advance(fired_at, t0, t1, c)
    c["now"], c["fired_at"] = t1, out
    return out


def fdf_front_speed(fired_at: NDArray[np.float64], first: int, last_intervals: int = 5) -> float:
    """Sites per unit of time over the last ``last_intervals`` firings of the
    sites beyond the ``first`` initial ones; 0.0 when
    fewer than two of them have fired."""
    done = np.flatnonzero(np.isfinite(fired_at[first:])) + first
    if done.size < 2:
        return 0.0
    lo = done[max(0, done.size - 1 - last_intervals)]
    hi = done[-1]
    span = float(fired_at[hi] - fired_at[lo])
    return float(hi - lo) / span if span > 0 else 0.0


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    """The speed is in micrometres per second, over the last five firings."""
    fired_at = c.get("fired_at")
    speed = 0.0 if fired_at is None else fdf_front_speed(fired_at, c["first"]) * c["d"] / c["unit"]
    return {"wave_speed": speed, "largest_sites_open": float(arr[:, 1].max()),
            "propagated": float(arr[-1, 0] == c["n"])}


def _events(fired_at: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    sites = np.arange(c["n"], dtype=np.float64)
    level = fdf_level(sites, elapsed / c["unit"], fired_at, c["gamma"], c["beta"])
    return {"position": c["d"] * sites,
            "firing_time": np.where(np.isfinite(fired_at), fired_at * c["unit"], np.nan),
            "concentration": c["basal"] + c["span"] * level}


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    raise RuntimeError("the fire-diffuse-fire model is advanced from firing to firing, not integrated")


SYSTEMS["fire-diffuse-fire"] = OdeSystem(
    "none", _rhs, ("sites_fired", "sites_open", "front_position", "concentration_ahead"), _series,
    _begin, _prepare, summary=_summary, events=_events, advance=_advance_and_stamp)
