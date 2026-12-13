"""Two systems of engine E4 for a population of quadratic integrate-and-fire
neurons (Montbrio, Pazo, Roxin 2015), registered in
:data:`unde.engines.e4_ode.SYSTEMS` when this module is imported.

``qif-network``  N neurons with membrane potentials V_j,

    dV_j/dt = V_j^2 + eta_j + J s(t) + I(t),

each firing when V_j reaches +infinity and restarting from -infinity (their
Eqs. 1-2).  Every neuron feels the same mean synaptic activation s(t): the
number of spikes of the whole population during the last ``synaptic_time``,
per neuron and per unit of time (Eq. 3 with the square pulse of Appendix A).
The inputs eta_j are the N quantiles of a Lorentzian of centre eta and
half-width Delta.  There are no links: every neuron is coupled to all.

The numerical scheme is that of the source's Appendix A: Euler steps of fixed
length; a neuron whose potential reaches the peak value V_p is set to minus
its potential and held there for a time 2 / V_j (the time to run from V_j to
infinity and from minus infinity to -V_j), and its spike is counted a time
1 / V_j after the crossing.  The firing rate reported is the number of spikes
in a sliding window, the mean potential is taken over the neurons that are not
being held.  This system integrates itself through the engine's ``advance``
hook.  Time is counted in whole steps, so a recorded row belongs to the
multiple of the step nearest to its nominal time.

``qif-rate``  the firing rate r and the mean membrane potential v of the same
population when N is infinite (Eq. 12):

    dr/dt = Delta / pi + 2 r v,    dv/dt = v^2 + eta + J r + I(t) - pi^2 r^2.

Both take the same stimulus I(t): none, a step that is on for a given
duration, or a sine that starts at a given time.  Both start from all neurons
at one potential V0, which for the rate equations is (r, v) = (0, V0).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..analytic_oscillators import qif_lorentzian_inputs
from ..run.config import InitSpec
from ..spec import ModelSpec
from .e4_ode import SYSTEMS, OdeSystem, Vec

#: the largest population the fixed-step scheme accepts
MAX_NEURONS = 1_000_000


def _common(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = {"eta": float(p["eta_mean"]), "delta": float(p["delta"]), "j": float(p["coupling"]),
         "stimulus": p["stimulus"], "i0": float(p["stimulus_amplitude"]),
         "on": float(p["stimulus_start"]), "off": float(p["stimulus_start"]) + float(p["stimulus_duration"]),
         "omega": float(p["stimulus_frequency"]), "v0": float(p["initial_potential"])}
    if c["delta"] <= 0:
        raise ValueError(f"{spec.id}: delta must be positive")
    return c


def stimulus(t: Any, c: dict[str, Any]) -> Any:
    """I(t) for a time or an array of times."""
    t = np.asarray(t, np.float64)
    if c["stimulus"] == "step":
        return np.where((t >= c["on"]) & (t < c["off"]), c["i0"], 0.0)
    if c["stimulus"] == "sine":
        return np.where(t >= c["on"], c["i0"] * np.sin(c["omega"] * (t - c["on"])), 0.0)
    return np.zeros_like(t)


# ------------------------------------------------------------ rate equations
def _rate_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    if init.mode == "values":
        if init.values is None or len(init.values) != 2 or init.values[0] < 0:
            raise ValueError("initial values: the firing rate r (not negative) and the mean potential v")
        return dict(shared), np.asarray(init.values, np.float64)
    if init.mode != "random":
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    return dict(shared), np.array([0.0, shared["v0"]])


def _rate(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """Eq. 12.  A step stimulus is constant between two breaks: its value there is ``level``."""
    r, v = y[0], y[1]
    current = c["level"] if c["stimulus"] == "step" else float(stimulus(t, c))
    return np.array([c["delta"] / math.pi + 2.0 * r * v,
                     v * v + c["eta"] + c["j"] * r + current - math.pi ** 2 * r * r])


def _rate_breaks(c: dict[str, Any]) -> tuple[float, ...]:
    if c["stimulus"] == "step":
        return (c["on"], c["off"])
    return (c["on"],) if c["stimulus"] == "sine" else ()


def _rate_piece(c: dict[str, Any], t0: float, t1: float) -> dict[str, Any]:
    """The context between two breaks: the step is on or off throughout."""
    return {**c, "level": float(stimulus(0.5 * (t0 + t1), c))}


def _rate_series(y: Vec, c: dict[str, Any]) -> list[float]:
    return [float(y[0]), float(y[1])]


def _summary(arr: NDArray[np.float64], times: NDArray[np.float64], c: dict[str, Any]) -> dict[str, Any]:
    return {"peak_r": float(arr[:, 0].max()), "late_mean_r": float(arr[arr.shape[0] // 2:, 0].mean()),
            "late_mean_v": float(arr[arr.shape[0] // 2:, 1].mean())}


# ------------------------------------------------------------------ network
@njit(cache=True, nogil=True)
def _qif_steps(v: NDArray[np.float64], eta: NDArray[np.float64], release: NDArray[np.int64],
               fire: NDArray[np.int64], counts: NDArray[np.int64], spikes: NDArray[np.int64],
               drive: NDArray[np.float64], k0: int, dt: float, coupling: float, peak: float,
               s_len: int) -> None:
    """Euler steps k0, k0 + 1, ... (one per entry of ``drive``).

    ``release[i]`` is the first step at which neuron i is integrated again and
    ``fire[i]`` the step in which its pending spike is counted; ``counts`` is a
    ring holding the number of spikes of each recent step; ``spikes`` counts
    the spikes of every neuron.
    """
    n = v.size
    ring = counts.size
    for q in range(drive.size):
        k = k0 + q
        recent = 0
        for back in range(1, s_len + 1):
            recent += counts[(k - back) % ring]
        current = coupling * recent / (n * s_len * dt) + drive[q]
        fired = 0
        for i in range(n):
            if release[i] > k:
                if fire[i] == k:
                    fired += 1
                    spikes[i] += 1
            else:
                x = v[i] + dt * (v[i] * v[i] + eta[i] + current)
                if x >= peak:
                    wait = round(1.0 / (x * dt))
                    release[i] = k + 1 + round(2.0 / (x * dt))
                    if wait >= 1 and release[i] > k + wait:
                        fire[i] = k + wait
                    else:  # the step is too long to tell the spike from the crossing
                        fired += 1
                        spikes[i] += 1
                    x = -x
                v[i] = x
        counts[k % ring] = fired


def _network_prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    c = _common(spec, graph, p)
    n, dt = float(p["neurons"]), float(p["time_step"])
    if n != int(n) or not 2 <= n <= MAX_NEURONS:
        raise ValueError(f"{spec.id}: neurons must be a whole number from 2 to {MAX_NEURONS}")
    peak, tau, window = float(p["peak_potential"]), float(p["synaptic_time"]), float(p["rate_window"])
    if not (dt > 0 and peak > 0):
        raise ValueError(f"{spec.id}: time_step and peak_potential must be positive")
    if tau < dt or window < dt:
        raise ValueError(f"{spec.id}: synaptic_time and rate_window must be at least one time_step")
    c.update(n=int(n), dt=dt, peak=peak, s_len=round(tau / dt), r_len=round(window / dt))
    return c


def _network_begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    n = shared["n"]
    if init.mode == "values":
        if init.values is None or len(init.values) != n:
            raise ValueError(f"initial values: one membrane potential per neuron ({n})")
        v = np.asarray(init.values, np.float64).copy()
    elif init.mode == "random":
        v = np.full(n, shared["v0"])
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    ring = max(shared["s_len"], shared["r_len"]) + 1
    ctx = {**shared, "inputs": qif_lorentzian_inputs(n, shared["eta"], shared["delta"]), "k": 0,
           "release": np.zeros(n, np.int64), "fire": np.full(n, -1, np.int64),
           "counts": np.zeros(ring, np.int64), "spikes": np.zeros(n, np.int64)}
    return ctx, v


def _network_advance(v: Vec, t0: float, t1: float, c: dict[str, Any]) -> Vec:
    k0, k1 = c["k"], round(t1 / c["dt"])
    if k1 > k0:
        drive = np.asarray(stimulus(c["dt"] * np.arange(k0, k1), c), np.float64)
        _qif_steps(v, c["inputs"], c["release"], c["fire"], c["counts"], c["spikes"], drive, k0,
                   c["dt"], c["j"], c["peak"], c["s_len"])
        c["k"] = k1
    return v


def _network_series(v: Vec, c: dict[str, Any]) -> list[float]:
    k, ring = c["k"], c["counts"].size
    # the window cannot reach back beyond the start of the run
    length = min(c["r_len"], k)
    recent = int(c["counts"][(k - 1 - np.arange(length)) % ring].sum()) if length else 0
    rate = recent / (c["n"] * length * c["dt"]) if length else 0.0
    free = c["release"] <= k
    return [rate, float(v[free].mean()) if free.any() else float("nan")]


def _network_rhs(t: float, v: Vec, c: dict[str, Any]) -> Vec:
    raise RuntimeError("the network of spiking neurons is advanced by its own fixed-step scheme")


def _network_events(v: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    return {"input": c["inputs"].copy(), "spikes": c["spikes"].copy(),
            "rate": c["spikes"] / elapsed if elapsed > 0 else np.zeros(c["n"]),
            "potential": v.copy()}


SYSTEMS["qif-rate"] = OdeSystem("none", _rate, ("r", "v"), _rate_series, _rate_begin, _common,
                                breaks=_rate_breaks, piece=_rate_piece, summary=_summary)
SYSTEMS["qif-network"] = OdeSystem("none", _network_rhs, ("r", "v"), _network_series, _network_begin,
                                   _network_prepare, summary=_summary, events=_network_events,
                                   advance=_network_advance)
