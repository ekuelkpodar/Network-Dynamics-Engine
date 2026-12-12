"""A system of engine E4: topics that compete for collective attention.

``attention-competition`` (Lorenz-Spreen, Mønsted, Hövel, Lehmann 2019,
Eq. 1 and, in the form integrated here, Eqs. 2-3 of the Methods): N topics,
each with a volume of content L_i and a memory Y_i of its own recent content,

    dL_i/dt = r_p L_i (1 - (r_c / K) Y_i - c sum_{j != i} L_j),
    dY_i/dt = L_i - alpha Y_i.

No network: every topic competes with every other with the same strength.
The equations are deterministic; what differs between realisations is the
draw of the starting volumes.

The state integrated is (ln L_i, Y_i).  A volume that has collapsed is of
the order of exp(-1000) before it recovers, far below the smallest number a
double holds; its logarithm is an ordinary number.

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
#: most topics a run accepts (the right-hand side costs one pass over the topics)
MAX_TOPICS = 100_000


def _prepare(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> dict[str, Any]:
    n = float(p["topics"])
    if n != int(n) or not 1 <= n <= MAX_TOPICS:
        raise ValueError(f"{spec.id}: topics must be a whole number between 1 and {MAX_TOPICS}")
    return {"n": int(n), "rp": float(p["production_rate"]), "rc": float(p["consumption_rate"]),
            "alpha": float(p["memory_decay"]), "c": float(p["competition"]),
            "K": float(p["capacity"]), "transient": float(p["transient"])}


def _begin(shared: dict[str, Any], init: InitSpec, seed: int) -> tuple[dict[str, Any], Vec]:
    """Starting volumes drawn uniformly between 0 and 1 with the memory equal to
    the volume (Methods: 'random initial conditions (L_i(0) in [0, 1]) and empty
    memory (Y_i(0) = L_i(0))'), or the values given: N volumes, or N volumes
    followed by N memories."""
    n = shared["n"]
    if init.mode == "random":  # the mode of a run that says nothing about its start
        volume = 1.0 - generator(seed).random(n)  # in (0, 1]: a volume of exactly 0 stays 0
        memory = volume.copy()
    elif init.mode == "values":
        if init.values is None or len(init.values) not in (n, 2 * n):
            raise ValueError(f"initial values must be {n} volumes, or {n} volumes followed by "
                             f"{n} memories")
        given = np.asarray(init.values, np.float64)
        volume = given[:n]
        memory = given[n:] if given.size == 2 * n else volume.copy()
        if np.any(volume <= 0) or np.any(memory < 0):
            raise ValueError("initial volumes must be positive and memories must not be negative")
    else:
        raise ValueError(f"init mode {init.mode!r} is not available for this model")
    ctx = {**shared, "peak_heights": [], "peak_times": [], "peak_topics": [], "last": None}
    return ctx, np.concatenate([np.log(volume), memory])


def _rhs(t: float, y: Vec, c: dict[str, Any]) -> Vec:
    """d ln(L_i)/dt = r_p (1 - (r_c/K) Y_i - c (sum_j L_j - L_i)) and dY_i/dt = L_i - alpha Y_i."""
    n = c["n"]
    volume = np.exp(y[:n])
    memory = y[n:]
    growth = c["rp"] * (1.0 - c["rc"] / c["K"] * memory - c["c"] * (volume.sum() - volume))
    return np.concatenate([growth, volume - c["alpha"] * memory])


def _series(y: Vec, c: dict[str, Any]) -> list[float]:
    n = c["n"]
    volume = np.exp(y[:n])
    return [float(volume.sum()), float(volume.max()), float(y[n:].mean())]


def _track(times: Vec, states: Arr, c: dict[str, Any]) -> None:
    """Record every local maximum of a topic's volume after the transient: its
    height (the largest sampled value), its time and its topic."""
    n = c["n"]
    logs = states[:n]
    if c["last"] is not None:
        last_times, last_logs = c["last"]
        if times[0] <= last_times[-1]:  # an interval starts where the one before ended
            times, logs = times[1:], logs[:, 1:]
        times = np.concatenate([last_times, times])
        logs = np.concatenate([last_logs, logs], axis=1)
    if times.size >= 3:
        mid = logs[:, 1:-1]
        topic, at = np.nonzero((mid > logs[:, :-2]) & (mid >= logs[:, 2:]))
        keep = times[at + 1] >= c["transient"]
        c["peak_heights"].extend(np.exp(mid[topic[keep], at[keep]]).tolist())
        c["peak_times"].extend(times[at[keep] + 1].tolist())
        c["peak_topics"].extend(topic[keep].tolist())
    c["last"] = (times[-2:].copy(), logs[:, -2:].copy())


def _summary(arr: Arr, times: Arr, c: dict[str, Any]) -> dict[str, Any]:
    heights = np.asarray(c["peak_heights"], np.float64)
    measured = float(times[-1]) - c["transient"]
    return {
        "n_peaks": int(heights.size),
        "mean_peak_height": float(heights.mean()) if heights.size else math.nan,
        "largest_peak_height": float(heights.max()) if heights.size else math.nan,
        "peaks_per_topic_per_time": heights.size / (c["n"] * measured) if measured > 0 else math.nan,
    }


def _events(y: Vec, c: dict[str, Any], elapsed: float) -> dict[str, NDArray[Any]]:
    n = c["n"]
    return {"volume": np.exp(y[:n]), "memory": y[n:].copy(),
            "peak_height": np.asarray(c["peak_heights"], np.float64),
            "peak_time": np.asarray(c["peak_times"], np.float64),
            "peak_topic": np.asarray(c["peak_topics"], np.int64)}


SYSTEMS["attention-competition"] = OdeSystem(
    "none", _rhs, ("total_volume", "largest_volume", "mean_memory"), _series, _begin, _prepare,
    summary=_summary, track=_track, events=_events)
