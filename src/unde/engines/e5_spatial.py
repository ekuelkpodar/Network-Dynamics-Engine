"""Engine E5, the ``spatial-hawkes`` rule kind
(:class:`~unde.spec.SpatialHawkesRule`): a self-exciting point process whose
events have a place in the plane and a time.

The conditional intensity is that of Reinhart 2018, Eq. (2), with a constant
background inside a rectangle and the triggering function of his Sec. 4.2
(Gaussian in space, exponential in time).  The engine simulates the cluster
form of the process (his Algorithm 5), in order of time:

* background events arrive as a Poisson process of rate
  ``background`` x ``width`` x ``height`` at places uniform in the rectangle;
* every event, background or triggered, has a Poisson(``offspring``) number
  of offspring; each comes after an exponential delay with mean ``decay`` at
  a displacement that is Gaussian with standard deviation ``bandwidth`` in
  each coordinate.

Offspring are not confined to the rectangle: an event outside it exists and
has offspring of its own, some of which fall back inside, so the events
inside the rectangle are those of the process on the whole plane (the
source's remedy for the spatial edge effect).  The process starts empty at
time 0, so the events before time 0 that the source mentions are absent.

One step of the engine is one event.  The offspring not yet due are kept in
a heap; with more than one offspring per event their number grows without
bound, and a run ends with "size-limit" rather than hold more than
``pending_limit`` of them.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SpatialHawkesRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator


class SpatialHawkesEngine(SteppedEngine):
    """Engine E5 for the self-exciting process in the plane (see the module
    docstring)."""

    code = "E5"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True
    #: a run ends with "size-limit" rather than hold more pending offspring than this
    pending_limit = 2_000_000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SpatialHawkesRule)
        for name in (rule.decay, rule.bandwidth, rule.width, rule.height):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")
        for name in (rule.background, rule.offspring):
            if float(params[name]) < 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SpatialHawkesRule)
        width, height = float(params[rule.width]), float(params[rule.height])
        return {"m": float(params[rule.offspring]), "omega": float(params[rule.decay]),
                "sigma": float(params[rule.bandwidth]), "width": width, "height": height,
                "rate": float(params[rule.background]) * width * height}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("events", "background", "triggered", "inside the region", "rate")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        state.data.update(
            rng=rng, heap=[], seq=0, excitation=0.0, checked=0.0,
            next_background=rng.exponential(1.0 / c["rate"]) if c["rate"] > 0.0 else math.inf,
            t=[], x=[], y=[], parent=[], generation=[], n_background=0, n_inside=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        n = len(d["t"])
        # expected events per unit time over the whole plane, given the history
        rate = c["rate"] + d["excitation"] * math.exp(-(state.time - d["checked"]) / c["omega"])
        return [float(n), float(d["n_background"]), float(n - d["n_background"]), float(d["n_inside"]), rate]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        if stop.max_time is None:
            raise ValueError("a self-exciting process never stops by itself: give a max_time")
        c, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        heap: list[tuple[float, int, float, float, int, int]] = d["heap"]
        due = heap[0][0] if heap else math.inf
        when = min(due, d["next_background"])
        if when >= stop.max_time:
            state.time = float(stop.max_time)
            return "time-limit"
        if d["next_background"] <= due:
            x, y = float(rng.random() * c["width"]), float(rng.random() * c["height"])
            parent, generation = -1, 0
            d["next_background"] = when + rng.exponential(1.0 / c["rate"])
            d["n_background"] += 1
        else:
            _, _, x, y, parent, generation = heapq.heappop(heap)
        index = len(d["t"])
        d["t"].append(when)
        d["x"].append(x)
        d["y"].append(y)
        d["parent"].append(parent)
        d["generation"].append(generation)
        if 0.0 <= x <= c["width"] and 0.0 <= y <= c["height"]:
            d["n_inside"] += 1
        # the summed triggering functions, integrated over the plane, at this moment
        d["excitation"] = (d["excitation"] * math.exp(-(when - d["checked"]) / c["omega"])
                           + c["m"] / c["omega"])
        d["checked"] = when
        state.time = float(when)
        k = int(rng.poisson(c["m"]))
        if k:
            delay = rng.exponential(c["omega"], k)
            step = rng.normal(0.0, c["sigma"], (k, 2))
            for i in range(k):
                d["seq"] += 1
                heapq.heappush(heap, (when + float(delay[i]), d["seq"], x + float(step[i, 0]),
                                      y + float(step[i, 1]), index, generation + 1))
            if len(heap) > self.pending_limit:
                return "size-limit"
        return None

    def advance(self, state: SteppedState, stop: StopSpec) -> str:
        why = super().advance(state, stop)
        if why == "time-limit":
            state.stop_reason = None  # may be continued with a later limit
        return why

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n, background = len(d["t"]), int(d["n_background"])
        return {"n_events": n, "n_background": background, "n_triggered": n - background,
                "n_inside": int(d["n_inside"]),
                "mean_rate": n / state.time if state.time > 0 else 0.0,
                "triggered_fraction": (n - background) / n if n else math.nan,
                "events_per_background": n / background if background else math.nan,
                "max_generation": int(max(d["generation"])) if n else 0,
                "duration": float(d["t"][-1]) if n else 0.0}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"t": np.asarray(d["t"], np.float64), "x": np.asarray(d["x"], np.float64),
                "y": np.asarray(d["y"], np.float64), "parent": np.asarray(d["parent"], np.int64),
                "generation": np.asarray(d["generation"], np.int64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        c = state.compiled.data
        # about one frame per unit of time at the long-run rate of events
        if c["m"] < 1.0:
            return int(max(1, min(10_000, round(c["rate"] / (1.0 - c["m"])))))
        return int(max(1, min(10_000, round(c["rate"]))))
