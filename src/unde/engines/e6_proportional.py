"""Engine E6, growth by proportional recurrence.

Executes :class:`~unde.spec.ProportionalGrowthRule`.  There is no network: a
collection grows by one unit per step, and every unit belongs to a class.  The
next unit founds a new class with probability ``entry``; otherwise it repeats
the class of one of the units already there, each of them equally likely, so
that a class is chosen with probability proportional to its size.

The run starts from the first unit, alone in its class, and has no natural
end: it stops at the step limit (or at :data:`MAX_UNITS` units, with the
reason ``size-limit``).  The recorded series is thinned as the run grows so
that it never holds more than about ``2 * KEEP_ROWS`` rows.
"""

from __future__ import annotations

from array import array
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ProportionalGrowthRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: a collection of this many units ends the run with the reason ``size-limit``
MAX_UNITS = 10_000_000
#: the recorded series is thinned to this many rows whenever it reaches twice as many
KEEP_ROWS = 4096
#: random numbers are drawn this many steps at a time
_BLOCK = 4096


class ProportionalGrowthEngine(SteppedEngine):
    """Engine E6 for :class:`~unde.spec.ProportionalGrowthRule`.  One step adds one unit."""

    code = "E6"
    default_max_steps = 100_000
    time_label = "Units"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ProportionalGrowthRule)
        alpha = float(params[rule.entry])
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"{spec.id}: {rule.entry} must be above 0 and below 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {"alpha": float(params[rule.entry])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("classes", "classes of size 1", "classes of size 2", "classes of size 3",
                "largest class")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        # owner[u]: class of unit u; size[c]: units in class c; freq[i]: classes of size i
        state.data.update(rng=generator(state.seed), draws=np.empty(0, np.float64), at=0,
                          owner=array("i", [0]), size=array("q", [1]), freq=array("q", [0, 1, 0, 0, 0]),
                          largest=1, stride=1, provisional=False)
        state.time = 1.0

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        freq = d["freq"]
        return [float(len(d["size"])), float(freq[1]), float(freq[2]), float(freq[3]),
                float(d["largest"])]

    def _record(self, state: SteppedState) -> None:
        """Record the current row.  Rows are kept at multiples of ``stride`` steps, plus the
        latest one; when there are too many, every other one is dropped and ``stride`` doubles."""
        d = state.data
        if d["provisional"]:
            state.times.pop()
            state.rows.pop()
        state.times.append(state.time)
        state.rows.append(self._row(state))
        d["provisional"] = state.step % d["stride"] != 0
        if len(state.rows) >= 2 * KEEP_ROWS and not d["provisional"]:
            latest = (state.times[-1], state.rows[-1])
            state.times[:] = state.times[::2]
            state.rows[:] = state.rows[::2]
            d["stride"] *= 2
            d["provisional"] = state.step % d["stride"] != 0
            if d["provisional"]:  # the latest row was dropped: it stays, as the last one
                state.times.append(latest[0])
                state.rows.append(latest[1])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        owner, size, freq = d["owner"], d["size"], d["freq"]
        units = len(owner)
        at = d["at"]
        if at >= d["draws"].size:
            d["draws"] = d["rng"].random(2 * _BLOCK)
            at = 0
        draws = d["draws"]
        d["at"] = at + 2
        if draws[at] < state.compiled.data["alpha"]:
            owner.append(len(size))
            size.append(1)
            freq[1] += 1
        else:
            chosen = owner[min(int(draws[at + 1] * units), units - 1)]
            now = size[chosen] + 1
            size[chosen] = now
            owner.append(chosen)
            if now >= len(freq):
                freq.append(0)
            freq[now - 1] -= 1
            freq[now] += 1
            if now > d["largest"]:
                d["largest"] = now
        state.time = float(units + 1)
        return "size-limit" if units + 1 >= MAX_UNITS else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        units, classes, freq = len(d["owner"]), len(d["size"]), d["freq"]
        return {"units": units, "classes": classes, "classes_per_unit": classes / units,
                "share_size_1": freq[1] / classes, "share_size_2": freq[2] / classes,
                "share_size_3": freq[3] / classes, "largest_class": int(d["largest"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """``class_size``: the number of units of every class, in the order the classes appeared."""
        return {"class_size": np.asarray(state.data["size"], np.int64)}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, self.default_max_steps // n_frames)
