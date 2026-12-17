"""Engine E4, headway control: the deviations from the schedule of the buses
of one line, advanced from control point to control point.

Executes :class:`~unde.spec.HeadwayControlRule`.  The model has no network:
bus run n follows run n - 1, and run 0 keeps its schedule.  With e_n the
deviation of run n from its scheduled arrival time at the current control
point, one step (:func:`advance`) takes all runs to the next control point:

    e_n <- f_0 e_n + f_1 e_(n-1) + noise_n,        n = 1, 2, ..., N,

with the kernel (f_0, f_1) = (1 - a, a) under headway control of gain a and
(1 + b, -b) without control, b being the attraction parameter
(:func:`unde.analytic_navigation.headway_kernel`).  :func:`advance` accepts
longer kernels (weights on the buses two, three, ... runs ahead) as well.

The noise is drawn from a normal distribution with mean 0 and the given
standard deviation, independently for every run and segment.  The headway of
run n is H + e_n - e_(n-1).  The equations describe buses that stay near
their schedule; a run ends ("absorbed") at the first control point where a
headway is 0 or less, that is where a bus has caught up with the one ahead.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_navigation import headway_kernel
from ..run.config import InitSpec, StopSpec
from ..spec import HeadwayControlRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]

CONTROLS = ("headway", "none")
#: most bus runs of one line (memory per step is proportional to it)
MAX_BUSES = 1_000_000


def advance(deviation: Floats, kernel: Floats, noise: Floats) -> Floats:
    """One segment.  ``deviation`` holds runs 0 to N (run 0 is 0 and stays 0);
    ``noise`` holds the noise of runs 1 to N.  Runs before run 0 count as on
    schedule."""
    out: Floats = np.convolve(deviation, kernel)[:deviation.size]
    out[1:] += noise
    out[0] = 0.0
    return out


class HeadwayControlEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.HeadwayControlRule` (see the module docstring)."""

    code = "E4"
    #: the source's own simulation follows the buses over 150 control points (Sec. 3.1)
    default_max_steps = 150
    time_label = "Control point"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, HeadwayControlRule)
        buses = float(params[rule.buses])
        if buses != int(buses) or not 1 <= buses <= MAX_BUSES:
            raise ValueError(f"{spec.id}: {rule.buses} must be a whole number from 1 to {MAX_BUSES}")
        if params[rule.control] not in CONTROLS:
            raise ValueError(f"{spec.id}: {rule.control} must be one of {CONTROLS}")
        if not 0.0 < float(params[rule.gain]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.gain} must be above 0 and below 1")
        if float(params[rule.attraction]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.attraction} must be 0 or more")
        if float(params[rule.noise]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.noise} must be 0 or more")
        if not float(params[rule.headway]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.headway} must be above 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, HeadwayControlRule)
        control = str(params[rule.control])
        gain, attraction = float(params[rule.gain]), float(params[rule.attraction])
        return {"n": int(params[rule.buses]), "control": control, "gain": gain, "attraction": attraction,
                "kernel": headway_kernel(control, gain, attraction), "noise": float(params[rule.noise]),
                "headway": float(params[rule.headway])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("standard deviation of the headways", "root mean square deviation from the schedule",
                "smallest headway")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        state.data.update(rng=generator(state.seed), deviation=np.zeros(n + 1), bunched_at=0,
                          longest_headway=state.compiled.data["headway"])

    @staticmethod
    def _headways(state: SteppedState) -> Floats:
        out: Floats = state.compiled.data["headway"] + np.diff(state.data["deviation"])
        return out

    def _row(self, state: SteppedState) -> list[float]:
        h = self._headways(state)
        e = state.data["deviation"][1:]
        return [float(h.std()), float(np.sqrt(np.mean(e * e))), float(h.min())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["bunched_at"]:
            return "absorbed"
        noise = c["noise"] * d["rng"].standard_normal(c["n"])
        d["deviation"] = advance(d["deviation"], c["kernel"], noise)
        state.time = float(state.step + 1)
        h = self._headways(state)
        d["longest_headway"] = max(d["longest_headway"], float(h.max()))
        if float(h.min()) <= 0.0:
            d["bunched_at"] = state.step + 1
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        h = self._headways(state)
        e = d["deviation"][1:]
        controlled = c["control"] == "headway"
        return {"buses": int(c["n"]), "control_points": int(state.time),
                "headway_sd": float(h.std()), "headway_mean": float(h.mean()),
                "smallest_headway": float(h.min()), "longest_headway": float(d["longest_headway"]),
                "deviation_rms": float(np.sqrt(np.mean(e * e))),
                "bunched": int(d["bunched_at"] > 0),
                "bunching_point": float(d["bunched_at"]) if d["bunched_at"] else math.nan,
                # the holding time d + (a + b)(H - h) of Eq. 6 stays at 0 or more if the slack d is at least this
                "slack_needed": ((c["gain"] + c["attraction"]) * (float(d["longest_headway"]) - c["headway"])
                                 if controlled else math.nan)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        # one entry per bus run, run 0 first; run 0 has no bus ahead
        return {"deviation": state.data["deviation"].copy(),
                "headway": np.concatenate([[np.nan], self._headways(state)])}


__all__ = ["CONTROLS", "MAX_BUSES", "HeadwayControlEngine", "advance"]
