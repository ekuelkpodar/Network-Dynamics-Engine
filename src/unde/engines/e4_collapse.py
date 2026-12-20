"""Engine E4, progressive collapse of a tall building (Z. P. Bazant and
M. Verdure, Journal of Engineering Mechanics 133 (2007) 308-319).

Executes :class:`~unde.spec.ProgressiveCollapseRule` with no network.
The tower is smeared into a line of mass mu(zeta) per unit height, with
zeta the depth below the original top.  A crushing front starts at
``start_depth`` and the run follows it through the two phases the
source distinguishes.

In the crush-down phase the front runs down into the standing stories,
carrying the compacted rubble and the intact block above it, and Eq. 12
gives

    z-dotdot = [m g - F_c(z) - (1 - lambda)(1 - kappa) mu(z) z-dot^2]
               / [(1 - lambda) m].

When the front reaches the ground the crush-up phase begins: the rubble
is now a stationary heap, the front runs up into the falling block, and
Eq. 17 gives the much simpler

    y-dotdot = [F_c(y) / m(y) - g] / (1 - lambda),

which turns positive as m(y) vanishes, so the front slows at the end
and, for a positive crushing force, never reaches the top.

The tower top follows from the front: the stories already crushed are
compacted to the fraction ``compaction`` of their height, so during
crush-down the top sits at (H - z) + z_0 + lambda (z - z_0) and during
crush-up at y + lambda (H - y).  Both equal H when nothing has been
crushed and lambda H when everything has.

The run is stopped if the front comes to rest while it is still being
resisted, which is the arrested collapse of Fig. 6.  With
``demolition`` set the crush-down phase is skipped and the front starts
at the bottom story at rest, which is how a building is taken down;
with ``crush_down_only`` set the run stops when the front reaches the
ground.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..analytic_collapse import (
    collapse_crushing_force,
    collapse_free_fall_time,
    collapse_mass,
    collapse_rubble_height,
    collapse_triggers,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, ProgressiveCollapseRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("height", "gravity", "compaction", "density", "density_slope", "start_depth", "story",
         "crush_energy", "energy_slope", "heated_strength", "ejected", "step", "block")


class ProgressiveCollapseEngine(SteppedEngine):
    """Engine E4 for progressive collapse (see the module docstring)."""

    code = "E4"
    default_max_steps = 2000
    substrate_kinds = ("none",)
    time_label = "Time (s)"

    def _values(self, params: dict[str, Any], rule: ProgressiveCollapseRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ProgressiveCollapseRule)
        v = self._values(params, rule)
        for key in ("height", "gravity", "density", "story", "step", "block"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key.replace('_', ' ')} must be positive")
        if not 0 <= v["compaction"] < 1:
            raise ValueError(f"{spec.id}: the compaction ratio is the fraction of its height a "
                             "crushed story keeps, so it lies in [0, 1)")
        if not 0 <= v["ejected"] < 1:
            raise ValueError(f"{spec.id}: the ejected fraction of the mass lies in [0, 1)")
        if v["crush_energy"] < 0:
            raise ValueError(f"{spec.id}: a story cannot give energy back as it is crushed")
        if v["density"] + min(0.0, v["density_slope"]) <= 0:
            raise ValueError(f"{spec.id}: the mass per unit height must stay positive down the "
                             "whole tower")
        if v["crush_energy"] + min(0.0, v["energy_slope"]) < 0:
            raise ValueError(f"{spec.id}: the crushing energy must stay non-negative down the "
                             "whole tower")
        if not v["story"] <= v["start_depth"] <= v["height"] - v["story"]:
            raise ValueError(f"{spec.id}: the front must start at least one story below the top "
                             "and one story above the ground")
        if not 0 <= v["heated_strength"] <= 1:
            raise ValueError(f"{spec.id}: the weakened story keeps a fraction of its strength, "
                             "so that fraction lies in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ProgressiveCollapseRule)
        v = self._values(params, rule)
        start = v["height"] - v["story"] if rule.demolition else v["start_depth"]
        mass = collapse_mass(start, v["density"], v["density_slope"], v["height"])
        force = collapse_crushing_force(v["crush_energy"], v["compaction"], v["story"])
        return {**v, "demolition": rule.demolition, "crush_down_only": rule.crush_down_only,
                "start": start, "mass_at_start": mass, "force_at_start": force,
                "triggers": collapse_triggers(mass, force * v["heated_strength"], v["gravity"]),
                "free_fall": collapse_free_fall_time(v["height"], v["gravity"]),
                "rubble": collapse_rubble_height(v["height"], v["compaction"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("tower top", "front depth", "front speed", "mass above the front")

    @staticmethod
    def _force(c: dict[str, Any], depth: float) -> float:
        """F_c at a given depth, weakened over the story where the collapse started."""
        energy = c["crush_energy"] + c["energy_slope"] * depth / c["height"]
        force = collapse_crushing_force(max(energy, 0.0), c["compaction"], c["story"])
        if not c["demolition"] and c["start_depth"] <= depth < c["start_depth"] + c["story"]:
            force *= c["heated_strength"]
        if c["demolition"] and depth >= c["height"] - c["story"]:
            force = 0.0          # the cutter charges take out the ground story
        return force

    @staticmethod
    def _mass(c: dict[str, Any], depth: float, accreting: bool) -> float:
        if accreting:
            return collapse_mass(depth, c["density"], c["density_slope"], c["height"],
                                 start_depth=c["start"], ejected=c["ejected"])
        return collapse_mass(depth, c["density"], c["density_slope"], c["height"])

    def _acceleration(self, c: dict[str, Any], depth: float, speed: float, down: bool) -> float:
        mass = max(self._mass(c, depth, down), 1e-9)
        force = self._force(c, depth)
        if down:                 # Eq. 12, with the mass the front sweeps up
            swept = (1.0 - c["ejected"]) * float(
                np.asarray(c["density"] + c["density_slope"] * depth / c["height"]))
            return float((mass * c["gravity"] - force
                          - (1.0 - c["compaction"]) * swept * speed * speed)
                         / ((1.0 - c["compaction"]) * mass))
        return float((force / mass - c["gravity"]) / (1.0 - c["compaction"]))   # Eq. 17

    def _top(self, c: dict[str, Any], depth: float, down: bool) -> float:
        if down:
            return float((c["height"] - depth) + c["start"]
                         + c["compaction"] * (depth - c["start"]))
        return float(depth + c["compaction"] * (c["height"] - depth))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(depth=c["start"], speed=0.0, down=not c["demolition"], t=0.0,
                          arrested=False, finished=False, crush_down_time=float("nan"),
                          fastest=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        return [self._top(c, d["depth"], d["down"]), d["depth"], abs(d["speed"]),
                self._mass(c, d["depth"], d["down"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left = c["block"]
        while left > 1e-15:
            dt = min(c["step"], left)
            depth, speed, down = d["depth"], d["speed"], d["down"]
            # the leapfrog form of the classical scheme: a half kick, a drift, a half kick
            half = speed + 0.5 * dt * self._acceleration(c, depth, speed, down)
            depth = depth + dt * half
            speed = half + 0.5 * dt * self._acceleration(c, depth, half, down)
            d["t"] += dt
            left -= dt
            d["fastest"] = max(d["fastest"], abs(speed))
            if down:
                if speed <= 0.0:
                    d["depth"], d["speed"], d["arrested"] = depth, 0.0, True
                    state.time = d["t"]
                    return "the collapse was arrested: the front came to rest"
                if depth >= c["height"]:
                    d["crush_down_time"] = d["t"]
                    if c["crush_down_only"]:
                        d["depth"], d["speed"] = c["height"], speed
                        state.time = d["t"]
                        return "the crushing front reached the ground"
                    # the heap is now standing still and the front turns round into the
                    # falling block above, keeping the speed it ended the first phase with
                    d.update(depth=c["start"], speed=-speed, down=False)
                    continue
            else:
                if speed >= 0.0 or depth <= 0.0:
                    d["depth"], d["speed"], d["finished"] = max(depth, 0.0), 0.0, True
                    state.time = d["t"]
                    return "the crushing front has run out of tower to crush"
            d["depth"], d["speed"], d["down"] = depth, speed, down
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        top = self._top(c, d["depth"], d["down"])
        return {"duration": d["t"],
                "crush_down_time": d["crush_down_time"],
                "free_fall_time": c["free_fall"],
                "times_free_fall": d["t"] / c["free_fall"],
                "final_top": top,
                "rubble_height": c["rubble"],
                "front_depth": d["depth"],
                "fastest_front": d["fastest"],
                "arrested": bool(d["arrested"]),
                "ran_out": bool(d["finished"]),
                "triggers": bool(c["triggers"]),
                "mass_at_start": c["mass_at_start"],
                "force_at_start": c["force_at_start"],
                "weight_at_start": c["mass_at_start"] * c["gravity"]}
