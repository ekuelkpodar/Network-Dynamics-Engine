"""Engine E4, Stefan's moving-boundary problem for the growth of ice
(J. Stefan, "Ueber die Theorie der Eisbildung, insbesondere ueber die
Eisbildung im Polarmeere", Annalen der Physik 278 (1891) 269-286).

Executes :class:`~unde.spec.StefanIceRule` with no network.  The heat
equation of Eq. 5 is solved inside the ice on a grid of the layer's own
depth, so that the grid follows the lower face as it moves: writing
xi = x / h, the equation becomes du/dt = (k / h^2) u_xixi + (xi h' / h)
u_xi, with u the number of degrees below freezing.  The face moves at the
speed of Eq. 6, h' = -(K / (lambda rho)) (du/dx) at the face, so the heat
arriving there is exactly the heat the new ice gives off.

The run starts from a layer of the given thickness with a straight
temperature profile; the similarity solution attracts it, and the growth
constant reported is read from the slope of h squared against time over
the second half of the run, which does not depend on the start.  Within
each step the engine takes sub-steps short enough for the explicit scheme
to be stable, which matters most while the layer is thin.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, StefanIceRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("conductivity", "specific_heat", "density", "latent", "cold", "season", "start", "cells", "dt")


class StefanIceEngine(SteppedEngine):
    """Engine E4 for Stefan's ice problem (see the module docstring)."""

    code = "E4"
    default_max_steps = 2000
    substrate_kinds = ("none",)
    time_label = "Time (s)"

    def _values(self, params: dict[str, Any], rule: StefanIceRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, StefanIceRule)
        v = self._values(params, rule)
        if v["conductivity"] <= 0 or v["specific_heat"] <= 0 or v["density"] <= 0 or v["latent"] <= 0:
            raise ValueError(f"{spec.id}: the conductivity, the two heats and the density must be "
                             "positive")
        if v["cold"] < 0:
            raise ValueError(f"{spec.id}: the surface cold is counted downwards from freezing, so it "
                             "must not be negative")
        if v["start"] <= 0:
            raise ValueError(f"{spec.id}: the layer must start with some thickness, since the "
                             "equations are singular at zero")
        if v["cells"] < 4:
            raise ValueError(f"{spec.id}: at least four cells are needed across the layer")
        if v["dt"] <= 0 or v["season"] <= 0:
            raise ValueError(f"{spec.id}: the step and the length of the winter must be positive")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, StefanIceRule)
        v = self._values(params, rule)
        cells = round(v["cells"])
        return {**v, "cells": cells, "width": 1.0 / cells,
                "depth": np.linspace(0.0, 1.0, cells + 1),
                "diffusivity": v["conductivity"] / (v["specific_heat"] * v["density"]),
                "freeze": v["conductivity"] / (v["latent"] * v["density"]), "winter": rule.winter}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("thickness", "surface cold", "cold sum", "growth rate", "cold held in the ice")

    def _surface(self, c: dict[str, Any], t: float) -> float:
        """The cold at the surface: steady, or the winter of the polar measurements."""
        if not c["winter"]:
            return float(c["cold"])
        if t >= c["season"]:
            return 0.0
        return float(c["cold"] * math.sin(math.pi * t / c["season"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        start = self._surface(c, 0.0)
        state.data.update(profile=start * (1.0 - c["depth"]), thickness=c["start"], clock=0.0,
                          cold_sum=0.0, rate=0.0)

    def _held(self, state: SteppedState) -> float:
        """The cold stored in the ice itself, per unit area: c rho integral u dx."""
        c, d = state.compiled.data, state.data
        return float(c["specific_heat"] * c["density"] * d["thickness"]
                     * np.trapezoid(d["profile"], c["depth"]))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        return [d["thickness"], self._surface(c, d["clock"]), d["cold_sum"], d["rate"],
                self._held(state)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        width, depth = c["width"], c["depth"]
        left = c["dt"]
        while left > 0:
            u, h = d["profile"], d["thickness"]
            # one-sided gradient at the lower face, where the new ice forms
            face = (3 * u[-1] - 4 * u[-2] + u[-3]) / (2 * width)
            rate = -c["freeze"] * face / h  # Eq. 6
            span = min(left, 0.2 * h * h * width * width / c["diffusivity"])
            inner = np.zeros_like(u)
            inner[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / width**2
            slope = np.zeros_like(u)
            slope[1:-1] = (u[2:] - u[:-2]) / (2 * width)
            u = u + span * ((c["diffusivity"] / (h * h)) * inner + (depth * rate / h) * slope)
            d["clock"] += span
            surface = self._surface(c, d["clock"])
            u[0], u[-1] = surface, 0.0
            d["profile"], d["thickness"], d["rate"] = np.maximum(u, 0.0), h + span * rate, rate
            d["cold_sum"] += span * surface
            left -= span
        state.time = d["clock"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        rows = np.asarray(state.rows, dtype=np.float64)
        times = np.asarray(state.times, dtype=np.float64)
        half = len(times) // 2
        constant = float("nan")
        if len(times) - half > 2 and not c["winter"]:
            # h^2 grows as 4 u^2 k t, so the late slope gives the growth constant of Eq. 10
            slope = float(np.polyfit(times[half:], rows[half:, 0] ** 2, 1)[0])
            constant = math.sqrt(max(slope, 0.0) / (4 * c["diffusivity"]))
        straight = math.sqrt(2 * c["conductivity"] * d["cold_sum"] / (c["latent"] * c["density"]))
        return {"thickness": d["thickness"],
                "cold_sum": d["cold_sum"],
                "growth_constant": constant,
                "straight_profile_thickness": straight,
                "straight_profile_ratio": straight / d["thickness"] if d["thickness"] else float("nan"),
                "surface_gradient": float((-3 * d["profile"][0] + 4 * d["profile"][1]
                                          - d["profile"][2]) / (2 * c["width"] * d["thickness"])),
                "face_gradient": float((3 * d["profile"][-1] - 4 * d["profile"][-2]
                                       + d["profile"][-3]) / (2 * c["width"] * d["thickness"])),
                "cold_held_in_the_ice": self._held(state),
                "cold_spent_on_freezing": c["latent"] * c["density"] * (d["thickness"] - c["start"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"depth": np.asarray(c["depth"] * d["thickness"], dtype=np.float64),
                "cold": np.asarray(d["profile"], dtype=np.float64)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
