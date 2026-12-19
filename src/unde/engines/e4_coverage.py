"""Engine E4, coverage control for a mobile sensing network (J. Cortes,
S. Martinez, T. Karatas and F. Bullo, IEEE Trans. Robotics and Automation
20 (2004)).

Executes :class:`~unde.spec.CoverageControlRule` with no network.  The
region Q is a square carrying a Gaussian density on a grid of cells, as
in the source's Fig. 2.  Every step the Voronoi partition and the
centroids are recomputed, and each sensor either follows the
continuous-time gradient law of Eq. 6 for one step of dt, or moves a
fixed fraction of the way to its centroid (Section III-B).  A sensor
never leaves Q.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_coverage import coverage_assign, coverage_cells, coverage_centroids, coverage_split
from ..run.config import InitSpec, StopSpec
from ..spec import CoverageControlRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("agents", "gain", "sharp", "cx", "cy", "half_width", "cells", "move", "dt")


class CoverageControlEngine(SteppedEngine):
    """Engine E4 for Lloyd coverage control (see the module docstring)."""

    code = "E4"
    default_max_steps = 60
    substrate_kinds = ("none",)
    time_label = "Step"

    def _values(self, params: dict[str, Any], rule: CoverageControlRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, CoverageControlRule)
        v = self._values(params, rule)
        if v["agents"] != int(v["agents"]) or not 1 <= v["agents"] <= 200:
            raise ValueError(f"{spec.id}: the number of sensors must be a whole number from 1 to 200")
        if v["cells"] != int(v["cells"]) or not 10 <= v["cells"] <= 400:
            raise ValueError(f"{spec.id}: the grid must be a whole number of points a side, from 10 to 400")
        if v["gain"] <= 0 or v["dt"] <= 0 or v["half_width"] <= 0 or v["sharp"] < 0:
            raise ValueError(f"{spec.id}: the gain, the step and the half-width must be positive and "
                             "the density sharpness must not be negative")
        if not 0 < v["move"] <= 1:
            raise ValueError(f"{spec.id}: the discrete move must be a fraction in (0, 1]")
        if v["gain"] * v["dt"] > 1:
            raise ValueError(f"{spec.id}: gain * dt must not exceed 1, or a sensor overshoots its centroid")
        if max(abs(v["cx"]), abs(v["cy"])) > v["half_width"]:
            raise ValueError(f"{spec.id}: the density must be centred inside the square")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, CoverageControlRule)
        v = self._values(params, rule)
        q, mass = coverage_cells(int(v["cells"]), v["half_width"], v["sharp"], (v["cx"], v["cy"]))
        return {**v, "n": int(v["agents"]), "q": q, "mass": mass, "discrete": rule.discrete}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cost H_V", "H_V1 (spread about the centroids)", "H_V2 (distance to the centroids)",
                "largest distance to a centroid")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        w = c["half_width"]
        state.data["p"] = rng.uniform(-w, w, size=(c["n"], 2))

    def _parts(self, state: SteppedState) -> tuple[float, float, float]:
        c, p = state.compiled.data, state.data["p"]
        owner = coverage_assign(p, c["q"])
        h1, h2 = coverage_split(p, c["q"], c["mass"], owner)
        _, cen = coverage_centroids(p, c["q"], c["mass"], owner)
        return h1, h2, float(np.max(np.linalg.norm(p - cen, axis=1)))

    def _row(self, state: SteppedState) -> list[float]:
        h1, h2, far = self._parts(state)
        return [h1 + h2, h1, h2, far]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, p = state.compiled.data, state.data["p"]
        owner = coverage_assign(p, c["q"])
        _, cen = coverage_centroids(p, c["q"], c["mass"], owner)
        share = c["move"] if c["discrete"] else c["gain"] * c["dt"]
        p = np.clip(p + share * (cen - p), -c["half_width"], c["half_width"])
        state.data["p"] = p
        state.time = (state.step + 1) * (1.0 if c["discrete"] else c["dt"])
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        h1, h2, far = self._parts(state)
        c = state.compiled.data
        spacing = 2 * c["half_width"] / (int(c["cells"]) - 1)
        return {"cost": h1 + h2, "cost_spread": h1, "cost_offset": h2, "largest_offset": far,
                # on a grid a centroid is only known to within a cell, so that is the test
                "centroidal": bool(far < spacing)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """Where the sensors ended up, one row each."""
        return {"x": state.data["p"][:, 0].copy(), "y": state.data["p"][:, 1].copy()}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}
