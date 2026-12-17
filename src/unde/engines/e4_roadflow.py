"""Engine E4, traffic on one road as a system of conservation laws: the
Riemann problem of the model of Aw and Rascle (2000), advanced with the
Godunov scheme.

Executes :class:`~unde.spec.RoadRiemannRule`.  The model has no network: the
road is the stretch -1/2 <= x <= 1/2, cut into ``cells`` equal cells.  At time
0 the cells at x < 0 hold the left state and those at x > 0 the right state.

The equations (the source's Eq. 2.10) for the density rho and the velocity v:

    d rho / dt + d (rho v) / dx = 0,
    d y / dt + d (y v) / dx = 0,        y = rho (v + rho^gamma).

*One step* (the Godunov scheme, which the source names in Sec. 4: 'construct
an approximate solution by using the Riemann Problem and taking averages'):
every cell holds the averages of rho and y over the cell.  Between two
neighbouring cells the Riemann problem of their two states is solved exactly
(:func:`unde.analytic_roadflow.aw_rascle_godunov_flux`); its flux at the cell
boundary, times the time step, is moved from one cell to the other.  Beyond
the two ends the road continues in the left and in the right state.

*Time step.*  No wave is faster than S = max(1, gamma) v_m, v_m being the
larger of the two values of w = v + rho^gamma in the data (lambda_1 = v -
gamma rho^gamma lies between -gamma v_m and v_m, lambda_2 = v between 0 and
v_m; the source's Eqs. 2.7 and 4.4).  The step is ``CFL`` cell widths divided
by S, the same for the whole run.

*End of a run.*  In one step a cell is changed only by its two neighbours, so
after k steps only the k cells on either side of the jump can differ from the
data.  A run ends ('absorbed') after ``cells`` / 2 steps, at time ``CFL`` /
(2 S), when the two outermost cells have just been reached.  Until then the
ends of the road have not been felt, and the exact solution of the Riemann
problem on an endless road (:func:`unde.analytic_roadflow.aw_rascle_riemann`)
is what the scheme approximates.  The engine reports the distance between the
two.

*Empty road.*  The velocity of an empty cell is not defined.  A cell with a
density of at most ``EMPTY`` times the larger density of the data counts as
empty: nothing leaves it, and to the cell behind it looks like the vacuum.
Its cars are kept.

The model is deterministic; the seed is not used.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_roadflow import (
    aw_rascle_case,
    aw_rascle_godunov_flux,
    aw_rascle_invariant_region,
    aw_rascle_middle_state,
    aw_rascle_riemann,
    aw_rascle_waves,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RoadRiemannRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]

#: time step in units of (cell width) / (largest wave speed); the Godunov scheme needs at most 1
CFL = 0.8
#: a cell with at most this share of the larger density of the data counts as empty
EMPTY = 1e-12
#: fewest and most cells of the road.  Work per step is proportional to the number and a run has
#: half as many steps as cells: the longest run takes about 20 s (measured 2 ms per step at 20 000 cells)
MIN_CELLS, MAX_CELLS = 10, 20_000


def godunov_step(rho: Floats, y: Floats, left: tuple[float, float], right: tuple[float, float],
                 gamma: float, ratio: float, empty: float) -> tuple[Floats, Floats]:
    """One step of the Godunov scheme.

    ``rho`` and ``y`` are the cell averages, ``left`` and ``right`` the
    (density, velocity) of the road beyond its two ends, ``ratio`` the time
    step over the cell width, ``empty`` the density up to which a cell counts
    as empty.  Returns the new averages.
    """
    v = velocities(rho, y, gamma, empty)
    dens = np.concatenate([[left[0]], np.where(rho > empty, rho, 0.0), [right[0]]])
    vel = np.concatenate([[left[1]], np.nan_to_num(v), [right[1]]])
    cars, momentum = aw_rascle_godunov_flux(dens[:-1], vel[:-1], dens[1:], vel[1:], gamma)
    new_rho: Floats = rho - ratio * np.diff(cars)
    new_y: Floats = y - ratio * np.diff(momentum)
    return new_rho, new_y


def velocities(rho: Floats, y: Floats, gamma: float, empty: float) -> Floats:
    """Velocity v = y / rho - rho^gamma of every cell (NaN in empty cells)."""
    full = rho > empty
    safe = np.where(full, rho, 1.0)
    out: Floats = np.where(full, np.maximum(y / safe - np.power(safe, gamma), 0.0), np.nan)
    return out


class RoadRiemannEngine(SteppedEngine):
    """Engine E4 for :class:`~unde.spec.RoadRiemannRule` (see the module docstring)."""

    code = "E4"
    #: more than the longest run (``MAX_CELLS`` / 2 steps)
    default_max_steps = 100_000
    time_label = "Time"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RoadRiemannRule)
        cells = float(params[rule.cells])
        if cells != int(cells) or int(cells) % 2 or not MIN_CELLS <= cells <= MAX_CELLS:
            raise ValueError(f"{spec.id}: {rule.cells} must be an even whole number from "
                             f"{MIN_CELLS} to {MAX_CELLS}")
        if not float(params[rule.gamma]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.gamma} must be above 0")
        for name in (rule.rho_left, rule.v_left, rule.rho_right, rule.v_right):
            if not float(params[name]) >= 0.0 or not math.isfinite(float(params[name])):
                raise ValueError(f"{spec.id}: {name} must be 0 or more")
        if float(params[rule.rho_left]) == 0.0 and float(params[rule.rho_right]) == 0.0:
            raise ValueError(f"{spec.id}: the road is empty on both sides; give one side a density above 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, RoadRiemannRule)
        gamma = float(params[rule.gamma])
        n = int(params[rule.cells])
        left = (float(params[rule.rho_left]), float(params[rule.v_left]))
        right = (float(params[rule.rho_right]), float(params[rule.v_right]))
        # the velocity of an empty side has no meaning
        left = left if left[0] > 0.0 else (0.0, 0.0)
        right = right if right[0] > 0.0 else (0.0, 0.0)
        data = (*left, *right, gamma)
        bounds = aw_rascle_invariant_region(*data)
        fastest = max(1.0, gamma) * bounds["largest_velocity"]
        dx = 1.0 / n
        return {"n": n, "gamma": gamma, "left": left, "right": right, "dx": dx,
                "dt": CFL * dx / fastest, "fastest": fastest, "n_steps": n // 2,
                "empty": EMPTY * max(left[0], right[0]), "bounds": bounds,
                "x": (np.arange(n) + 0.5) * dx - 0.5,
                "case": aw_rascle_case(*data), "middle": aw_rascle_middle_state(*data),
                "waves": aw_rascle_waves(*data)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cars on the road", "largest density", "smallest velocity", "largest velocity",
                "distance of the density from the exact solution")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        behind = c["x"] < 0.0
        rho = np.where(behind, c["left"][0], c["right"][0])
        v = np.where(behind, c["left"][1], c["right"][1])
        state.data.update(rho=rho, y=rho * (v + np.power(rho, c["gamma"])), cars_at_start=float(rho.sum() * c["dx"]))

    def exact(self, state: SteppedState) -> tuple[Floats, Floats]:
        """Density and velocity of the exact solution at the cell centres and the time of ``state``."""
        c = state.compiled.data
        if state.time <= 0.0:
            behind = c["x"] < 0.0
            rho = np.where(behind, c["left"][0], c["right"][0])
            v = np.where(behind, c["left"][1], c["right"][1])
            return rho, np.where(rho > 0.0, v, np.nan)
        (rho_left, v_left), (rho_right, v_right) = c["left"], c["right"]
        return aw_rascle_riemann(rho_left, v_left, rho_right, v_right, c["gamma"], c["x"] / state.time)

    def _velocity(self, state: SteppedState) -> Floats:
        c, d = state.compiled.data, state.data
        return velocities(d["rho"], d["y"], c["gamma"], c["empty"])

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        v = self._velocity(state)
        moving = v[~np.isnan(v)]
        error = float(np.abs(d["rho"] - self.exact(state)[0]).sum() * c["dx"])
        return [float(d["rho"].sum() * c["dx"]), float(d["rho"].max()),
                float(moving.min()) if moving.size else math.nan,
                float(moving.max()) if moving.size else math.nan, error]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if state.step >= c["n_steps"]:
            return "absorbed"
        d["rho"], d["y"] = godunov_step(d["rho"], d["y"], c["left"], c["right"], c["gamma"],
                                        c["dt"] / c["dx"], c["empty"])
        state.time = (state.step + 1) * c["dt"]
        return "absorbed" if state.step + 1 >= c["n_steps"] else None

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["n_steps"]) // max(int(n_frames), 1))

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        cars, densest, slowest, fastest, error = self._row(state)
        through = c["left"][0] * c["left"][1] - c["right"][0] * c["right"][1]
        exact_v = self.exact(state)[1]
        v = self._velocity(state)
        both = ~np.isnan(v) & ~np.isnan(exact_v)
        return {"cells": int(c["n"]), "time": float(state.time), "case": int(c["case"]),
                "middle_density": float(c["middle"][0]), "middle_velocity": float(c["middle"][1]),
                "shock_speed": c["waves"]["shock"], "fan_tail_speed": c["waves"]["fan_tail"],
                "fan_head_speed": c["waves"]["fan_head"], "contact_speed": c["waves"]["contact"],
                "cars": cars,
                # cars on the road minus what the flows at the two ends account for: 0 up to rounding
                "cars_unaccounted": cars - (d["cars_at_start"] + state.time * through),
                "largest_density": densest, "smallest_velocity": slowest, "largest_velocity": fastest,
                "density_bound": c["bounds"]["largest_density"],
                "velocity_bound": c["bounds"]["largest_velocity"],
                "density_error": error,
                "velocity_error": float(np.abs(v - exact_v)[both].sum() * c["dx"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        # one entry per cell of the road, from the back to the front
        rho, v = self.exact(state)
        return {"position": state.compiled.data["x"].copy(), "density": state.data["rho"].copy(),
                "velocity": self._velocity(state), "exact_density": rho, "exact_velocity": v}


__all__ = ["CFL", "EMPTY", "MAX_CELLS", "MIN_CELLS", "RoadRiemannEngine", "godunov_step", "velocities"]
