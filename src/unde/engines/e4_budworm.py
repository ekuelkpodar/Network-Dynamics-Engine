"""Engine E4, the spruce budworm and its forest (D. Ludwig, D. D. Jones
and C. S. Holling, Journal of Animal Ecology 47 (1978) 315-332).

Executes :class:`~unde.spec.BudwormRule` with no network.  The default
run is the three-equation model of Eqs. 3, 10 and 11, with the budworm
capacity and the half-saturation density of the birds both carried by
the branch surface (Eqs. 13-14),

    dB/dt = r_B B (1 - B / (K' S)) - beta B^2 / ((alpha' S)^2 + B^2),
    dS/dt = r_S S (1 - (S / K_S) (K_E / E)),
    dE/dt = r_E E (1 - E / K_E) - P B / S.

The budworm is held down by the birds while the forest is young,
because R = alpha' r_B S / beta rises with the branch surface; once R
crosses the upper fold of the cusped curve the endemic equilibrium
disappears and the population jumps to the outbreak branch, which eats
the energy reserve and collapses the forest.  The reserve then goes
negative, which the source calls unrealistic, so the run stops when it
reaches zero.

With ``regenerating`` set the capacity and the consumption are damped
below an energy threshold T_E (Eqs. 20-22),

    dB/dt = r_B B (1 - (B / (K' S)) (T_E^2 + E^2) / E^2) - predation,
    dE/dt = r_E E (1 - E / K_E) - P (B / S) E^2 / (T_E^2 + E^2),

which keeps the reserve positive and lets outbreak after outbreak
follow.  With ``fixed_forest`` set the branch surface and the reserve
are held where they started and only the budworm equation is stepped,
which is the fast subsystem of Eqs. 3 and 9.

The three equations are stepped with the classical fourth-order
Runge-Kutta rule on sub-steps short enough that no variable moves by
more than a fixed fraction, which matters near the collapse, where the
reserve divides into the branch equation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_budworm import (
    budworm_consumption_ratio,
    budworm_folds,
    budworm_is_bistable,
    budworm_scaled_capacity,
    budworm_scaled_growth,
)
from ..run.config import InitSpec, StopSpec
from ..spec import BudwormRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("budworm_growth", "capacity", "predation", "half_density", "surface_growth",
         "surface_capacity", "energy_capacity", "energy_growth", "consumption",
         "energy_threshold", "start_surface", "start_energy", "start_budworm", "outbreak",
         "step", "block")
_FLOOR = 1e-12
_COLLAPSE = 1e-3


class BudwormEngine(SteppedEngine):
    """Engine E4 for the spruce budworm and its forest (see the module docstring)."""

    code = "E4"
    default_max_steps = 2000
    substrate_kinds = ("none",)
    time_label = "Year"

    def _values(self, params: dict[str, Any], rule: BudwormRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BudwormRule)
        v = self._values(params, rule)
        for key in ("budworm_growth", "capacity", "predation", "half_density", "surface_growth",
                    "surface_capacity", "energy_capacity", "energy_growth"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key.replace('_', ' ')} must be positive")
        if v["consumption"] < 0:
            raise ValueError(f"{spec.id}: the budworm cannot give energy back to the trees")
        if not 0 < v["start_surface"] <= v["surface_capacity"]:
            raise ValueError(f"{spec.id}: the forest must start with some branch surface, and no "
                             "more than its carrying capacity")
        if not 0 < v["start_energy"] <= v["energy_capacity"]:
            raise ValueError(f"{spec.id}: the energy reserve must start positive and no larger "
                             "than its capacity")
        if v["start_budworm"] <= 0:
            raise ValueError(f"{spec.id}: a population that starts at zero can never grow")
        if v["outbreak"] <= 0:
            raise ValueError(f"{spec.id}: the density that counts as an outbreak must be positive")
        if v["step"] <= 0 or v["block"] <= 0:
            raise ValueError(f"{spec.id}: the integration step and the recorded step must both be "
                             "positive")
        if rule.regenerating and v["energy_threshold"] <= 0:
            raise ValueError(f"{spec.id}: the regenerating model needs a positive energy threshold")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BudwormRule)
        v = self._values(params, rule)
        scaled_capacity = budworm_scaled_capacity(v["capacity"], v["half_density"])
        ratio = budworm_consumption_ratio(v["consumption"], v["capacity"], v["energy_growth"],
                                          v["energy_capacity"])
        folds = budworm_folds(scaled_capacity)
        full = budworm_scaled_growth(v["budworm_growth"], v["half_density"], v["predation"],
                                     v["surface_capacity"])
        return {**v, "regenerating": rule.regenerating, "fixed_forest": rule.fixed_forest,
                "scaled_capacity": scaled_capacity, "ratio": ratio, "folds": folds,
                "growth_at_full_forest": full}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("budworm per branch", "budworm density", "branch surface", "energy reserve",
                "scaled budworm density")

    @staticmethod
    def _rates(c: dict[str, Any], y: NDArray[np.float64]) -> NDArray[np.float64]:
        """The right-hand sides of Eqs. 3, 10 and 11, or of Eqs. 20-22 when regenerating."""
        budworm, surface, energy = (max(float(y[0]), 0.0), max(float(y[1]), _FLOOR),
                                    max(float(y[2]), _FLOOR))
        capacity = c["capacity"] * surface
        half = c["half_density"] * surface
        damping = 1.0
        if c["regenerating"]:
            threshold = c["energy_threshold"]
            damping = energy * energy / (threshold * threshold + energy * energy)
        crowding = 1.0 - (budworm / capacity) / damping
        eaten = c["predation"] * budworm * budworm / (half * half + budworm * budworm)
        d_budworm = c["budworm_growth"] * budworm * crowding - eaten
        if c["fixed_forest"]:
            return np.array([d_budworm, 0.0, 0.0], dtype=np.float64)
        d_surface = c["surface_growth"] * surface * (
            1.0 - (surface / c["surface_capacity"]) * (c["energy_capacity"] / energy))
        d_energy = (c["energy_growth"] * energy * (1.0 - energy / c["energy_capacity"])
                    - c["consumption"] * (budworm / surface) * damping)
        return np.array([d_budworm, d_surface, d_energy], dtype=np.float64)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        surface = c["start_surface"]
        state.data.update(
            y=np.array([c["start_budworm"] * surface, surface, c["start_energy"]],
                       dtype=np.float64),
            t=0.0, peak=0.0, peak_time=0.0, largest_surface=surface, above=False, onsets=[],
            collapsed=False)

    def _row(self, state: SteppedState) -> list[float]:
        c, y = state.compiled.data, state.data["y"]
        surface = max(float(y[1]), _FLOOR)
        return [float(y[0]) / surface, float(y[0]), surface, float(y[2]),
                float(y[0]) / (c["half_density"] * surface)]

    def _advance(self, c: dict[str, Any], y: NDArray[np.float64],
                 dt: float) -> NDArray[np.float64]:
        k1 = self._rates(c, y)
        k2 = self._rates(c, y + 0.5 * dt * k1)
        k3 = self._rates(c, y + 0.5 * dt * k2)
        k4 = self._rates(c, y + dt * k3)
        return np.asarray(y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), dtype=np.float64)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left = c["block"]
        while left > 1e-12:
            y = d["y"]
            rates = self._rates(c, y)
            # no variable may move by more than a fiftieth of itself in one sub-step, which
            # keeps the step short through the collapse, where E divides into the branch equation
            moving = np.abs(rates) > 0.0
            bound = c["step"]
            if np.any(moving):
                bound = min(bound, 0.02 * float(np.min(np.abs(y[moving]) / np.abs(rates[moving]))))
            dt = min(left, max(bound, 1e-9))
            d["y"] = self._advance(c, y, dt)
            left -= dt
            d["t"] += dt
            surface = max(float(d["y"][1]), _FLOOR)
            per_branch = float(d["y"][0]) / surface
            if per_branch > d["peak"]:
                d["peak"], d["peak_time"] = per_branch, d["t"]
            d["largest_surface"] = max(d["largest_surface"], surface)
            if per_branch > c["outbreak"] and not d["above"]:
                d["above"] = True
                d["onsets"].append(d["t"])
            elif per_branch < 0.5 * c["outbreak"]:
                d["above"] = False
            if not c["regenerating"] and not c["fixed_forest"] and (
                    float(d["y"][2]) <= _COLLAPSE * c["energy_capacity"]
                    or surface <= _COLLAPSE * c["surface_capacity"]):
                # both equations are singular where the reserve reaches zero, since it divides
                # into the branch equation; the run stops a thousandth short of that point
                d["y"][1] = max(float(d["y"][1]), 0.0)
                d["y"][2] = max(float(d["y"][2]), 0.0)
                d["collapsed"] = True
                state.time = d["t"]
                return "the forest has collapsed: its energy reserve has run out"
        state.time = d["t"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        y = d["y"]
        surface = max(float(y[1]), _FLOOR)
        onsets = np.asarray(d["onsets"], dtype=np.float64)
        periods = np.diff(onsets)
        folds = c["folds"]
        largest = d["largest_surface"]
        growth_at_largest = budworm_scaled_growth(c["budworm_growth"], c["half_density"],
                                                  c["predation"], largest)
        return {"peak_per_branch": d["peak"],
                "peak_year": d["peak_time"],
                "final_per_branch": float(y[0]) / surface,
                "final_surface_fraction": surface / c["surface_capacity"],
                "largest_surface_fraction": largest / c["surface_capacity"],
                "final_energy": float(y[2]),
                "outbreaks": int(onsets.size),
                "first_outbreak_year": float(onsets[0]) if onsets.size else float("nan"),
                "mean_period": float(periods.mean()) if periods.size else float("nan"),
                "forest_collapsed": bool(d["collapsed"]),
                "scaled_capacity": c["scaled_capacity"],
                "consumption_ratio": c["ratio"],
                "forest_can_balance": bool(c["ratio"] <= 0.25),
                "upper_fold": float(folds[-1]) if folds else float("nan"),
                "scaled_growth_at_largest_forest": growth_at_largest,
                "scaled_growth_at_full_forest": c["growth_at_full_forest"],
                "bistable_at_largest_forest": budworm_is_bistable(growth_at_largest,
                                                                  c["scaled_capacity"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"outbreak_year": np.asarray(state.data["onsets"], dtype=np.float64)}
