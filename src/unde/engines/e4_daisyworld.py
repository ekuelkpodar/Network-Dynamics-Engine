"""Engine E4, Daisyworld (A. J. Watson and J. E. Lovelock, Tellus 35B
(1983) 284-289).

Executes :class:`~unde.spec.DaisyworldRule` with no network.  The run
is the luminosity sweep of Fig. 1: the solar constant is multiplied by
L, the two daisy areas are integrated to a steady state at that L, one
row is recorded, L is stepped on and the areas carry over as the next
starting point.  Where a kind has died out it is restarted from
``start_area``, as the source describes.

Within one value of L the areas obey Eqs. 1-2,

    da_b/dt = a_b (x beta_b - gamma),  da_w/dt = a_w (x beta_w - gamma),
    x = p - a_b - a_w,

with the growth rate beta of Eq. 3, the albedo of Eq. 5, the planetary
temperature of Eq. 4 and the local temperatures of Eq. 7, or of Eq. 6
with ``quartic`` set.  They are stepped with the classical fourth-order
Runge-Kutta rule until neither area moves by more than ``tolerance`` in
a step, or until ``settle`` steps have been taken.

With ``black_only`` or ``white_only`` set the other kind is held at
zero, which gives panels (b) and (c) of Fig. 1; a population whose
albedo is set equal to the bare ground then gives the no-feedback panel
(a).  With ``cooling`` set the sweep runs from the high luminosity
downward, which is how the source shows the hysteresis of panel (c).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_daisyworld import (
    daisy_growth,
    daisy_local_temperature,
    daisy_local_temperature_quartic,
    daisy_planet_temperature,
    daisy_steady_bare_ground,
    daisy_steady_temperatures,
)
from ..run.config import InitSpec, StopSpec
from ..spec import DaisyworldRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("death", "fertile", "solar", "stefan", "insulation", "albedo_ground", "albedo_black",
         "albedo_white", "optimum", "curvature", "start_area", "luminosity_start",
         "luminosity_step", "step", "settle", "tolerance")


class DaisyworldEngine(SteppedEngine):
    """Engine E4 for Daisyworld (see the module docstring)."""

    code = "E4"
    default_max_steps = 240
    substrate_kinds = ("none",)
    time_label = "Solar luminosity"

    def _values(self, params: dict[str, Any], rule: DaisyworldRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DaisyworldRule)
        v = self._values(params, rule)
        for key in ("death", "solar", "stefan", "optimum", "curvature", "luminosity_step",
                    "step", "settle", "tolerance"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key.replace('_', ' ')} must be positive")
        if not 0 < v["fertile"] <= 1:
            raise ValueError(f"{spec.id}: the fertile fraction of the planet lies in (0, 1]")
        for key in ("albedo_ground", "albedo_black", "albedo_white"):
            if not 0 <= v[key] <= 1:
                raise ValueError(f"{spec.id}: every albedo lies in [0, 1]")
        if not 0 < v["start_area"] < v["fertile"]:
            raise ValueError(f"{spec.id}: a seeded patch must be positive and smaller than the "
                             "fertile ground")
        if v["luminosity_start"] <= 0:
            raise ValueError(f"{spec.id}: the luminosity must be positive")
        if v["death"] >= 1.0:
            raise ValueError(f"{spec.id}: a death rate at or above one leaves no daisy alive, "
                             "since the growth rate never exceeds one")
        if rule.black_only and rule.white_only:
            raise ValueError(f"{spec.id}: a run cannot keep only the black and only the white "
                             "daisies at once")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DaisyworldRule)
        v = self._values(params, rule)
        cold, warm = daisy_steady_temperatures(v["albedo_black"], v["albedo_white"],
                                               v["insulation"], v["optimum"])
        bare = daisy_steady_bare_ground(v["albedo_black"], v["albedo_white"], v["death"],
                                        v["insulation"], v["optimum"], v["curvature"])
        return {**v, "black_only": rule.black_only, "white_only": rule.white_only,
                "cooling": rule.cooling, "quartic": rule.quartic,
                "steady_white": cold, "steady_black": warm, "steady_bare": bare,
                "albedos": np.array([v["albedo_black"], v["albedo_white"]], dtype=np.float64)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("black area", "white area", "bare ground", "effective temperature",
                "lifeless temperature", "black temperature", "white temperature")

    def _state(self, c: dict[str, Any], areas: NDArray[np.float64],
               luminosity: float) -> tuple[float, NDArray[np.float64]]:
        """The planetary temperature and the two local temperatures at these areas."""
        ground = 1.0 - float(areas.sum())
        albedo = ground * c["albedo_ground"] + float(areas @ c["albedos"])
        planet = daisy_planet_temperature(luminosity, albedo, c["solar"], c["stefan"])
        if c["quartic"]:
            local = daisy_local_temperature_quartic(albedo, c["albedos"], planet, c["insulation"],
                                                    c["optimum"])
        else:
            local = daisy_local_temperature(albedo, c["albedos"], planet, c["insulation"])
        return planet, local

    def _rates(self, c: dict[str, Any], areas: NDArray[np.float64],
               luminosity: float) -> NDArray[np.float64]:
        bare = c["fertile"] - float(areas.sum())
        _, local = self._state(c, np.maximum(areas, 0.0), luminosity)
        growth = daisy_growth(local, c["optimum"], c["curvature"])
        rates = areas * (max(bare, 0.0) * growth - c["death"])
        if c["black_only"]:
            rates[1] = 0.0
        if c["white_only"]:
            rates[0] = 0.0
        return np.asarray(rates, dtype=np.float64)

    def _settle(self, c: dict[str, Any], areas: NDArray[np.float64],
                luminosity: float) -> NDArray[np.float64]:
        dt = c["step"]
        for _ in range(int(c["settle"])):
            k1 = self._rates(c, areas, luminosity)
            k2 = self._rates(c, areas + 0.5 * dt * k1, luminosity)
            k3 = self._rates(c, areas + 0.5 * dt * k2, luminosity)
            k4 = self._rates(c, areas + dt * k3, luminosity)
            moved = (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            areas = np.clip(areas + moved, 0.0, c["fertile"])
            if float(np.abs(moved).max()) < c["tolerance"]:
                break
        return areas

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        areas = np.full(2, c["start_area"], dtype=np.float64)
        if c["black_only"]:
            areas[1] = 0.0
        if c["white_only"]:
            areas[0] = 0.0
        luminosity = c["luminosity_start"]
        state.data.update(areas=self._settle(c, areas, luminosity), luminosity=luminosity,
                          rows=[])
        state.time = luminosity

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        areas, luminosity = d["areas"], d["luminosity"]
        planet, local = self._state(c, areas, luminosity)
        lifeless = daisy_planet_temperature(luminosity, c["albedo_ground"], c["solar"],
                                            c["stefan"])
        row = [float(areas[0]), float(areas[1]), c["fertile"] - float(areas.sum()), planet,
               lifeless, float(local[0]), float(local[1])]
        d["rows"].append(row)
        return row

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        step = -c["luminosity_step"] if c["cooling"] else c["luminosity_step"]
        luminosity = d["luminosity"] + step
        if luminosity <= 0.0:
            return "the sun has gone out"
        # a kind that has died out is seeded again, as the source does at each new luminosity
        areas = np.where(d["areas"] > c["start_area"], d["areas"], c["start_area"])
        if c["black_only"]:
            areas[1] = 0.0
        if c["white_only"]:
            areas[0] = 0.0
        d["areas"] = self._settle(c, areas, luminosity)
        d["luminosity"] = luminosity
        state.time = luminosity
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        rows = np.asarray(d["rows"], dtype=np.float64)
        black, white, planet, lifeless = rows[:, 0], rows[:, 1], rows[:, 3], rows[:, 4]
        alive = (black + white) > 10.0 * c["start_area"]
        span = float(np.ptp(planet[alive])) if alive.any() else float("nan")
        bare = rows[:, 2]
        return {"luminosities": int(rows.shape[0]),
                "life_present": int(alive.sum()),
                "first_life_luminosity": float(c["luminosity_start"]
                                               + c["luminosity_step"]
                                               * (-1 if c["cooling"] else 1)
                                               * float(np.argmax(alive))) if alive.any()
                else float("nan"),
                "temperature_span_with_life": span,
                "temperature_span_without_life": (float(np.ptp(lifeless[alive]))
                                                  if alive.any() else float("nan")),
                "coldest_with_life": float(planet[alive].min()) if alive.any() else float("nan"),
                "warmest_with_life": float(planet[alive].max()) if alive.any() else float("nan"),
                "mean_bare_ground_with_life": (float(bare[alive].mean()) if alive.any()
                                               else float("nan")),
                "largest_black_area": float(black.max()),
                "largest_white_area": float(white.max()),
                "final_luminosity": float(d["luminosity"]),
                "steady_black_temperature": c["steady_black"],
                "steady_white_temperature": c["steady_white"],
                "steady_bare_ground": c["steady_bare"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"area": np.asarray(state.data["areas"], dtype=np.float64)}
