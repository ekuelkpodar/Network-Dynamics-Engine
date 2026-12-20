"""Engine E4, Dieterich's rate-and-state law for the rate of
earthquake production (J. Dieterich, Journal of Geophysical Research
99 (1994) 2601-2618).

Executes :class:`~unde.spec.SeismicityRule` with no network.  A
seismically active volume holds a population of nucleation sources
whose distribution is carried by a single state variable gamma,
evolving by Eq. B14,

    d gamma = (1 / A sigma) [dt - gamma d tau
                             + gamma (tau / sigma - alpha) d sigma],

and the rate of earthquakes is R = r / (gamma tau_r) (Eq. 11).  The
volume starts at the steady state gamma = 1 / tau_dot of Eq. 10, so it
is producing earthquakes at its background rate; a mainshock then
applies a step of shear stress, which divides gamma by
exp(delta tau / A sigma) (Eq. B11) and so multiplies the rate.  From
there the stressing goes on and gamma climbs back, which is the
aftershock sequence.

The rows are recorded on a geometric schedule, because the decay runs
over four or five decades of time: the first row covers
``first_block`` and each row after it covers ``growth`` times the
last.

Alongside the volume's own rate the engine follows the rate from a
ring around a circular mainshock rupture, Eq. 21 integrated over
distance, which is the source's Figure 5; the rate from a region
decays more slowly than the 1/t of a single point.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_seismicity import (
    seismicity_crack_stress,
    seismicity_merge_time,
    seismicity_omori_coefficients,
    seismicity_rate,
    seismicity_rate_at_distance,
    seismicity_relaxation_time,
    seismicity_state_after_step,
    seismicity_steady_state,
    seismicity_zone_edge,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SeismicityRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("friction", "normal_stress", "shear_stress", "stressing_rate", "reference_rate",
         "background", "shear_step", "normal_step", "alpha", "step_time", "mainshock_drop",
         "crack_radius", "outer_distance", "samples", "region_inner", "region_outer",
         "log_amplitude", "log_scale", "step", "first_block", "growth")


class SeismicityEngine(SteppedEngine):
    """Engine E4 for the rate-and-state seismicity law (see the module docstring)."""

    code = "E4"
    default_max_steps = 300
    substrate_kinds = ("none",)
    time_label = "Year"

    def _values(self, params: dict[str, Any], rule: SeismicityRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SeismicityRule)
        v = self._values(params, rule)
        for key in ("friction", "normal_stress", "reference_rate", "background", "crack_radius",
                    "step", "first_block"):
            if v[key] <= 0:
                raise ValueError(f"{spec.id}: {key.replace('_', ' ')} must be positive")
        if v["stressing_rate"] <= 0:
            raise ValueError(f"{spec.id}: the source's solutions assume the volume is being "
                             "stressed; a zero rate is the held-fixed variant")
        if v["normal_stress"] + v["normal_step"] <= 0:
            raise ValueError(f"{spec.id}: the step cannot take the effective normal stress to "
                             "zero or below")
        if v["mainshock_drop"] >= 0:
            raise ValueError(f"{spec.id}: a stress drop on the rupture is negative")
        if v["region_inner"] <= 1.0 or v["region_outer"] <= v["region_inner"]:
            raise ValueError(f"{spec.id}: the ring lies outside the crack, so the inner radius "
                             "is above one crack radius and below the outer one")
        if v["outer_distance"] <= 1.0:
            raise ValueError(f"{spec.id}: the distance profile reaches past the crack")
        if v["samples"] < 2:
            raise ValueError(f"{spec.id}: the profile needs at least two distances")
        if v["growth"] < 1.0:
            raise ValueError(f"{spec.id}: the recorded interval cannot shrink")
        if rule.logarithmic and v["log_scale"] <= 0:
            raise ValueError(f"{spec.id}: logarithmic stressing needs a positive time scale")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, SeismicityRule)
        v = self._values(params, rule)
        product = v["friction"] * v["normal_stress"]
        after = v["stressing_rate"] if not rule.held_fixed else 0.0
        relaxation = seismicity_relaxation_time(v["friction"], v["normal_stress"],
                                                v["stressing_rate"])
        first, second = seismicity_omori_coefficients(v["background"], v["shear_step"],
                                                      v["friction"], v["normal_stress"],
                                                      v["reference_rate"])
        count = int(v["samples"])
        distances = np.linspace(v["crack_radius"] * 1.001,
                                v["crack_radius"] * v["outer_distance"], count)
        ring = np.linspace(v["crack_radius"] * v["region_inner"],
                           v["crack_radius"] * v["region_outer"], max(count, 200))
        return {**v, "held_fixed": rule.held_fixed, "logarithmic": rule.logarithmic,
                "product": product, "after_rate": after, "relaxation": relaxation,
                "omori_a": first, "omori_b": second, "distances": distances, "ring": ring,
                "merge": seismicity_merge_time(v["shear_step"], v["friction"],
                                               v["normal_stress"], v["reference_rate"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("earthquake rate", "rate over background", "state variable", "shear stress",
                "rate from the ring")

    @staticmethod
    def _stressing_rate(c: dict[str, Any], time: float) -> float:
        """The stressing rate in force at a given time after the step."""
        if time < c["step_time"]:
            return float(c["stressing_rate"])
        if c["held_fixed"]:
            return 0.0
        if c["logarithmic"]:
            elapsed = time - c["step_time"]
            return float(c["log_amplitude"] * c["log_scale"] / (c["log_scale"] * elapsed + 1.0))
        return float(c["stressing_rate"])

    def _rate_of_state(self, c: dict[str, Any], time: float, state: float) -> float:
        """Eq. B14 with the normal stress held constant through the run."""
        return float((1.0 - state * self._stressing_rate(c, time)) / c["product"])

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        settled = seismicity_steady_state(c["stressing_rate"])
        state.data.update(gamma=settled, t=0.0, stress=c["shear_stress"], stepped=False,
                          block=c["first_block"], settled=settled)
        if c["step_time"] <= 0.0:
            self._apply_step(state)

    def _apply_step(self, state: SteppedState) -> None:
        c, d = state.compiled.data, state.data
        d["gamma"] = seismicity_state_after_step(d["gamma"], d["stress"], c["shear_step"],
                                                 c["normal_stress"], c["friction"],
                                                 c["normal_step"], c["alpha"])
        d["stress"] += c["shear_step"]
        d["stepped"] = True

    def _ring_rate(self, c: dict[str, Any], elapsed: float) -> float:
        """Eq. 21 integrated over the ring, the source's Figure 5."""
        if elapsed < 0.0:
            return float(c["background"])
        radii = c["ring"]
        rates = np.array([seismicity_rate_at_distance(elapsed, float(x), c["background"],
                                                      c["mainshock_drop"], c["crack_radius"],
                                                      c["friction"], c["normal_stress"],
                                                      c["reference_rate"], c["stressing_rate"])
                          for x in radii])
        # an area-weighted mean over the ring, the sources being spread evenly through it
        weights = radii**2
        return float(np.trapezoid(rates * weights, radii) / np.trapezoid(weights, radii))

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        rate = seismicity_rate(d["gamma"], c["background"], c["reference_rate"])
        return [rate, rate / c["background"], float(d["gamma"]), float(d["stress"]),
                self._ring_rate(c, d["t"] - c["step_time"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left = d["block"]
        while left > 1e-18:
            step = min(c["step"], left)
            if not d["stepped"] and d["t"] < c["step_time"] < d["t"] + step:
                step = c["step_time"] - d["t"]
            gamma, time = d["gamma"], d["t"]
            k1 = self._rate_of_state(c, time, gamma)
            k2 = self._rate_of_state(c, time + 0.5 * step, gamma + 0.5 * step * k1)
            k3 = self._rate_of_state(c, time + 0.5 * step, gamma + 0.5 * step * k2)
            k4 = self._rate_of_state(c, time + step, gamma + step * k3)
            d["gamma"] = gamma + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            d["stress"] += self._stressing_rate(c, time) * step
            left -= step
            d["t"] = time + step
            if not d["stepped"] and d["t"] >= c["step_time"]:
                self._apply_step(state)
        d["block"] *= c["growth"]
        state.time = d["t"]
        if d["gamma"] <= 0.0 or not np.isfinite(d["gamma"]):
            return "the state variable has left the range the solutions hold on"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        rate = seismicity_rate(d["gamma"], c["background"], c["reference_rate"])
        after_step = seismicity_rate(
            seismicity_state_after_step(c["stressing_rate"] ** -1.0, c["shear_stress"],
                                        c["shear_step"], c["normal_stress"], c["friction"],
                                        c["normal_step"], c["alpha"]),
            c["background"], c["reference_rate"])
        edge = seismicity_zone_edge(max(d["t"] - c["step_time"], 0.0), c["relaxation"],
                                    c["mainshock_drop"], c["friction"], c["normal_stress"],
                                    c["crack_radius"])
        return {
            "earthquake_rate": rate,
            "rate_over_background": rate / c["background"],
            "state_variable": float(d["gamma"]),
            "steady_state": float(d["settled"]),
            "aftershock_duration": float(c["relaxation"]),
            "merge_time": float(c["merge"]),
            "omori_a": float(c["omori_a"]),
            "omori_b": float(c["omori_b"]),
            "initial_rate": after_step,
            "initial_rate_over_background": after_step / c["background"],
            "stress_step_over_product": float(c["shear_step"] / c["product"]),
            "zone_edge": float(edge),
            "shear_stress": float(d["stress"]),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        elapsed = max(d["t"] - c["step_time"], 0.0)
        radii = c["distances"]
        return {
            "distance": np.asarray(radii / c["crack_radius"], dtype=np.float64),
            "stress_change": np.asarray(
                [seismicity_crack_stress(c["mainshock_drop"], c["crack_radius"], float(x))
                 for x in radii], dtype=np.float64),
            "rate_at_distance": np.asarray(
                [seismicity_rate_at_distance(elapsed, float(x), c["background"],
                                             c["mainshock_drop"], c["crack_radius"],
                                             c["friction"], c["normal_stress"],
                                             c["reference_rate"], c["stressing_rate"])
                 for x in radii], dtype=np.float64),
        }
