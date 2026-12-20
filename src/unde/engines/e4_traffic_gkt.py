"""Engine E4, the gas-kinetic-based non-local traffic model (M.
Treiber, A. Hennecke and D. Helbing, Physical Review E 59 (1999)
239-253).

Executes :class:`~unde.spec.TrafficGktRule` with no network: the
substrate is a single lane of freeway closed into a ring, which is the
source's own setting for its stability diagram (Figs. 5-6, 'a ring of
circumference 10 km').

The two fields are the vehicle density and the average velocity, on a
grid of ``cells`` cells, stepped explicitly: the density by the
upwind flux of the continuity equation (Eq. 27), the velocity by Eq.
28, whose advection is taken upwind, whose pressure gradient
``(1/rho) d(rho A V^2)/dx`` is centred, and whose braking term is
read at the interaction point ``x + gamma (1/rho_max + T V)`` by
linear interpolation between the two cells it falls between.  The
source integrates with 'explicit finite-difference methods' and does
not say which, so the scheme is a choice; what is not a choice is
that the braking term is non-local, which is what keeps the upstream
front of a jam sharp instead of smearing it out the way a viscosity
term would.

The run starts from homogeneous traffic of density ``density``
carrying the equilibrium flow, with the dipole-shaped perturbation of
Eq. 38 added: a positive peak with a wider negative one ahead of it,
which is what traffic does to any localized disturbance within a
minute or two.  Whether that perturbation dies away, grows into one
cluster, or sets off a cascade of stop-and-go waves is the question
the source's Figs. 4-6 answer, and it is read off the run here as the
difference between the highest and lowest density once the pattern
has settled.

With ``local_braking`` set the braking term is read where the driver
is rather than ahead, which is what the macroscopic models before this
one did.  With ``constant_variance`` set the velocity variance is a
fixed fraction of the squared velocity rather than the Fermi function
of Eq. 22, the source's 'qualitative considerations' case.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_traffic_gkt import (
    gkt_capacity,
    gkt_equilibrium_flow,
    gkt_equilibrium_velocity,
    gkt_group_velocity,
    gkt_scaled_desired,
)
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TrafficGktRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

NAMES = ("desired", "jam_density", "relaxation", "headway", "anticipation", "free_variance",
         "extra_variance", "variance_centre", "variance_width", "road", "cells", "density",
         "amplitude", "rise", "fall", "offset", "step", "block")
CRITICAL = 59.0    # the source's critical V_0' for global stability at gamma = 1.2


class TrafficGktEngine(SteppedEngine):
    """Engine E4 for the gas-kinetic-based traffic model (see the module docstring)."""

    code = "E4"
    default_max_steps = 60
    substrate_kinds = ("none",)
    time_label = "Seconds"

    def _values(self, params: dict[str, Any], rule: TrafficGktRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TrafficGktRule)
        v = self._values(params, rule)
        if v["desired"] <= 0 or v["jam_density"] <= 0 or v["relaxation"] <= 0:
            raise ValueError(f"{spec.id}: the desired velocity, the maximum density and the "
                             "acceleration time must all be positive")
        if v["headway"] <= 0 or v["anticipation"] <= 0:
            raise ValueError(f"{spec.id}: the time headway and the anticipation factor must "
                             "be positive")
        if v["free_variance"] <= 0 or v["extra_variance"] < 0 or v["variance_width"] <= 0:
            raise ValueError(f"{spec.id}: the variance prefactor must be positive and its "
                             "crossover must have a width")
        if not 0.0 < v["density"] < v["jam_density"]:
            raise ValueError(f"{spec.id}: the average density must lie between an empty road "
                             "and a standing queue")
        if v["cells"] < 8 or v["road"] <= 0:
            raise ValueError(f"{spec.id}: the road must have a length and at least eight cells")
        if v["rise"] <= 0 or v["fall"] <= 0:
            raise ValueError(f"{spec.id}: the two peaks of the perturbation need a width")
        if v["step"] <= 0 or v["block"] < v["step"]:
            raise ValueError(f"{spec.id}: the time step must be positive and no longer than "
                             "the time between recorded rows")
        spacing = 1000.0 * v["road"] / v["cells"]
        if v["desired"] / 3.6 * v["step"] > 0.5 * spacing:
            raise ValueError(f"{spec.id}: the time step must keep a vehicle inside a cell: "
                             f"at most {0.5 * spacing / (v['desired'] / 3.6):.3g} seconds here")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any],
               rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TrafficGktRule)
        v = self._values(params, rule)
        if rule.constant_variance:
            v = {**v, "extra_variance": 0.0}
        fit = (v["free_variance"], v["extra_variance"], v["variance_centre"],
               v["variance_width"])
        capacity, at_density = gkt_capacity(v["desired"], v["headway"], v["relaxation"],
                                            v["jam_density"], *fit)
        return {**v, "local": bool(rule.local_braking), "capacity": capacity,
                "capacity_density": at_density,
                "scaled_desired": gkt_scaled_desired(v["desired"], v["relaxation"],
                                                     v["jam_density"]),
                "equilibrium_velocity": gkt_equilibrium_velocity(
                    v["density"], v["desired"], v["headway"], v["relaxation"],
                    v["jam_density"], *fit)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("highest density", "lowest density", "jam amplitude", "average velocity",
                "average flow")

    # ------------------------------------------------------------------ the fields

    def _prefactor(self, c: dict[str, Any], density: NDArray[Any]) -> NDArray[Any]:
        """A(rho) of Eq. 22 over the whole grid, in SI (densities in vehicles a metre)."""
        per_km = density * 1000.0
        return np.asarray(c["free_variance"] + c["extra_variance"]
                          * (np.tanh((per_km - c["variance_centre"]) / c["variance_width"])
                             + 1.0), dtype=np.float64)

    def _ahead(self, c: dict[str, Any], density: NDArray[Any],
               velocity: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        """The density and velocity at the interaction point, by linear interpolation."""
        if c["local"]:
            return (density, velocity)
        cells = int(c["cells"])
        spacing = c["road"] * 1000.0 / cells
        point = (np.arange(cells) * spacing
                 + c["anticipation"] * (1.0 / c["jam_density"] * 1000.0
                                        + c["headway"] * velocity))
        index = point / spacing
        low = np.floor(index).astype(np.int64) % cells
        part = index - np.floor(index)
        high = (low + 1) % cells
        return (density[low] * (1.0 - part) + density[high] * part,
                velocity[low] * (1.0 - part) + velocity[high] * part)

    def _rates(self, c: dict[str, Any], density: NDArray[Any],
               velocity: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        """The right-hand sides of Eqs. 27 and 28."""
        spacing = c["road"] * 1000.0 / int(c["cells"])
        prefactor = self._prefactor(c, density)
        ahead_density, ahead_velocity = self._ahead(c, density, velocity)
        variance = prefactor * velocity * velocity
        ahead_variance = self._prefactor(c, ahead_density) * ahead_velocity * ahead_velocity
        spread = np.sqrt(np.maximum(variance + ahead_variance, 1e-12))
        difference = (velocity - ahead_velocity) / spread
        normal = np.exp(-0.5 * difference * difference) / math.sqrt(2.0 * math.pi)
        below = 0.5 * (1.0 + np.vectorize(math.erf)(difference / math.sqrt(2.0)))
        boltzmann = 2.0 * (difference * normal + (1.0 + difference * difference) * below)
        room = np.maximum(1.0 - ahead_density * 1000.0 / c["jam_density"], 1e-3)
        jam_prefactor = float(self._prefactor(c, np.asarray([c["jam_density"] / 1000.0]))[0])
        desired = c["desired"] / 3.6
        braking = (desired * prefactor / (c["relaxation"] * jam_prefactor)
                   * (ahead_density * c["headway"] * velocity / room) ** 2 * boltzmann)
        flux = density * velocity
        rate_density = -(flux - np.roll(flux, 1)) / spacing
        pressure = density * variance
        rate_velocity = (-velocity * (velocity - np.roll(velocity, 1)) / spacing
                         - (np.roll(pressure, -1) - np.roll(pressure, 1))
                         / (2.0 * spacing * np.maximum(density, 1e-12))
                         + (desired - velocity) / c["relaxation"] - braking)
        return (rate_density, rate_velocity)

    # ------------------------------------------------------------------ the run

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        cells = int(c["cells"])
        spacing = c["road"] * 1000.0 / cells
        position = np.arange(cells) * spacing
        middle = 0.5 * c["road"] * 1000.0
        # Eq. 38: a positive peak with a wider negative one a kilometre ahead of it
        shape = (np.cosh((position - middle) / c["rise"]) ** -2
                 - (c["rise"] / c["fall"])
                 * np.cosh((position - middle - c["offset"]) / c["fall"]) ** -2)
        density = (c["density"] + c["amplitude"] * shape) / 1000.0
        density = np.clip(density, 1e-6, 0.999 * c["jam_density"] / 1000.0)
        fit = (c["free_variance"], c["extra_variance"], c["variance_centre"],
               c["variance_width"])
        velocity = np.asarray(
            [gkt_equilibrium_velocity(float(x) * 1000.0, c["desired"], c["headway"],
                                      c["relaxation"], c["jam_density"], *fit) / 3.6
             for x in density], dtype=np.float64)
        state.data.update(density=density, velocity=velocity, t=0.0, crowded=False)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        density = d["density"] * 1000.0
        flow = d["density"] * d["velocity"] * 3600.0
        return [float(density.max()), float(density.min()),
                float(density.max() - density.min()), float(d["velocity"].mean() * 3.6),
                float(flow.mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        left, dt = c["block"], c["step"]
        ceiling = c["jam_density"] / 1000.0
        while left > 1e-12:
            step = min(dt, left)
            rate_density, rate_velocity = self._rates(c, d["density"], d["velocity"])
            density = d["density"] + step * rate_density
            velocity = d["velocity"] + step * rate_velocity
            if density.max() >= ceiling:
                d["crowded"] = True
            d["density"] = np.clip(density, 1e-9, 0.999 * ceiling)
            d["velocity"] = np.clip(velocity, 0.0, 2.0 * c["desired"] / 3.6)
            left -= step
            d["t"] += step
        state.time = d["t"]
        if not np.all(np.isfinite(d["density"])) or not np.all(np.isfinite(d["velocity"])):
            d["unstable"] = True
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        fit = (c["free_variance"], c["extra_variance"], c["variance_centre"],
               c["variance_width"])
        density = d["density"] * 1000.0
        jam, out = float(density.max()), float(density.min())
        amplitude = jam - out
        flows = (gkt_equilibrium_flow(jam, c["desired"], c["headway"], c["relaxation"],
                                      c["jam_density"], *fit),
                 gkt_equilibrium_flow(out, c["desired"], c["headway"], c["relaxation"],
                                      c["jam_density"], *fit))
        jammed = bool(amplitude > 0.25 * c["density"])
        return {
            "jam_density": jam,
            "outflow_density": out,
            "amplitude": float(amplitude),
            "jammed": jammed,
            "outflow": float(flows[1]),
            "jam_flow": float(flows[0]),
            "group_velocity": float(gkt_group_velocity(jam, flows[0], out, flows[1]))
            if jammed else 0.0,
            "clusters": int(np.count_nonzero(
                (density > 0.5 * (jam + out))
                & (np.roll(density, 1) <= 0.5 * (jam + out)))) if jammed else 0,
            "mean_flow": float((d["density"] * d["velocity"] * 3600.0).mean()),
            "mean_velocity": float(d["velocity"].mean() * 3.6),
            "capacity": float(c["capacity"]),
            "capacity_density": float(c["capacity_density"]),
            "equilibrium_velocity": float(c["equilibrium_velocity"]),
            "equilibrium_flow": float(c["density"] * c["equilibrium_velocity"]),
            "scaled_desired": float(c["scaled_desired"]),
            "globally_stable": bool(c["scaled_desired"] <= CRITICAL),
            "overcrowded": bool(d["crowded"]),
            "unstable": bool(d.get("unstable", False)),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        spacing = c["road"] / int(c["cells"])
        return {"position": np.arange(int(c["cells"]), dtype=np.float64) * spacing,
                "density": d["density"] * 1000.0,
                "velocity": d["velocity"] * 3.6,
                "flow": d["density"] * d["velocity"] * 3600.0}
