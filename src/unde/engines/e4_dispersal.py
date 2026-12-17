"""Engine E4 for a population that grows and disperses in whole generations on
a line: an integrodifference equation (Kot, Lewis, van den Driessche 1996).

Executes :class:`~unde.spec.IntegrodifferenceRule` specs.  There is no
network: the habitat is one continuous dimension, represented by an evenly
spaced grid.  One step is one generation (the source's Eq. 6):

    N_(t+1)(x) = integral of k(x - y) f(N_t(y)) dy,

growth f at every point first, then dispersal with the kernel k.  The integral
is the extended trapezoidal rule on the grid, as in the source (caption of its
Fig. 2).  The source evaluates that sum with fast Fourier transforms; here it
is added up term by term.  The sums are the same, but a transform leaves a
rounding error of about 1e-16 of the largest density at every grid point, and
far ahead of the front the true density is smaller than that: after some
fifteen generations of tenfold growth that error would have grown into a
population everywhere.  All terms of the direct sum are positive, so every
density keeps its relative accuracy however small it is.  The work per
generation grows with the square of the number of grid points, which is
therefore limited.  What leaves the domain is lost, and a run ends as soon as
the population reaches an end of the domain.

Growth functions (``growth``):

* ``beverton-holt``  f(N) = R0 N / (1 + (R0 - 1) N / K)   (Eq. 2)
* ``ricker``         f(N) = N exp(r (1 - N / K)), r = ln R0   (Eq. 3)
* ``linear``         f(N) = R0 N   (Eq. 7)
* ``allee-step``     f(N) = K where N >= Nc, else 0   (the piecewise constant
  approximation of Fig. 6)

Kernels (``kernel``), all probability densities of the distance moved:

* ``normal``            sqrt(b / pi) exp(-b x^2)   (Fig. 1, curve 1; Eq. 10 with sigma^2 = 1 / (2 b))
* ``laplace``           (b / 2) exp(-b |x|)   (Fig. 1, curve 7; Eq. B.5)
* ``root-exponential``  (alpha^2 / 4) exp(-alpha sqrt|x|)   (Eq. 20; Fig. 1, curve 4)
* ``cauchy``            beta / (pi (beta^2 + x^2))   (Eq. 22)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import IntegrodifferenceRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState

Arr = NDArray[np.float64]

#: fewest and most grid points
MIN_POINTS, MAX_POINTS = 5, 70_000
#: a density above this ends the run with reason ``size-limit``
MAX_DENSITY = 1e200


def dispersal_kernel(kind: str, x: Any, scale: float) -> Arr:
    """The kernel ``kind`` at the displacements ``x``; ``scale`` is its one
    constant (b, alpha or beta in the module docstring)."""
    x = np.abs(np.asarray(x, np.float64))
    if kind == "normal":
        return np.asarray(math.sqrt(scale / math.pi) * np.exp(-scale * x * x))
    if kind == "laplace":
        return np.asarray(0.5 * scale * np.exp(-scale * x))
    if kind == "root-exponential":
        return np.asarray(0.25 * scale * scale * np.exp(-scale * np.sqrt(x)))
    if kind == "cauchy":
        return np.asarray(scale / (math.pi * (scale * scale + x * x)))
    raise ValueError(f"unknown kernel {kind!r}")


def growth(kind: str, n: Arr, r0: float, capacity: float, threshold: float) -> Arr:
    """f(N) for the growth function ``kind`` (see the module docstring)."""
    if kind == "beverton-holt":
        return np.asarray(r0 * n / (1.0 + (r0 - 1.0) / capacity * n))
    if kind == "ricker":
        return np.asarray(n * np.exp(math.log(r0) * (1.0 - n / capacity)))
    if kind == "linear":
        return np.asarray(r0 * n)
    if kind == "allee-step":
        return np.where(n >= threshold, capacity, 0.0)
    raise ValueError(f"unknown growth function {kind!r}")


def trapezoid_weights(n: int, dx: float) -> Arr:
    """Weights of the extended trapezoidal rule on ``n`` evenly spaced points."""
    w = np.full(n, dx)
    w[0] = w[-1] = 0.5 * dx
    return w


def disperse(grown: Arr, kernel: Arr, weights: Arr) -> Arr:
    """sum_j w_j k(x_i - x_j) g_j for every grid point i.  ``kernel`` holds k at
    the displacements -(n-1) dx ... (n-1) dx."""
    return np.asarray(np.convolve(kernel, grown * weights, mode="valid"))


def extent(x: Arr, density: Arr, level: float) -> float:
    """Distance from the origin (the grid point with x = 0) at which the
    density, followed towards larger x, first falls below ``level``; found by
    linear interpolation between grid points.  Zero when the density at the
    origin is below ``level``."""
    mid = int(np.argmin(np.abs(x)))
    right = density[mid:]
    if right[0] < level:
        return 0.0
    below = np.flatnonzero(right < level)
    if below.size == 0:
        return float(x[-1] - x[mid])
    j = int(below[0])
    a, b = float(right[j - 1]), float(right[j])
    dx = float(x[1] - x[0])
    return (j - 1) * dx + dx * (a - level) / (a - b)


class IntegrodifferenceEngine(SteppedEngine):
    """Growth and dispersal in generations on a line (engine E4)."""

    code = "E4"
    #: the source's Figs. 2, 3 and 5 show 12 generations
    default_max_steps = 12
    time_label = "Generation"
    substrate_kinds = ("none",)
    init_modes = ("random",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, IntegrodifferenceRule)
        points = float(params["grid_points"])
        if points != int(points) or not MIN_POINTS <= points <= MAX_POINTS:
            raise ValueError(f"{spec.id}: grid_points must be a whole number from {MIN_POINTS} to "
                             f"{MAX_POINTS}")
        for name in ("domain_length", "capacity", "extent_threshold"):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")
        if not float(params["r0"]) > 0.0:
            raise ValueError(f"{spec.id}: r0 must be greater than 0")
        scale = float(params[self._scale_name(str(params[rule.kernel]))])
        if not scale > 0.0:
            raise ValueError(f"{spec.id}: the constant of the kernel must be greater than 0")
        if params[rule.start] == "interval":
            half = float(params["initial_half_range"])
            if not 0.0 < half < 0.5 * float(params["domain_length"]):
                raise ValueError(f"{spec.id}: initial_half_range must lie between 0 and half the "
                                 "length of the domain")
        elif not float(params["source_strength"]) > 0.0:
            raise ValueError(f"{spec.id}: source_strength must be greater than 0")
        if params[rule.growth] == "allee-step" and not (
                0.0 < float(params["allee_threshold"]) <= float(params["capacity"])):
            raise ValueError(f"{spec.id}: allee_threshold must lie above 0 and not above the capacity")

    @staticmethod
    def _scale_name(kernel: str) -> str:
        return {"normal": "normal_b", "laplace": "laplace_b", "root-exponential": "root_alpha",
                "cauchy": "cauchy_beta"}[kernel]

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, IntegrodifferenceRule)
        n, length = int(float(params["grid_points"])), float(params["domain_length"])
        dx = length / (n - 1)
        x = (np.arange(n) - n // 2) * dx
        kind = str(params[rule.kernel])
        scale = float(params[self._scale_name(kind)])
        kernel = dispersal_kernel(kind, np.arange(-(n - 1), n) * dx, scale)
        grows = str(params[rule.growth])
        capacity, allee = float(params["capacity"]), float(params["allee_threshold"])
        level = allee if grows == "allee-step" else float(params["extent_threshold"])
        if params[rule.start] == "interval":
            start = np.where(np.abs(x) <= float(params["initial_half_range"]), capacity, 0.0)
        else:
            # a point source of the given strength: all of it in the middle grid cell
            start = np.zeros(n)
            start[n // 2] = float(params["source_strength"]) / dx
        return {"n": n, "dx": dx, "x": x, "kernel": kernel, "weights": trapezoid_weights(n, dx),
                "growth": grows, "r0": float(params["r0"]), "capacity": capacity, "allee": allee,
                "level": level, "start": start,
                # the trapezoidal sum of the kernel over all displacements inside the domain
                # as seen from the origin
                "kernel_mass": float(kernel[n - 1 - n // 2:2 * n - 1 - n // 2]
                                     @ trapezoid_weights(n, dx))}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("extent", "advance", "total_population", "peak_density")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        if init.mode != "random":
            raise ValueError("the start of this model is set by its parameters (start, "
                             "source_strength, initial_half_range), not by initial values")
        c = state.compiled.data
        density = c["start"].copy()
        reach = extent(c["x"], density, c["level"])
        state.data.update(density=density, extent=reach, advance=0.0, extents=[reach])

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        density = d["density"]
        return [d["extent"], d["advance"], float(density @ c["weights"]), float(density.max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        grown = growth(c["growth"], d["density"], c["r0"], c["capacity"], c["allee"])
        density = disperse(grown, c["kernel"], c["weights"])
        state.time = float(state.step + 1)
        d["density"] = density
        reach = extent(c["x"], density, c["level"])
        d["advance"], d["extent"] = reach - d["extent"], reach
        d["extents"].append(reach)
        peak = float(density.max())
        if not math.isfinite(peak) or peak > MAX_DENSITY:
            return "size-limit"
        if peak == 0.0:
            return "absorbed"
        if max(float(density[0]), float(density[-1])) >= c["level"]:
            # the population has reached an end of the domain
            return "size-limit"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        reach = np.asarray(d["extents"])
        steps = np.diff(reach)
        return {"generations": state.step, "final_extent": float(reach[-1]),
                "last_advance": float(steps[-1]) if steps.size else float("nan"),
                # change of the advance per generation: zero for a wave of constant speed
                "last_acceleration": float(steps[-1] - steps[-2]) if steps.size > 1 else float("nan"),
                "final_total_population": float(d["density"] @ c["weights"]),
                "final_peak_density": float(d["density"].max()),
                "kernel_mass_on_grid": c["kernel_mass"], "grid_spacing": c["dx"]}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The density profile at the end of the run, one entry per grid point."""
        return {"position": state.compiled.data["x"].copy(), "density": state.data["density"].copy()}
