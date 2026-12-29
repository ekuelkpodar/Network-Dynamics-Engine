"""Engine E12, interacting run-and-tumble particles in one dimension and their
self-trapping (J. Tailleur and M. E. Cates, 'Statistical mechanics of
interacting run-and-tumble bacteria', Phys. Rev. Lett. 100 (2008) 218103;
read from arXiv:0803.1069v2).

Executes :class:`~unde.spec.RunTumbleRule`.  On large scales a run-and-tumble
particle with speed v and tumble rate alpha, the same for both directions,
diffuses with D = v^2/alpha and drifts with V = -v v'/alpha (Eqs. 5-6); its
Ito-Langevin form is dx = A dt + C dW with A = V + D' = v v'/alpha and
C = (2D)^(1/2) (Eq. 10).  With the speed a function of the coarse-grained
density, v = v(rho~), the same equation governs many interacting particles.
The paper's Fig. 1 uses v(rho) = v0 exp[-lambda phi arctan(rho/phi)], rho~ the
density smoothed by "a smooth function of finite range +-1/2", a periodic
box of length 16 and 6400 particles.

Here the density is binned on a grid of cells and smoothed with the kernel
cos^2(pi s) on |s| < 1/2 (normalised; the paper names no kernel), v and dv/dx
are evaluated on the grid and read at each particle's cell, and the equation
is stepped by Euler-Maruyama with step ``dt``.

Mean-field theory (Eqs. 18-19, psi = 0): f(rho) = rho(ln rho - 1) +
int_0^rho ln v(u) du; the uniform state is unstable where f'' < 0 and phase
separates between the common-tangent (binodal) densities; see
:mod:`unde.analytic_mips`.
"""

from __future__ import annotations

from typing import Any

import numba
import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, RunTumbleRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("particles", "length", "speed", "slowing", "saturation", "tumble", "range",
         "dt", "cells")


def speed(rho: NDArray[np.float64] | float, v0: float, lam: float, phi: float) -> Any:
    """v(rho) = v0 exp[-lambda phi arctan(rho / phi)] (lambda rho for phi = inf)."""
    if np.isinf(phi):
        return v0 * np.exp(-lam * np.asarray(rho))
    return v0 * np.exp(-lam * phi * np.arctan(np.asarray(rho) / phi))


def kernel(cells: int, length: float, half: float) -> NDArray[np.float64]:
    """The smoothing kernel cos^2(pi s / (2 half)) on |s| < half, as a periodic
    convolution filter in Fourier space (normalised to unit integral)."""
    h = length / cells
    s = (np.arange(cells) * h + length / 2) % length - length / 2
    k = np.where(np.abs(s) < half, np.cos(np.pi * s / (2 * half)) ** 2, 0.0)
    k /= k.sum()
    return np.fft.rfft(k)


@numba.njit(cache=True)
def _seed(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002  (numba's generator)


@numba.njit(cache=True)
def _bin(x: NDArray[np.float64], cells: int, length: float) -> NDArray[np.float64]:
    counts = np.zeros(cells)
    h = length / cells
    for p in x:
        counts[int(p / h) % cells] += 1.0
    return counts / h


@numba.njit(cache=True)
def _move(x: NDArray[np.float64], drift: NDArray[np.float64], spread: NDArray[np.float64],
          length: float, dt: float) -> None:
    cells = drift.size
    h = length / cells
    sq = np.sqrt(dt)
    for i in range(x.size):
        c = int(x[i] / h) % cells
        x[i] += drift[c] * dt + spread[c] * sq * np.random.standard_normal()  # noqa: NPY002
        x[i] %= length


class RunTumbleEngine(SteppedEngine):
    """Engine E12 for interacting run-and-tumble particles (see the module docstring)."""

    code = "E12"
    default_max_steps = 10 ** 8
    time_label = "Time"
    substrate_kinds = ("none",)
    needs_max_time = True

    def _values(self, params: dict[str, Any], rule: RunTumbleRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, RunTumbleRule)
        v = self._values(params, rule)
        if v["particles"] != int(v["particles"]) or v["particles"] < 1:
            raise ValueError(f"{spec.id}: the number of particles must be a positive whole "
                             "number")
        if v["cells"] != int(v["cells"]) or v["cells"] < 8:
            raise ValueError(f"{spec.id}: the grid needs at least 8 cells")
        for name in ("length", "speed", "tumble", "range", "dt", "saturation"):
            if v[name] <= 0:
                raise ValueError(f"{spec.id}: {name} must be positive")
        if v["slowing"] < 0:
            raise ValueError(f"{spec.id}: lambda must be non-negative")
        if 2 * v["range"] >= v["length"]:
            raise ValueError(f"{spec.id}: the smoothing range must be shorter than half the box")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        cells = int(v["cells"])
        return {**v, "filter": kernel(cells, v["length"], v["range"]), "start": rule.start}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("largest density", "smallest density", "density contrast")

    def _density(self, state: SteppedState) -> NDArray[np.float64]:
        c = state.compiled.data
        raw = _bin(state.data["x"], int(c["cells"]), c["length"])
        return np.fft.irfft(np.fft.rfft(raw) * c["filter"], n=int(c["cells"]))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, length = int(c["particles"]), c["length"]
        rng = generator(state.seed)
        if c["start"] == "uniform":
            x = rng.uniform(0.0, length, n)
        else:  # dense slab holding the common-tangent share at the binodal densities
            from ..analytic_mips import binodals

            lo, hi = binodals(c["speed"], c["slowing"], c["saturation"])
            mean = n / length
            share = min(1.0, max(0.0, (mean - lo) / (hi - lo)))
            n_dense = int(round(share * hi * length))
            n_dense = min(n, n_dense)
            width = share * length
            x = np.concatenate([rng.uniform(0.0, width, n_dense),
                                rng.uniform(width, length, n - n_dense)])
        _seed(int(rng.integers(2 ** 31)))
        state.data["x"] = x
        state.data["rho"] = self._density(state)

    def _row(self, state: SteppedState) -> list[float]:
        rho = state.data["rho"]
        return [float(rho.max()), float(rho.min()), float(rho.std() / rho.mean())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        rho = d["rho"]
        v = speed(rho, c["speed"], c["slowing"], c["saturation"])
        h = c["length"] / int(c["cells"])
        dv = (np.roll(v, -1) - np.roll(v, 1)) / (2 * h)
        drift = v * dv / c["tumble"]
        spread = np.sqrt(2.0 * v * v / c["tumble"])
        chunk = max(1, int(round(0.1 / c["dt"])))
        for _ in range(chunk):
            _move(d["x"], drift, spread, c["length"], c["dt"])
            d["rho"] = self._density(state)
            v = speed(d["rho"], c["speed"], c["slowing"], c["saturation"])
            dv = (np.roll(v, -1) - np.roll(v, 1)) / (2 * h)
            drift = v * dv / c["tumble"]
            spread = np.sqrt(2.0 * v * v / c["tumble"])
        state.time += chunk * c["dt"]
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        rho = state.data["rho"]
        return {"largest_density": float(rho.max()), "smallest_density": float(rho.min()),
                "contrast": float(rho.std() / rho.mean()),
                "dense_share": float(np.mean(rho > rho.mean()))}
