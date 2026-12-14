"""Engine E5, the ``log-gaussian-cox`` rule kind
(:class:`~unde.spec.LogGaussianCoxRule`): a pattern of points in the unit
square whose intensity is the exponential of a Gaussian random field.

The model and its simulation are those of Moller, Syversveen and
Waagepetersen 1998, Eq. (1) and Sec. 6:

* the square is cut into M x M cells and the Gaussian field Y is
  represented by its values at the centres of the cells;
* the field is drawn with the two-dimensional discrete Fourier transform
  (their Sec. 6.1): the grid is extended to 2 (M - 1) points per side and
  wrapped on a torus, on which the covariance matrix is block circulant, so
  that its eigenvalues are the Fourier transform of its first row and a
  field with that covariance is the transform of independent normal numbers
  scaled by the square roots of the eigenvalues.  Distances between cells of
  the original grid are the same on the torus, so the part of the field on
  the original grid has exactly the wanted covariance;
* if an eigenvalue is negative the method does not apply; as the source
  advises, a larger extension is then tried (the side is doubled, up to
  ``extension_limit`` points), and if none works the model cannot be
  simulated with these parameters;
* given the field, every cell receives a Poisson number of points with mean
  exp(Y) / M^2, placed uniformly in the cell.

The pattern has no time.  So that a run can be watched, the square is swept
from left to right: one step of the engine reveals one column of cells, and
the "time" of the run is the position of the sweep, from 0 to 1.

A run ends with "size-limit", without drawing any point, if the field
drawn would give more than ``point_limit`` points on average.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_points2 import lgcp_correlation
from ..run.config import InitSpec, StopSpec
from ..spec import LogGaussianCoxRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: an eigenvalue below minus this share of the largest counts as negative; above, as rounding
EIGENVALUE_TOLERANCE = 1e-9


def torus_eigenvalues(correlation: str, scale: float, grid: int, side: int) -> NDArray[np.float64]:
    """Eigenvalues of the correlation matrix of the grid of ``grid`` cells
    per unit length extended to ``side`` points per side and wrapped on a
    torus (Moller et al. 1998, Eq. 15): the discrete Fourier transform of the
    correlations between one point and all others."""
    k = np.arange(side)
    d = np.minimum(k, side - k) / float(grid)
    r = np.asarray(lgcp_correlation(correlation, np.hypot(d[:, None], d[None, :]), scale), np.float64)
    return np.asarray(np.fft.fft2(r).real, np.float64)


class LogGaussianCoxEngine(SteppedEngine):
    """Engine E5 for the log Gaussian Cox process (see the module docstring)."""

    code = "E5"
    default_max_steps = 100_000
    time_label = "Position"
    substrate_kinds = ("none",)
    #: largest number of cells per side
    grid_limit = 257
    #: largest side of the extended grid that is tried
    extension_limit = 2048
    #: a run ends with "size-limit" rather than draw more points than this on average
    point_limit = 2_000_000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, LogGaussianCoxRule)
        if float(params[rule.variance]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.variance} must not be negative")
        if not float(params[rule.scale]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.scale} must be greater than 0")
        m = float(params[rule.grid])
        if m != int(m) or not 2 <= m <= self.grid_limit:
            raise ValueError(f"{spec.id}: {rule.grid} must be a whole number from 2 to {self.grid_limit}")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, LogGaussianCoxRule)
        m = int(params[rule.grid])
        name, scale = str(params[rule.correlation]), float(params[rule.scale])
        side = 2 * (m - 1)
        while True:
            eig = torus_eigenvalues(name, scale, m, side)
            if float(eig.min()) >= -EIGENVALUE_TOLERANCE * float(eig.max()):
                break
            if 2 * side > self.extension_limit:
                raise ValueError(
                    f"{spec.id}: the {name} correlation function with {rule.scale} = {scale:g} cannot be "
                    f"simulated on a grid of {m} cells per side by the source's method (the covariance "
                    f"matrix on the extended grid has negative eigenvalues up to an extension of {side} "
                    "points per side); use a shorter scale or another correlation function")
            side *= 2
        return {"m": m, "side": side, "mean": float(params[rule.mean]),
                "sd": float(params[rule.variance]) ** 0.5,
                "root": np.sqrt(np.clip(eig, 0.0, None)) / side}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("points", "expected points", "intensity")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        m, side = c["m"], c["side"]
        noise = rng.standard_normal((side, side)) + 1j * rng.standard_normal((side, side))
        unit = np.fft.fft2(c["root"] * noise).real[:m, :m]  # mean 0, variance 1, the wanted correlations
        field = c["mean"] + c["sd"] * unit
        with np.errstate(over="ignore"):
            cell_mean = np.exp(field) / float(m * m)  # expected points per cell; [i, j]: column i, row j
        state.data.update(rng=rng, field=field, cell_mean=cell_mean, column=0, n=0, swept=0.0,
                          x=[], y=[], largest_cell=0)

    def _row(self, state: SteppedState) -> list[float]:
        c, d = state.compiled.data, state.data
        m = c["m"]
        at = min(d["column"], m - 1)  # the column at the sweep
        return [float(d["n"]), float(d["swept"]), float(d["cell_mean"][at].mean()) * m * m]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        m, i = c["m"], d["column"]
        if i == 0 and not float(d["cell_mean"].sum()) <= self.point_limit:
            return "size-limit"
        rng: np.random.Generator = d["rng"]
        mean = d["cell_mean"][i]
        counts = rng.poisson(mean)
        k = int(counts.sum())
        if k:
            rows = np.repeat(np.arange(m), counts)
            d["x"].append((i + rng.random(k)) / m)
            d["y"].append((rows + rng.random(k)) / m)
            d["largest_cell"] = max(d["largest_cell"], int(counts.max()))
        d["n"] += k
        d["swept"] += float(mean.sum())
        d["column"] = i + 1
        state.time = (i + 1) / m
        return "absorbed" if i + 1 == m else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        m = c["m"]
        field = d["field"]
        expected = float(d["cell_mean"].sum())
        return {"n_points": int(d["n"]), "expected_points": expected if np.isfinite(expected) else float("nan"),
                # exp(700) is near the largest number that can be represented
                "max_intensity": float(np.exp(min(float(field.max()), 700.0))),
                "min_intensity": float(np.exp(min(float(field.min()), 700.0))),
                "field_mean": float(field.mean()), "field_variance": float(field.var()),
                "largest_cell_count": int(d["largest_cell"]), "columns_swept": int(d["column"]),
                "extended_grid": int(c["side"]), "cells": int(m * m)}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        empty = np.empty(0, np.float64)
        return {"x": np.concatenate(d["x"]) if d["x"] else empty,
                "y": np.concatenate(d["y"]) if d["y"] else empty}

    def live_chunk(self, state: SteppedState, n_frames: int) -> int:
        return max(1, int(state.compiled.data["m"]) // n_frames)
