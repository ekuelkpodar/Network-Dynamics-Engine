"""A4 spatial coverage: discrete Lloyd iterations against the PM-464 centroid objective.

PM-464 (Cortes et al. 2004) is continuous-time gradient descent on the coverage cost
H(P) = sum_i int_{V_i} ||q - p_i||^2 dphi. This module reuses its cell discretisation and
cost functions (:mod:`unde.analytic_coverage`) and adds:

* :func:`lloyd` - the *discrete* Lloyd map p <- C(V(p)), from the same sites;
* :func:`continuous` - explicit Euler on dp/dt = -k (p - C(V(p))), the PM-464 flow;
* :func:`coverage_fraction` - the share of density mass within ``radius`` of its nearest
  site. It is a *separate* quantity from the cost: a configuration can lower H while
  leaving mass uncovered, so both are reported and never combined.

The region is the unit square [0, 1]^2 with uniform density unless ``mass`` is given.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..analytic_coverage import coverage_assign, coverage_centroids, coverage_cost
from .result import ToolResult, rng, timed

Arr = NDArray[np.float64]


def unit_square_cells(cells: int = 101) -> tuple[Arr, Arr]:
    """Cell-centre points of [0, 1]^2 and their (uniform) masses, total mass 1."""
    if cells < 2:
        raise ValueError("cells must be >= 2")
    g = (np.arange(cells) + 0.5) / cells
    x, y = np.meshgrid(g, g, indexing="ij")
    q = np.column_stack((x.ravel(), y.ravel()))
    return q, np.full(len(q), 1.0 / len(q))


def _check_sites(p: Arr) -> Arr:
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 1:
        raise ValueError("sites must be an (n, 2) array with n >= 1")
    if np.any(~np.isfinite(p)):
        raise ValueError("sites must be finite")
    return p


def coverage_fraction(p: Arr, q: Arr, mass: Arr, radius: float) -> float:
    """Share of the mass whose nearest site is within ``radius``."""
    d2 = ((q[:, None, :] - p[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    return float(mass[d2 <= radius ** 2].sum() / mass.sum())


def lloyd(p0: Arr, q: Arr, mass: Arr, *, max_iter: int = 200, tol: float = 1e-10) -> tuple[Arr, list[float], str]:
    """Discrete Lloyd iterations. Returns final sites, the cost after each iteration and the
    termination reason (``converged`` when no site moves more than ``tol``)."""
    p = _check_sites(p0).copy()
    costs = [coverage_cost(p, q, mass, coverage_assign(p, q))]
    for _ in range(max_iter):
        _, c = coverage_centroids(p, q, mass, coverage_assign(p, q))
        step = float(np.max(np.abs(c - p)))
        p = c
        costs.append(coverage_cost(p, q, mass, coverage_assign(p, q)))
        if step <= tol:
            return p, costs, "converged"
    return p, costs, "step-limit"


def continuous(p0: Arr, q: Arr, mass: Arr, *, gain: float = 1.0, dt: float = 0.1, t_end: float = 30.0
               ) -> tuple[Arr, list[float]]:
    """Explicit Euler on the PM-464 flow dp/dt = -gain (p - C). ``gain * dt = 1`` is Lloyd."""
    if not 0 < gain * dt <= 1:
        raise ValueError("need 0 < gain*dt <= 1 for a stable Euler step")
    p = _check_sites(p0).copy()
    costs = []
    for _ in range(round(t_end / dt)):
        owner = coverage_assign(p, q)
        costs.append(coverage_cost(p, q, mass, owner))
        _, c = coverage_centroids(p, q, mass, owner)
        p = p - gain * dt * (p - c)
    costs.append(coverage_cost(p, q, mass, coverage_assign(p, q)))
    return p, costs


def compare(n_sites: int = 5, *, seed: int = 0, cells: int = 61, radius: float = 0.25,
            dt: float = 0.1) -> ToolResult:
    """Discrete Lloyd against the continuous flow from identical random sites."""
    with timed() as elapsed:
        q, m = unit_square_cells(cells)
        p0 = rng(seed, 464).uniform(0, 1, size=(n_sites, 2))
        pl, cl, term = lloyd(p0, q, m)
        pc, cc = continuous(p0, q, m, dt=dt)
    mono = bool(np.all(np.diff(cl) <= 1e-12))
    return ToolResult(
        method="lloyd-vs-continuous", seed=seed,
        parameters={"n_sites": n_sites, "cells": cells, "radius": radius},
        solver={"lloyd_tol": 1e-10, "euler_dt": dt, "gain": 1.0},
        units={"length": "unit square side", "cost": "mass x length^2"},
        values={"lloyd_sites": pl, "continuous_sites": pc, "lloyd_cost": cl[-1], "continuous_cost": cc[-1],
                "lloyd_coverage": coverage_fraction(pl, q, m, radius),
                "continuous_coverage": coverage_fraction(pc, q, m, radius),
                "lloyd_iterations": len(cl) - 1, "lloyd_cost_monotone": mono},
        errors={"cost_gap": abs(cl[-1] - cc[-1])}, termination=term, runtime_s=elapsed())
