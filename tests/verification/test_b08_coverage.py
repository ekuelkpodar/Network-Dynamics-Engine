"""Verification of PM-464, coverage control for mobile sensing networks
(Cortes, Martinez, Karatas and Bullo, IEEE Trans. Robotics and Automation
20, 2004)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_coverage import (
    coverage_assign,
    coverage_cells,
    coverage_centroids,
    coverage_cost,
    coverage_split,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-464")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(variant: str | None = None, seed: int = 3, steps: int = 60, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=seed, max_steps=steps, variant=variant)


def _world(cells: int = 60) -> tuple[Any, Any]:
    return coverage_cells(cells, 1.0, 5.0, (0.0, 0.0))


def _sensors(n: int, seed: int = 1) -> Any:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size=(n, 2))


def test_parallel_axis_theorem() -> None:
    # Eq. 4: J_{V,p} = J_{V,C} + M_V ||p - C||^2, and so H(P, W) = H_V1 + H_V2.
    q, mass = _world()
    for n, seed in ((1, 0), (5, 1), (12, 2)):
        p = _sensors(n, seed)
        owner = coverage_assign(p, q)
        m, c = coverage_centroids(p, q, mass, owner)
        for i in range(n):
            here = owner == i
            j_p = float(np.sum(mass[here] * ((q[here] - p[i]) ** 2).sum(axis=1)))
            j_c = float(np.sum(mass[here] * ((q[here] - c[i]) ** 2).sum(axis=1)))
            assert abs(j_p - (j_c + m[i] * float(((p[i] - c[i]) ** 2).sum()))) < 1e-12
        h1, h2 = coverage_split(p, q, mass, owner)
        assert abs(h1 + h2 - coverage_cost(p, q, mass, owner)) < 1e-12
        assert h2 > 0  # random sensors are not at their centroids


def test_voronoi_partition_is_the_best_one() -> None:
    # Eq. 7: at fixed P, H(P, V(P)) <= H(P, W) for every other partition, strictly if W differs.
    q, mass = _world()
    p = _sensors(6)
    best = coverage_cost(p, q, mass, coverage_assign(p, q))
    rng = np.random.default_rng(7)
    for _ in range(20):
        other = rng.integers(0, 6, size=len(q))
        assert coverage_cost(p, q, mass, other) > best
    swapped = coverage_assign(p, q).copy()
    swapped[0] = (swapped[0] + 1) % 6  # one cell moved to another sensor
    assert coverage_cost(p, q, mass, swapped) >= best


def test_gradient_of_the_cost() -> None:
    # Eq. 3 with f = ||.||^2: dH_V/dp_i = 2 M_{V_i} (p_i - C_{V_i}).
    q, mass = _world(120)
    p = _sensors(5, seed=4)
    owner = coverage_assign(p, q)
    m, c = coverage_centroids(p, q, mass, owner)

    def cost(x: Any) -> float:
        return coverage_cost(x, q, mass, coverage_assign(x, q))

    h = 1e-5
    for i in range(5):
        for k in (0, 1):
            up, dn = p.copy(), p.copy()
            up[i, k] += h
            dn[i, k] -= h
            num = (cost(up) - cost(dn)) / (2 * h)
            assert abs(num - 2 * m[i] * (p[i, k] - c[i, k])) < 2e-5 * max(1.0, abs(num))
    # H(C_W, W) <= H(P, W), strictly when P is not the set of centroids (the step after Eq. 8)
    assert coverage_cost(c, q, mass, owner) < coverage_cost(p, q, mass, owner)


def test_continuous_time_lloyd_descent() -> None:
    # Proposition III.1: under Eq. 6 the cost never rises and the sensors reach a centroidal
    # Voronoi configuration; over one step the fall is about 2 k_prop H_V2 dt.
    r = _run(steps=80)
    h = np.asarray(r.series["cost H_V"])
    h2 = np.asarray(r.series["H_V2 (distance to the centroids)"])
    assert np.all(np.diff(h) <= 1e-12)
    assert h[-1] < 0.45 * h[0]
    assert r.scalars["centroidal"]
    assert h2[-1] < 1e-3 * h2[0]
    # dH_V/dt = -2 k_prop H_V2 at the start, where the step is short against the motion
    slow = _run(steps=1, dt=0.02)
    hh = np.asarray(slow.series["cost H_V"])
    want = -2 * 1.0 * slow.series["H_V2 (distance to the centroids)"][0] * 0.02
    assert abs((hh[1] - hh[0]) - want) < 0.1 * abs(want)


def test_discrete_time_lloyd_descent() -> None:
    # Proposition III.3 and properties (a)-(b) of Section III-B: each step moves every sensor no
    # further from its centroid, at least one strictly, and the cost falls to a centroidal point.
    for move in (0.4, 1.0):
        r = _run("lloyd", steps=40, move=move)
        h = np.asarray(r.series["cost H_V"])
        far = np.asarray(r.series["largest distance to a centroid"])
        assert np.all(np.diff(h) <= 1e-12)
        assert r.scalars["centroidal"]
        assert far[5] < far[0]
    quick = _run("lloyd", steps=12, move=1.0).scalars["cost"]
    slow = _run("lloyd", steps=12, move=0.3).scalars["cost"]
    assert quick <= slow  # the full Lloyd jump is the fastest member of the family


def test_sensors_gather_where_the_density_is() -> None:
    # Fig. 2: with a Gaussian density the sensors crowd towards its centre.
    r = _run(steps=80, sharp=12.0, cx=0.4, cy=-0.3)
    x, y = r.events["x"], r.events["y"]
    centre = np.array([0.4, -0.3])
    d_end = np.linalg.norm(np.column_stack((x, y)) - centre, axis=1)
    one = _run(steps=1, sharp=12.0, cx=0.4, cy=-0.3)  # the uniform start, one step in
    d_start = np.linalg.norm(np.column_stack((one.events["x"], one.events["y"])) - centre, axis=1)
    assert float(np.mean(d_end)) < 0.6 * float(np.mean(d_start))
    # a flat density spreads them out instead: the mean distance to the middle is larger
    flat = _run(steps=80, sharp=0.0)
    d_flat = np.linalg.norm(np.column_stack((flat.events["x"], flat.events["y"])), axis=1)
    tight = _run(steps=80, sharp=12.0)
    d_tight = np.linalg.norm(np.column_stack((tight.events["x"], tight.events["y"])), axis=1)
    assert float(np.mean(d_tight)) < float(np.mean(d_flat))
    # no two sensors end up on the same spot
    pts = np.column_stack((tight.events["x"], tight.events["y"]))
    assert min(float(np.linalg.norm(a - b)) for a, b in itertools.combinations(pts, 2)) > 1e-3
