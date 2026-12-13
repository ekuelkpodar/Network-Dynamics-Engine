"""Verification of PM-043 Eikonal (first arrival) (fast-marching rule of engine E10).

Source: Sethian, 'A fast marching level set method for monotonically advancing
fronts', PNAS 93, 1591-1595 (1996), read as the author's manuscript.  The
arrival time T of a front with speed F solves |grad T| F = 1 (Eq. 6); on a
grid the method builds the solution of the upwind difference equation

    sum over the axes of max(T - T_a, T - T_b, 0)^2 = (h / F)^2      (Eqs. 8, 9)

by accepting the point of the narrow band with the smallest value and
recomputing its neighbours (Sec. 3.2).  Sec. 4 proves that the accepted values
never decrease and that the result satisfies the difference equation
everywhere.  The source publishes no arrival times (only timings and figures).
"""

from __future__ import annotations

from itertools import pairwise, product

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates import lattice

Floats = NDArray[np.float64]


def _neighbour_pairs(shape: tuple[int, ...], periodic: bool) -> list[list[tuple[int, ...]]]:
    """For every point (first coordinate fastest) and every axis, the numbers
    of its neighbours along that axis.  Written from the coordinates; shares
    nothing with the engine."""
    strides = [int(np.prod(shape[:d])) for d in range(len(shape))]
    out = []
    for coords in product(*(range(s) for s in reversed(shape))):
        x = coords[::-1]
        per_axis = []
        for d, side in enumerate(shape):
            near = set()
            for step in (-1, 1):
                y = x[d] + step
                if periodic:
                    y %= side
                if 0 <= y < side and y != x[d]:
                    near.add(sum(s * (y if e == d else x[e]) for e, s in enumerate(strides)))
            per_axis.append(tuple(sorted(near)))
        out.append(per_axis)
    return out


def _local_value(minima: list[float], cost: float) -> float:
    """The T above min(minima) with sum max(T - a, 0)^2 = cost^2, by bisection
    (the left side grows with T), not by the formula for the quadratic."""
    lo, hi = min(minima), min(minima) + cost
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if sum(max(mid - a, 0.0) ** 2 for a in minima) < cost * cost:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _sweep_solution(shape: tuple[int, ...], periodic: bool, cost: Floats, front: list[int]) -> Floats:
    """Solve the difference equation by repeated sweeps over all points until
    nothing changes (the iterative approach the source contrasts its method
    with, Sec. 3.1)."""
    near = _neighbour_pairs(shape, periodic)
    n = len(near)
    times = np.full(n, np.inf)
    times[front] = 0.0
    fixed = set(front)
    for _ in range(10 * n):
        change = 0.0
        for order in (range(n), range(n - 1, -1, -1)):
            for i in order:
                if i in fixed:
                    continue
                minima = [min(times[j] for j in axis) for axis in near[i] if axis]
                minima = [a for a in minima if np.isfinite(a)]
                if not minima:
                    continue
                value = _local_value(minima, float(cost[i]))
                if value < times[i]:
                    change = max(change, times[i] - value if np.isfinite(times[i]) else np.inf)
                    times[i] = value
        if change < 1e-14:
            return times
    raise AssertionError("the sweeps did not converge")


def test_flat_front_arrives_row_by_row() -> None:
    """The same speed everywhere and a flat front: T = row * h / F exactly
    (only the difference along the last axis is not zero)."""
    for shape in ((7, 9), (4, 5, 6)):
        run = simulate("PM-043", lattice(list(shape), periodic=False), speed=2.0, spacing=0.5)
        rows = np.arange(int(np.prod(shape))) // int(np.prod(shape[:-1]))
        assert run.stop_reason == "absorbed"
        assert np.allclose(run.node["arrival_time"], rows * 0.25, atol=1e-13)
        assert run.scalars["largest_arrival_time"] == pytest.approx(
            analytic.eikonal_flat_front_time(shape[-1] - 1, 0.5, 2.0))
        # on a lattice that wraps around the front also leaves the first row backwards
        wrapped = simulate("PM-043", lattice(list(shape), periodic=True), speed=2.0, spacing=0.5)
        assert np.allclose(wrapped.node["arrival_time"], np.minimum(rows, shape[-1] - rows) * 0.25, atol=1e-13)


def test_second_row_starts_at_spacing_over_speed() -> None:
    """The source's initialisation: T = 0 on the first row (alive), T = dy / F
    on the second (narrow band), infinite beyond (far away)."""
    shape = (6, 5)
    speed = np.random.default_rng(1).uniform(0.5, 2.0, 30)
    spec = models.get("PM-043")
    engine = engine_for("E10", spec.rule)
    compiled = engine.compile(spec, lattice(list(shape), periodic=False),
                              spec.resolve_params({"speed": speed, "spacing": 0.3}))
    begun = engine.initialise(compiled, InitSpec(), 0)  # before any point is accepted
    node = engine.node(begun)
    state, trial = node["final_state"], node["trial_time"]
    assert np.all(state[:6] == 2) and np.all(state[6:12] == 1) and np.all(state[12:] == 0)
    assert np.allclose(trial[6:12], 0.3 / speed[6:12], rtol=1e-14)
    assert np.all(node["arrival_time"][:6] == 0) and np.all(np.isnan(node["arrival_time"][6:]))
    run = simulate("PM-043", lattice(list(shape), periodic=False), speed=speed, spacing=0.3, max_steps=1)
    assert list(run.scalars["states"]) == ["far away", "narrow band", "alive"]
    assert [run.series[k][0] for k in run.scalars["states"]] == [18, 6, 6]
    # the first point accepted is the one of the second row with the largest speed
    first = int(np.flatnonzero(run.node["acceptance_order"] == 1)[0])
    assert first == 6 + int(np.argmax(speed[6:12])) and run.t[-1] == pytest.approx(0.3 / speed[first])


@pytest.mark.parametrize(("name", "shape", "periodic", "sources"), [
    ("square-open", (11, 9), False, None), ("square-periodic", (10, 8), True, [3, 57]),
    ("cube-open", (5, 4, 6), False, [0, 77]), ("cube-periodic", (5, 6, 4), True, None)],
    ids=["square-open", "square-periodic", "cube-open", "cube-periodic"])
def test_matches_an_independent_solver_of_the_difference_equation(
        name: str, shape: tuple[int, ...], periodic: bool, sources: list[int] | None) -> None:
    n = int(np.prod(shape))
    speed = np.random.default_rng(len(name)).uniform(0.4, 2.5, n)
    spacing = 0.7
    g = lattice(list(shape), periodic=periodic)
    if sources is None:
        run = simulate("PM-043", g, speed=speed, spacing=spacing)
        front = list(range(int(np.prod(shape[:-1]))))
    else:
        run = simulate("PM-043", g, speed=speed, spacing=spacing, variant="sources", initial=sources)
        front = sources
    assert run.stop_reason == "absorbed" and run.scalars["n_alive"] == n
    reference = _sweep_solution(shape, periodic, spacing / speed, front)
    assert np.allclose(run.node["arrival_time"], reference, rtol=1e-10, atol=1e-12)


def test_difference_equation_holds_at_every_point() -> None:
    """Sec. 4 of the source: the method 'produces a solution which everywhere
    satisfies the discrete version of our equation' (Eq. 9)."""
    for shape, periodic in (((60, 45), False), ((40, 50), True), ((14, 12, 13), False)):
        n = int(np.prod(shape))
        speed = np.exp(np.random.default_rng(5).normal(0.0, 0.8, n))  # speeds over more than a decade
        run = simulate("PM-043", lattice(list(shape), periodic=periodic), speed=speed, spacing=0.2)
        residual = analytic.eikonal_upwind_residual(shape, run.node["arrival_time"], speed, 0.2, periodic)
        front = np.arange(n) < int(np.prod(shape[:-1]))
        assert np.all(residual[front] == -1.0)
        assert np.abs(residual[~front]).max() < 1e-9
        # the residual notices a wrong value: shift one arrival time by a thousandth
        wrong = run.node["arrival_time"].copy()
        wrong[n // 2] *= 1.001
        assert np.abs(analytic.eikonal_upwind_residual(shape, wrong, speed, 0.2, periodic)[~front]).max() > 1e-4


def test_points_are_accepted_in_the_order_of_their_arrival_times() -> None:
    """Sec. 4: a recomputed value is never below the value just accepted, so
    the accepted values never decrease and none is revised later."""
    shape = (30, 25)
    n = 750
    speed = np.random.default_rng(2).uniform(0.2, 3.0, n)
    g = lattice(list(shape), periodic=False)
    full = simulate("PM-043", g, speed=speed, variant="sources", initial=[0, 400, 749])
    assert np.all(np.diff(full.t) >= 0) and full.t.size == n - 3 + 1
    order = full.node["acceptance_order"]
    by_order = np.argsort(order, kind="stable")
    assert np.all(np.diff(full.node["arrival_time"][by_order]) >= 0)
    assert np.array_equal(full.series["alive"], 3 + np.arange(n - 2))
    # stopped early, the alive points already have their final values
    for steps in (1, 50, 400):
        part = simulate("PM-043", g, speed=speed, variant="sources", initial=[0, 400, 749], max_steps=steps)
        alive = part.node["final_state"] == 2
        assert part.stop_reason == "step-limit" and int(alive.sum()) == steps + 3
        assert np.array_equal(part.node["arrival_time"][alive], full.node["arrival_time"][alive])
        band = part.node["final_state"] == 1
        assert np.all(part.node["trial_time"][band] >= full.node["arrival_time"][band])
        assert part.node["trial_time"][band].min() >= part.node["arrival_time"][alive].max()


def test_point_front_converges_to_the_distance() -> None:
    """With F = 1 the Eikonal equation (Eq. 6) gives T = distance from the
    start.  The first-order upwind scheme overestimates it and stays below the
    distance along the grid lines; the error shrinks as the grid is refined."""
    errors = []
    for side in (21, 41, 81, 161):
        h = 1.0 / (side - 1)
        centre = (side * side) // 2
        run = simulate("PM-043", lattice([side, side], periodic=False), spacing=h, variant="sources",
                       initial=[centre])
        y, x = np.divmod(np.arange(side * side), side)
        dx, dy = (x - side // 2) * h, (y - side // 2) * h
        straight, along = np.hypot(dx, dy), np.abs(dx) + np.abs(dy)
        t = run.node["arrival_time"]
        assert np.all(t >= straight - 1e-12) and np.all(t <= along + 1e-12)
        on_axis = (dx == 0) | (dy == 0)
        assert np.allclose(t[on_axis], straight[on_axis], atol=1e-12)  # exact along the grid lines
        errors.append(float(np.abs(t - straight).max()))
    assert all(b < 0.75 * a for a, b in pairwise(errors))
    assert errors[-1] < 0.02


def test_time_limit_stops_the_front_and_the_run_can_go_on() -> None:
    shape = (20, 20)
    speed = np.random.default_rng(4).uniform(0.5, 2.0, 400)
    g = lattice(list(shape), periodic=True)
    full = simulate("PM-043", g, speed=speed)
    limit = 0.6 * full.scalars["largest_arrival_time"]
    part = simulate("PM-043", g, speed=speed, max_time=limit)
    assert part.stop_reason == "time-limit"
    assert np.array_equal(part.node["final_state"] == 2, full.node["arrival_time"] <= limit)
    assert part.t[-1] <= limit < part.node["trial_time"][part.node["final_state"] == 1].min()
    # the same through the engine, continued without the limit
    spec = models.get("PM-043")
    engine = engine_for("E10", spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params({"speed": speed}))
    state = engine.initialise(compiled, InitSpec(), 0)
    assert engine.advance(state, StopSpec(max_time=limit)) == "time-limit"
    assert engine.advance(state, StopSpec()) == "absorbed"
    assert np.array_equal(engine.node(state)["arrival_time"], full.node["arrival_time"])
