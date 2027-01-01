"""C6 network decisions: small constrained routes with an exhaustive oracle.

A route problem: visit every required stop once, starting and ending at a depot, on a graph
with travel times; stops may have time windows and the vehicle a capacity. :func:`exhaustive`
enumerates every ordering and returns the best *feasible* one, or ``None`` with the reasons
when none is feasible. :func:`nearest_neighbour` is a cheap heuristic; :func:`check` tests
any proposed route against every constraint separately, so an infeasible answer is rejected
with a named violation instead of being reported with an objective value.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import shortest_path

from ..substrates.static import StaticGraph

MAX_EXHAUSTIVE = 9


@dataclass(frozen=True)
class RouteProblem:
    graph: StaticGraph            # weighted by travel time
    depot: int
    stops: tuple[int, ...]
    demand: Mapping[int, float] = field(default_factory=dict)
    capacity: float = math.inf
    windows: Mapping[int, tuple[float, float]] = field(default_factory=dict)  # earliest, latest arrival
    service_time: float = 0.0

    def distances(self) -> np.ndarray:
        return shortest_path(self.graph.to_scipy(), directed=self.graph.directed)


@dataclass
class RouteCheck:
    feasible: bool
    cost: float
    violations: list[str]
    arrival: dict[int, float]


def check(p: RouteProblem, order: Sequence[int], dist: np.ndarray | None = None) -> RouteCheck:
    dist = p.distances() if dist is None else dist
    v: list[str] = []
    if sorted(order) != sorted(p.stops):
        v.append("route does not visit every required stop exactly once")
    load = sum(p.demand.get(s, 0.0) for s in order)
    if load > p.capacity + 1e-12:
        v.append(f"capacity: load {load:g} exceeds {p.capacity:g}")
    t, here = 0.0, p.depot
    arr: dict[int, float] = {}
    for s in order:
        leg = dist[here, s]
        if not np.isfinite(leg):
            v.append(f"unreachable: no path {here}->{s}")
            return RouteCheck(False, math.inf, v, arr)
        t += leg
        lo, hi = p.windows.get(s, (-math.inf, math.inf))
        t = max(t, lo)
        if t > hi + 1e-12:
            v.append(f"time window: stop {s} reached at {t:g} > {hi:g}")
        arr[s] = t
        t += p.service_time
        here = s
    back = dist[here, p.depot]
    if not np.isfinite(back):
        v.append(f"unreachable: no path {here}->{p.depot}")
    t += back
    return RouteCheck(not v, t if not v else math.inf, v, arr)


def exhaustive(p: RouteProblem) -> tuple[tuple[int, ...] | None, RouteCheck | None, dict[str, int]]:
    if len(p.stops) > MAX_EXHAUSTIVE:
        raise ValueError(f"exhaustive search is limited to {MAX_EXHAUSTIVE} stops")
    dist = p.distances()
    best: tuple[tuple[int, ...] | None, RouteCheck | None] = (None, None)
    reasons: dict[str, int] = {}
    for perm in itertools.permutations(p.stops):
        c = check(p, perm, dist)
        if not c.feasible:
            for x in c.violations:
                key = x.split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
            continue
        if best[1] is None or c.cost < best[1].cost - 1e-12:
            best = (perm, c)
    return best[0], best[1], reasons


def nearest_neighbour(p: RouteProblem) -> tuple[int, ...]:
    dist = p.distances()
    left, here, out = set(p.stops), p.depot, []
    while left:
        nxt = min(sorted(left), key=lambda s: dist[here, s])
        out.append(nxt)
        left.remove(nxt)
        here = nxt
    return tuple(out)
