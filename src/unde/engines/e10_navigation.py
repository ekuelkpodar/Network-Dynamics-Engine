"""Engine E10, greedy navigation: a message forwarded on a square lattice
whose nodes also have random long-range contacts.

Executes :class:`~unde.spec.GreedyNavigationRule`.  The graph is a
two-dimensional lattice made by ``unde.substrates.lattice`` (periodic or
not); its links are the short-range connections.  Every node u has, in
addition, ``contacts`` long-range contacts of its own, each drawn
independently: node v != u with probability proportional to r^-a, r being the
lattice distance between u and v (:func:`lattice_distance`).

One step (:func:`forward`): the holder passes the message across the
connection, lattice link or own long-range contact, whose far end is closest
to the target in lattice distance; several equally close ones are equally
likely.  Since a lattice link always leads one step closer, the distance to
the target falls at every step and no node holds the message twice.  The
contacts of a node are therefore drawn when the message reaches it
(:func:`draw_contact`): this is the same, run by run, as drawing the contacts
of all nodes beforehand, and it lets :func:`delivery` run on lattices far too
large to store.

Drawing a contact.  Along one axis of side s the offsets of absolute size k
number m(k): on a periodic lattice 1 for k = 0, 2 for 0 < k < s/2 and 1 for
k = s/2 (s even); on an open lattice 1 for k = 0 and 2 for 0 < k < s
(:func:`axis_counts`).  The offsets at distance r number
c(r) = sum_k m0(k) m1(r - k).  A distance r is drawn with probability
proportional to c(r) r^-a (:func:`radial_cdf`), then the split of r between
the two axes in proportion to m0(k) m1(r - k), then the signs.  On an open
lattice an offset that leaves the lattice is discarded and the draw repeated,
which leaves exactly the nodes of the lattice with probabilities
proportional to r^-a.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GreedyNavigationRule, ModelSpec
from .base import Compiled, check_nodes
from .e10_marching import lattice_neighbours
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

#: node states shown during a run
STATES = ("not reached", "passed the message on", "holds the message", "target")


def axis_counts(side: int, periodic: bool) -> Ints:
    """m[k]: the number of offsets of absolute size k along an axis of ``side``
    points (see the module docstring)."""
    if side < 2:
        raise ValueError("a side of the lattice needs at least 2 points")
    if periodic:
        m = np.full(side // 2 + 1, 2, np.int64)
        if side % 2 == 0:
            m[-1] = 1
    else:
        m = np.full(side, 2, np.int64)
    m[0] = 1
    return m


def radial_cdf(shape: tuple[int, int], periodic: bool, exponent: float) -> Floats:
    """cdf[r]: the probability that the offset of a contact has lattice size at
    most r, when every offset of size r >= 1 has weight r^-exponent (before
    offsets that leave an open lattice are discarded)."""
    count = np.convolve(axis_counts(shape[0], periodic), axis_counts(shape[1], periodic)).astype(np.float64)
    weight = np.zeros(count.size)
    r = np.arange(1, count.size, dtype=np.float64)
    weight[1:] = count[1:] * r ** (-float(exponent))
    total = float(weight.sum())
    if not total > 0.0 or not np.isfinite(total):
        raise ValueError("the weights r^-exponent of the long-range contacts cannot be normalised")
    cdf: Floats = np.cumsum(weight) / total
    cdf[-1] = 1.0
    return cdf


@njit(cache=True)
def lattice_distance(u, v, s0, s1, periodic):  # type: ignore[no-untyped-def]
    """Number of lattice steps between nodes u and v (node i is the point
    (i mod s0, i div s0)); the shorter way round on a periodic lattice."""
    dx = abs(u % s0 - v % s0)
    dy = abs(u // s0 - v // s0)
    if periodic:
        if s0 - dx < dx:
            dx = s0 - dx
        if s1 - dy < dy:
            dy = s1 - dy
    return dx + dy


@njit(cache=True)
def draw_contact(u, s0, s1, periodic, cdf, m0, m1, rng):  # type: ignore[no-untyped-def]
    """One long-range contact of node u: node v != u with probability
    proportional to (lattice distance)^-exponent."""
    x = u % s0
    y = u // s0
    k0 = m0.shape[0] - 1
    k1 = m1.shape[0] - 1
    while True:
        r = int(np.searchsorted(cdf, uniform(rng), side="right"))
        if r < 1:
            r = 1
        if r > k0 + k1:
            r = k0 + k1
        lo = max(0, r - k1)
        hi = min(r, k0)
        while True:
            k = lo + randint(rng, hi - lo + 1)
            if uniform(rng) * 4.0 < m0[k] * m1[r - k]:
                break
        dx = k
        if m0[k] == 2 and randint(rng, 2) == 1:
            dx = -k
        dy = r - k
        if m1[r - k] == 2 and randint(rng, 2) == 1:
            dy = -dy
        nx = x + dx
        ny = y + dy
        if periodic:
            return (nx % s0) + s0 * (ny % s1)
        if 0 <= nx < s0 and 0 <= ny < s1:
            return nx + s0 * ny


@njit(cache=True)
def forward(u, target, s0, s1, periodic, q, cdf, m0, m1, rng, contacts):  # type: ignore[no-untyped-def]
    """Pass the message on from u.  Draws the q long-range contacts of u into
    ``contacts`` and returns (next holder, 1 if a long-range contact was used
    else 0): the connection whose far end is closest to the target, picked
    uniformly among several equally close ones."""
    x = u % s0
    y = u // s0
    best = s0 + s1 + 1
    ties = 0
    choice = u
    used_long = 0
    for axis in range(2):
        side = s0 if axis == 0 else s1
        here = x if axis == 0 else y
        stride = 1 if axis == 0 else s0
        for direction in range(2):
            if direction == 0:
                if here < side - 1:
                    v = u + stride
                elif periodic:
                    v = u - (side - 1) * stride
                else:
                    continue
            else:
                if periodic and side == 2:
                    continue  # the two points of a side of length 2 share one link
                if here > 0:
                    v = u - stride
                elif periodic:
                    v = u + (side - 1) * stride
                else:
                    continue
            d = lattice_distance(v, target, s0, s1, periodic)
            if d < best:
                best = d
                ties = 1
                choice = v
            elif d == best:
                ties += 1
                if randint(rng, ties) == 0:
                    choice = v
    for j in range(q):
        v = draw_contact(u, s0, s1, periodic, cdf, m0, m1, rng)
        contacts[j] = v
        d = lattice_distance(v, target, s0, s1, periodic)
        if d < best:
            best = d
            ties = 1
            choice = v
            used_long = 1
        elif d == best:
            ties += 1
            if randint(rng, ties) == 0:
                choice = v
                used_long = 1
    return choice, used_long


@njit(cache=True)
def delivery(source, target, s0, s1, periodic, q, cdf, m0, m1, rng):  # type: ignore[no-untyped-def]
    """Forward a message from ``source`` until it is at ``target``.  Returns
    (number of steps, number of them across a long-range contact)."""
    contacts = np.empty(max(q, 1), np.int64)
    u = source
    steps = 0
    long_steps = 0
    while u != target:
        u, used = forward(u, target, s0, s1, periodic, q, cdf, m0, m1, rng, contacts)
        steps += 1
        long_steps += used
    return steps, long_steps


@njit(cache=True)
def _delivery_times(seeds, s0, s1, periodic, q, cdf, m0, m1):  # type: ignore[no-untyped-def]
    out = np.empty(seeds.shape[0], np.int64)
    n = s0 * s1
    for i in range(seeds.shape[0]):
        rng = seed_state(seeds[i])
        source = randint(rng, n)
        target = randint(rng, n - 1)
        if target >= source:
            target += 1
        out[i], _ = delivery(source, target, s0, s1, periodic, q, cdf, m0, m1, rng)
    return out


def delivery_times(shape: tuple[int, int], periodic: bool, exponent: float, contacts: int,
                   seeds: NDArray[np.uint64]) -> Ints:
    """Delivery times of independent messages, one per seed, each between a
    uniformly random source and a different uniformly random target on a
    lattice of the given shape.  The lattice is not stored, so it may be very
    large."""
    cdf = radial_cdf(shape, periodic, exponent)
    out: Ints = _delivery_times(np.asarray(seeds, np.uint64), int(shape[0]), int(shape[1]), bool(periodic),
                                int(contacts), cdf, axis_counts(shape[0], periodic),
                                axis_counts(shape[1], periodic))
    return out


class GreedyNavigationEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.GreedyNavigationRule` (see the module docstring)."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GreedyNavigationRule)
        q = float(params[rule.contacts])
        if q != int(q) or q < 0:
            raise ValueError(f"{spec.id}: {rule.contacts} must be a whole number, 0 or more")
        if float(params[rule.exponent]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.exponent} must be 0 or more")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GreedyNavigationRule)
        try:
            shape, _, _ = lattice_neighbours(graph)
        except ValueError as exc:
            raise ValueError(f"{spec.id}: greedy navigation runs on a two-dimensional lattice: build "
                             f"the graph with lattice([a, b]) ({exc})") from None
        if len(shape) != 2:
            raise ValueError(f"{spec.id}: greedy navigation runs on a two-dimensional lattice: build "
                             "the graph with lattice([a, b])")
        periodic = bool(graph.spec.args.get("periodic", True))
        side = (int(shape[0]), int(shape[1]))
        return {"s0": side[0], "s1": side[1], "periodic": periodic, "q": int(params[rule.contacts]),
                "cdf": radial_cdf(side, periodic, float(params[rule.exponent])),
                "m0": axis_counts(side[0], periodic), "m1": axis_counts(side[1], periodic)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return STATES

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("lattice distance to the target", "steps across long-range contacts")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = int(state.compiled.graph.n_nodes)
        rng = seed_state(np.uint64(state.seed))
        if init.mode == "nodes":
            nodes = check_nodes(init.nodes, n)
            if nodes.size != 2:
                raise ValueError("give two nodes: the source of the message and its target")
            source, target = int(nodes[0]), int(nodes[1])
        elif init.mode == "random":
            source = int(randint(rng, n))
            target = int(randint(rng, n - 1))
            if target >= source:
                target += 1
        else:
            raise ValueError(f"init mode {init.mode!r} is not available for this model")
        codes = np.zeros(n, np.int8)
        codes[target] = 3
        codes[source] = 2
        visit = np.full(n, -1, np.int64)
        visit[source] = 0
        state.codes = codes
        start = int(lattice_distance(source, target, c["s0"], c["s1"], c["periodic"]))
        state.data.update(rng=rng, source=source, target=target, holder=source, long_steps=0,
                          start_distance=start, distance=start, visit=visit,
                          contact=np.full(n, -1, np.int64), buffer=np.empty(max(c["q"], 1), np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["distance"]), float(state.data["long_steps"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        assert state.codes is not None
        u = d["holder"]
        if u == d["target"]:
            return "absorbed"
        v, used = forward(u, d["target"], c["s0"], c["s1"], c["periodic"], c["q"], c["cdf"], c["m0"],
                          c["m1"], d["rng"], d["buffer"])
        v = int(v)
        if c["q"]:
            d["contact"][u] = d["buffer"][0]
        state.codes[u] = 1
        state.codes[v] = 2
        d["holder"] = v
        d["long_steps"] += int(used)
        d["visit"][v] = state.step + 1
        d["distance"] = int(lattice_distance(v, d["target"], c["s0"], c["s1"], c["periodic"]))
        state.time = float(state.step + 1)
        return "absorbed" if v == d["target"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"n_nodes": int(state.compiled.graph.n_nodes), "source": int(d["source"]),
                "target": int(d["target"]), "start_distance": int(d["start_distance"]),
                "steps": int(state.time), "long_range_steps": int(d["long_steps"]),
                "distance_left": int(d["distance"]), "delivered": int(d["holder"] == d["target"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        # visit_step: the step at which the node received the message (-1: never);
        # first_contact: the first long-range contact of a node that passed the message on (-1 otherwise)
        return {"final_state": state.codes.copy(), "visit_step": state.data["visit"].copy(),
                "first_contact": state.data["contact"].copy()}


__all__ = ["STATES", "GreedyNavigationEngine", "axis_counts", "delivery", "delivery_times",
           "draw_contact", "forward", "lattice_distance", "radial_cdf"]
