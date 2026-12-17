"""Engine E3, distributed asynchronous shortest paths (the distributed
Bellman-Ford algorithm).

Executes :class:`~unde.spec.DistributedShortestPathRule`.  Every node i holds
its own estimate of its distance to the destination and one buffer per
out-neighbour j with the estimate it last received from j.  There are two
kinds of events (:func:`run_events`):

* a *transmission* on the link i -> j copies j's current estimate into i's
  buffer for j;
* a *computation* at node i replaces i's estimate by the smallest of
  (length of the link i -> j + buffered estimate of j) over its
  out-neighbours j; the destination's estimate is always 0, and a node
  without out-neighbours gets infinity (the smallest of nothing).

One step is a round in which every link transmits once and every node
computes once (:func:`round_order`): with the order ``synchronous`` all
transmissions come first and all computations after them, so that a round
applies the dynamic programming mapping once to all estimates; with
``random`` the events of the round are put in a uniformly random order.
Any two rounds therefore contain a computation at every node and a
transmission on every link, whatever the order.

The start: ``infinite`` (every estimate and buffer infinite, those of the
destination 0) or ``zero`` (everything 0).

A run ends ("absorbed") when nothing can change any more: every buffer
holds the current estimate of its neighbour and every estimate is the
smallest of its candidates.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray
from scipy.sparse.csgraph import dijkstra

from ..run.config import InitSpec, StopSpec
from ..spec import DistributedShortestPathRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

ORDERS = ("synchronous", "random")
STARTS = ("infinite", "zero")
#: an estimate counts as correct when it is within this of the true distance, relative to max(1, distance)
TOL = 1e-12


@njit(cache=True)
def run_events(order: Ints, indptr: Ints, heads: Ints, lengths: Floats, destination: int,
               own: Floats, buffers: Floats) -> int:  # pragma: no cover - compiled
    """Carry out events in the given order, in place.  Event e < n is a
    computation at node e; event n + k is a transmission on link k (from
    ``heads[k]`` to the node whose links include k).  Returns how many
    computations changed an estimate."""
    n = own.size
    changed = 0
    for e in order:
        if e >= n:
            k = e - n
            buffers[k] = own[heads[k]]
            continue
        if e == destination:
            best = 0.0
        else:
            best = np.inf
            for k in range(indptr[e], indptr[e + 1]):
                candidate = lengths[k] + buffers[k]
                if candidate < best:
                    best = candidate
        if best != own[e]:
            own[e] = best
            changed += 1
    return changed


@njit(cache=True)
def best_links(indptr: Ints, heads: Ints, lengths: Floats, destination: int,
               buffers: Floats) -> Ints:  # pragma: no cover - compiled
    """Per node the out-neighbour through which its smallest candidate runs
    (the first one if several tie); -1 for the destination and for nodes
    with no finite candidate."""
    n = indptr.size - 1
    out = np.full(n, -1, np.int64)
    for i in range(n):
        if i == destination:
            continue
        best = np.inf
        for k in range(indptr[i], indptr[i + 1]):
            candidate = lengths[k] + buffers[k]
            if candidate < best:
                best = candidate
                out[i] = heads[k]
    return out


def round_order(order: str, n: int, m: int, rng: np.random.Generator | None) -> Ints:
    """The events of one round: every transmission (n .. n + m - 1) and every
    computation (0 .. n - 1) once."""
    if order == "synchronous":
        return np.concatenate([np.arange(n, n + m, dtype=np.int64), np.arange(n, dtype=np.int64)])
    if order == "random":
        assert rng is not None
        return rng.permutation(n + m).astype(np.int64)
    raise ValueError(f"unknown order {order!r}; one of {ORDERS}")


def initial_state(start: str, n: int, heads: Ints, destination: int) -> tuple[Floats, Floats]:
    """Estimates and buffers at time 0."""
    if start not in STARTS:
        raise ValueError(f"unknown start {start!r}; one of {STARTS}")
    own = np.full(n, np.inf) if start == "infinite" else np.zeros(n)
    own[destination] = 0.0
    return own, own[heads].copy()


class DistributedShortestPathEngine(SteppedEngine):
    """Engine E3 for :class:`~unde.spec.DistributedShortestPathRule` (see the module docstring)."""

    code = "E3"
    default_max_steps = 100_000
    time_label = "Round"
    substrate_kinds = ("static",)
    allow_directed = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DistributedShortestPathRule)
        if params[rule.order] not in ORDERS:
            raise ValueError(f"{spec.id}: {rule.order} must be one of {ORDERS}")
        if params[rule.start] not in STARTS:
            raise ValueError(f"{spec.id}: {rule.start} must be one of {STARTS}")
        destination = float(params[rule.destination])
        if destination != int(destination) or destination < 0:
            raise ValueError(f"{spec.id}: {rule.destination} must be the number of a node (0, 1, 2, ...)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DistributedShortestPathRule)
        n = int(graph.n_nodes)
        destination = int(float(params[rule.destination]))
        if destination >= n:
            raise ValueError(f"{spec.id}: the destination is node {destination}, but the network has "
                             f"only the nodes 0 to {n - 1}")
        a = sp.csr_array(graph.to_scipy())
        a.sort_indices()
        lengths = a.data.astype(np.float64)
        if lengths.size and not (np.all(np.isfinite(lengths)) and float(lengths.min()) > 0.0):
            raise ValueError(f"{spec.id}: the link weights are the link lengths and must all be positive")
        true: Floats = np.asarray(dijkstra(sp.csr_array(a.T), directed=True, indices=destination), np.float64)
        return {"n": n, "m": int(lengths.size), "destination": destination,
                "indptr": a.indptr.astype(np.int64), "heads": a.indices.astype(np.int64),
                "lengths": lengths, "true": true, "order": str(params[rule.order]),
                "start": str(params[rule.start])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("nodes with the correct distance", "nodes with an estimate too low",
                "nodes with an estimate too high", "estimates changed in the round")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        own, buffers = initial_state(c["start"], c["n"], c["heads"], c["destination"])
        state.data.update(own=own, buffers=buffers, changed=0, changes=0, correct_round=-1,
                          rng=generator(state.seed) if c["order"] == "random" else None)
        state.data["settled"] = self._settled(state)
        if self._counts(state)[0] == c["n"]:
            state.data["correct_round"] = 0

    @staticmethod
    def _settled(state: SteppedState) -> bool:
        """Whether no event can change anything any more."""
        c, d = state.compiled.data, state.data
        own, buffers = d["own"], d["buffers"]
        if not np.array_equal(buffers, own[c["heads"]]):
            return False
        again = own.copy()
        order = np.arange(c["n"], dtype=np.int64)
        return run_events(order, c["indptr"], c["heads"], c["lengths"], c["destination"], again, buffers) == 0

    @staticmethod
    def _counts(state: SteppedState) -> tuple[int, int, int]:
        """Nodes whose estimate is correct, too low, too high."""
        own, true = state.data["own"], state.compiled.data["true"]
        both = np.isfinite(own) & np.isfinite(true)
        close = np.zeros(own.size, bool)
        close[both] = np.abs(own[both] - true[both]) <= TOL * np.maximum(1.0, true[both])
        correct = close | (np.isinf(own) & np.isinf(true))
        low = ~correct & (own < true)
        return int(correct.sum()), int(low.sum()), int((~correct & ~low).sum())

    def _row(self, state: SteppedState) -> list[float]:
        correct, low, high = self._counts(state)
        return [float(correct), float(low), float(high), float(state.data["changed"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if d["settled"]:
            return "absorbed"
        order = round_order(c["order"], c["n"], c["m"], d["rng"])
        d["changed"] = int(run_events(order, c["indptr"], c["heads"], c["lengths"], c["destination"],
                                      d["own"], d["buffers"]))
        d["changes"] += d["changed"]
        state.time = float(state.step + 1)
        if d["correct_round"] < 0 and self._counts(state)[0] == c["n"]:
            d["correct_round"] = int(state.time)
        d["settled"] = self._settled(state)
        return "absorbed" if d["settled"] else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        true = c["true"]
        reachable = np.isfinite(true)
        rounds = int(state.time)
        return {"n_nodes": int(c["n"]), "n_links": int(c["m"]), "destination": int(c["destination"]),
                "rounds": rounds, "converged": int(d["settled"]),
                "rounds_to_correct": int(d["correct_round"]),
                "nodes_correct": self._counts(state)[0],
                "nodes_reachable": int(reachable.sum()),
                "largest_distance": float(true[reachable].max()),
                "computations": rounds * int(c["n"]), "transmissions": rounds * int(c["m"]),
                "estimate_changes": int(d["changes"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        return {"estimate": d["own"].copy(), "distance": c["true"].copy(),
                "next_hop": best_links(c["indptr"], c["heads"], c["lengths"], c["destination"], d["buffers"])}


__all__ = ["ORDERS", "STARTS", "DistributedShortestPathEngine", "best_links", "initial_state",
           "round_order", "run_events"]
