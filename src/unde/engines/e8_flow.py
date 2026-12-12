"""Engine E8: flow optimisation.

Executes :class:`~unde.spec.AssignmentRule` specs: the auction algorithm for
the assignment problem (Bertsekas 1988, Section 2), in its synchronous form.

The problem is a network with two kinds of node.  On a graph with 2N nodes,
nodes 0 .. N-1 are the persons and nodes N .. 2N-1 the objects; an edge joins
a person to an object it may be given, and the edge weight is what that object
is worth to that person (1 on an unweighted graph).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray
from scipy.sparse.csgraph import maximum_bipartite_matching

from ..run.config import InitSpec, StopSpec
from ..spec import AssignmentRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def auction_round(indptr, objects, values, eps, price, person_object, object_person,  # type: ignore[no-untyped-def]
                  bid_object, bid_value, winner):
    """One iteration of the auction: a bidding phase and an assignment phase.

    ``objects[indptr[i]:indptr[i + 1]]`` are the objects person ``i`` may be
    given and ``values`` what they are worth to it.  ``price``,
    ``person_object`` (-1: unassigned) and ``object_person`` are updated in
    place; ``bid_object`` and ``bid_value`` are work arrays of one entry per
    person and ``winner`` one of one entry per object.  Returns the number of bids made.

    Bidding phase (Eqs. 5-7): every unassigned person finds its best object j*
    at current prices and the value w of its second best, and bids
    ``a - w + eps`` for j*.  Assignment phase (Eq. 8): every object that
    received bids takes the highest as its price and goes to that bidder; its
    previous holder becomes unassigned.

    Where the paper leaves a choice: among equally good objects the first in
    the list is the best one; among equal highest bids the lowest-numbered
    person wins; a person with a single admissible object bids the smallest
    amount the paper allows, the current price plus ``eps``.
    """
    n = indptr.shape[0] - 1
    n_bids = 0
    for i in range(n):
        bid_object[i] = -1
        if person_object[i] >= 0:
            continue
        best = -np.inf
        second = -np.inf
        k_best = -1
        for k in range(indptr[i], indptr[i + 1]):
            v = values[k] - price[objects[k]]
            if v > best:
                second = best
                best = v
                k_best = k
            elif v > second:
                second = v
        j = objects[k_best]
        bid_object[i] = j
        if second == -np.inf:
            bid_value[i] = price[j] + eps
        else:
            bid_value[i] = values[k_best] - second + eps
        n_bids += 1
    # highest bid per object; of equal bids the lower-numbered person's stands
    for i in range(n):
        if bid_object[i] >= 0:
            winner[bid_object[i]] = -1
    for i in range(n):
        j = bid_object[i]
        if j >= 0 and (winner[j] < 0 or bid_value[i] > bid_value[winner[j]]):
            winner[j] = i
    for i in range(n):
        j = bid_object[i]
        if j < 0 or winner[j] != i:
            continue
        if object_person[j] >= 0:
            person_object[object_person[j]] = -1
        price[j] = bid_value[i]
        object_person[j] = i
        person_object[i] = j
    return n_bids


def auction(indptr: NDArray[np.int64], objects: NDArray[Any], values: NDArray[np.float64],
            n_objects: int, eps: float, max_rounds: int = 10**9,
            price: NDArray[np.float64] | None = None) -> dict[str, Any]:
    """Run the auction from an empty assignment until every person holds an object.

    Starts from ``price`` (zero if not given).  Returns ``person_object``,
    ``price``, ``rounds``, ``bids`` and ``complete``.
    """
    n = indptr.size - 1
    p = np.zeros(n_objects) if price is None else np.asarray(price, np.float64).copy()
    person_object = np.full(n, -1, np.int64)
    object_person = np.full(n_objects, -1, np.int64)
    bid_object, bid_value = np.empty(n, np.int64), np.empty(n, np.float64)
    winner = np.empty(n_objects, np.int64)
    obj = np.asarray(objects, np.int64)
    rounds = bids = 0
    while rounds < max_rounds and np.any(person_object < 0):
        bids += auction_round(indptr, obj, values, float(eps), p, person_object, object_person,
                              bid_object, bid_value, winner)
        rounds += 1
    return {"person_object": person_object, "price": p, "rounds": rounds, "bids": bids,
            "complete": bool(np.all(person_object >= 0))}


def assignment_problem(graph: Any) -> tuple[int, NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Read an assignment problem off a graph: ``(N, indptr, objects, values)``
    with objects numbered 0 .. N-1.  Raises ``ValueError`` if the graph does not
    have the layout described in the module docstring."""
    n2 = graph.n_nodes
    n = n2 // 2
    if n2 == 0 or n2 % 2:
        raise ValueError("the network needs an even number of nodes: persons first, then as many objects")
    u = np.repeat(np.arange(n2, dtype=np.int64), np.diff(graph.indptr))
    v = graph.indices.astype(np.int64)
    if np.any((u < n) == (v < n)):
        raise ValueError(f"every link must join a person (nodes 0 to {n - 1}) to an object "
                         f"(nodes {n} to {n2 - 1})")
    stop = int(graph.indptr[n])
    values = (np.ones(stop) if graph.weights is None
              else np.asarray(graph.weights[:stop], np.float64))
    return n, graph.indptr[: n + 1].astype(np.int64), v[:stop] - n, values


class FlowEngine(SteppedEngine):
    """Engine E8.  One step is one iteration of the auction."""

    code = "E8"
    default_max_steps = 100_000_000
    time_label = "Round"
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, AssignmentRule)
        if not float(params[rule.increment]) > 0:
            raise ValueError(f"{spec.id}: {rule.increment} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n, indptr, objects, values = assignment_problem(graph)
        pattern = sp.csr_array((np.ones(objects.size), objects, indptr), shape=(n, n))
        if np.any(maximum_bipartite_matching(pattern, perm_type="column") < 0):
            raise ValueError(f"{spec.id}: no complete assignment exists on this network (some "
                             "persons cannot all be given different objects), so the auction "
                             "would never end")
        return {"n": n, "indptr": indptr, "objects": objects, "values": values,
                "eps": float(params[rule.increment])}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("unassigned", "assigned")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("assigned persons", "bids", "highest price")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.data["n"]
        state.codes = np.zeros(2 * n, np.int8)
        state.data.update(price=np.zeros(n), person_object=np.full(n, -1, np.int64),
                          object_person=np.full(n, -1, np.int64), bid_object=np.empty(n, np.int64),
                          bid_value=np.empty(n, np.float64), winner=np.empty(n, np.int64),
                          bids=0, last_bids=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(np.count_nonzero(d["person_object"] >= 0)), float(d["last_bids"]),
                float(d["price"].max())]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        cd, d = state.compiled.data, state.data
        state.time = float(state.step + 1)
        d["last_bids"] = int(auction_round(cd["indptr"], cd["objects"], cd["values"], cd["eps"],
                                           d["price"], d["person_object"], d["object_person"],
                                           d["bid_object"], d["bid_value"], d["winner"]))
        d["bids"] += d["last_bids"]
        state.codes = np.concatenate([d["person_object"] >= 0, d["object_person"] >= 0]).astype(np.int8)
        return "absorbed" if np.all(d["person_object"] >= 0) else None

    def _value(self, state: SteppedState) -> float:
        cd, d = state.compiled.data, state.data
        total = 0.0
        for i in np.flatnonzero(d["person_object"] >= 0):
            row = slice(cd["indptr"][i], cd["indptr"][i + 1])
            total += float(cd["values"][row][cd["objects"][row] == d["person_object"][i]][0])
        return total

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        cd, d = state.compiled.data, state.data
        n = cd["n"]
        return {"n_persons": n, "n_assigned": int(np.count_nonzero(d["person_object"] >= 0)),
                "total_value": self._value(state), "total_price": float(d["price"].sum()),
                "n_rounds": state.step, "n_bids": int(d["bids"]),
                "value_shortfall_bound": n * cd["eps"]}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        assert state.codes is not None
        n = state.compiled.data["n"]
        partner = np.concatenate([np.where(d["person_object"] >= 0, d["person_object"] + n, -1),
                                  d["object_person"]])
        return {"final_state": state.codes.copy(), "partner": partner,
                "price": np.concatenate([np.full(n, np.nan), d["price"]])}
