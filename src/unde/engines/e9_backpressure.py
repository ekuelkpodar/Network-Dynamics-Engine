"""Engine E9, scheduling of links by the largest queue differences
(backpressure).

Executes :class:`~unde.spec.BackpressureRule` on a static network.  Nodes
hold queues and links are servers: a link from q to h serves packets waiting
at q and passes them to h.  On an undirected network every link works in
both directions (two servers).  A *class* is the set of packets bound for
one destination node; a packet leaves the network when it reaches it.  Every
node keeps one queue per class.

Time is slotted.  With X[l, j] the number of class-j packets at node l at
the end of the previous slot and m the service probability, a slot goes
(the three stages of the source's policy, then service and arrivals):

1. :func:`link_weights`.  For link i from q to h and class j,
   D_ij = (X[q, j] - X[h, j]) m, or X[q, j] m if h is the destination of
   class j.  The weight of the link is D_i = max_j D_ij and its class the
   first j that attains it.
2. :func:`choose_links`.  A set of links of largest total weight is chosen
   among the sets the constraint allows: ``matching`` (no two links of the
   set share a node; a maximum-weight matching) or ``none`` (any set).
   Links of weight 0 or less are left out.
3. A chosen link is switched on for its class if X[q, j] is greater than
   the number of links that leave q.
4. Every link that is on passes one packet with probability m,
   independently; a packet that fails stays where it is.
5. New packets arrive: a Poisson number with mean ``arrival_rate`` for every
   source node and every class (none at the class's own destination).

The service probability is the same for all links, so stage 2 can work with
the whole-number queue differences (the common factor m does not change
which set is largest).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import breadth_first_order

from ..run.config import InitSpec, StopSpec
from ..spec import BackpressureRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

CONSTRAINTS = ("matching", "none")
#: the maximum-weight matching is recomputed in every slot (cubic in the number of nodes)
MAX_MATCHING_NODES = 400
MAX_NODES = 20_000
MAX_CLASSES = 64
#: (queue table) x (links) entries handled per slot
MAX_WORK = 20_000_000
#: packets in the network above which a run ends with "size-limit"
MAX_PACKETS = 10**12


def link_weights(queues: Ints, tail: Ints, head: Ints, destinations: Ints) -> tuple[Ints, Ints]:
    """Stage 1 without the common factor m: per link the largest queue
    difference over the classes and the first class that attains it.
    ``queues`` has one row per node and one column per class."""
    difference = queues[tail] - queues[head]
    at_destination = head[:, None] == destinations[None, :]
    weights = np.where(at_destination, queues[tail], difference)
    best = np.argmax(weights, axis=1).astype(np.int64)
    return weights[np.arange(tail.size), best].astype(np.int64), best


def choose_links(weights: Ints, tail: Ints, head: Ints, constraint: str) -> Bools:
    """Stage 2: a set of links with the largest total weight that the
    constraint allows; links of weight 0 or less are never in it."""
    positive = weights > 0
    if constraint == "none":
        return positive
    if constraint != "matching":
        raise ValueError(f"unknown constraint {constraint!r}; one of {CONSTRAINTS}")
    chosen = np.zeros(weights.size, bool)
    # of the links between one pair of nodes (the two directions) only the heaviest can be used
    pairs: dict[tuple[int, int], int] = {}
    for i in np.flatnonzero(positive):
        a, b = int(tail[i]), int(head[i])
        key = (a, b) if a < b else (b, a)
        j = pairs.get(key)
        if j is None or weights[i] > weights[j]:
            pairs[key] = int(i)
    if not pairs:
        return chosen
    ends = [v for key in pairs for v in key]
    if len(set(ends)) == len(ends):
        # the candidate links share no node: all of them together are the heaviest matching
        chosen[list(pairs.values())] = True
        return chosen
    if len(pairs) == 2:
        # two links that share a node: the heavier one (the first of two equal ones)
        first, second = pairs.values()
        chosen[second if weights[second] > weights[first] else first] = True
        return chosen
    g = nx.Graph()
    g.add_weighted_edges_from((a, b, int(weights[i])) for (a, b), i in pairs.items())
    for a, b in nx.max_weight_matching(g):
        chosen[pairs[(a, b) if a < b else (b, a)]] = True
    return chosen


def switched_on(queues: Ints, tail: Ints, classes: Ints, chosen: Bools, out_links: Ints) -> Bools:
    """Stage 3: a chosen link is on if the queue it serves holds more packets
    of its class than there are links leaving its node."""
    return chosen & (queues[tail, classes] > out_links[tail])


def can_reach(indptr: Ints, heads: Ints, n: int, target: int) -> Bools:
    """Nodes from which ``target`` can be reached along the links."""
    a = sp.csr_array((np.ones(heads.size), heads, indptr), shape=(n, n))
    reverse: Any = sp.csr_array(a.T)
    order = breadth_first_order(reverse, target, directed=True, return_predecessors=False)
    out = np.zeros(n, bool)
    out[order] = True
    return out


def _node_list(spec: ModelSpec, name: str, value: Any) -> Ints:
    arr = np.atleast_1d(np.asarray(value, np.float64))
    if arr.ndim != 1 or arr.size == 0 or np.any(arr != np.round(arr)):
        raise ValueError(f"{spec.id}: {name} must be a list of node numbers (0, 1, 2, ...)")
    return arr.astype(np.int64)


class BackpressureEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.BackpressureRule` (see the module docstring).
    The network starts empty."""

    code = "E9"
    default_max_steps = 100_000
    time_label = "Slot"
    substrate_kinds = ("static",)
    allow_directed = True
    needs_max_time = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, BackpressureRule)
        if params[rule.constraint] not in CONSTRAINTS:
            raise ValueError(f"{spec.id}: {rule.constraint} must be one of {CONSTRAINTS}")
        if float(params[rule.arrival_rate]) < 0.0:
            raise ValueError(f"{spec.id}: {rule.arrival_rate} must not be negative")
        m = float(params[rule.service_probability])
        if not 0.0 < m <= 1.0:
            raise ValueError(f"{spec.id}: {rule.service_probability} must be greater than 0 and at most 1")
        destinations = _node_list(spec, rule.destinations, params[rule.destinations])
        if np.any(destinations < 0) or np.unique(destinations).size != destinations.size:
            raise ValueError(f"{spec.id}: {rule.destinations} must be different node numbers (0, 1, 2, ...)")
        if destinations.size > MAX_CLASSES:
            raise ValueError(f"{spec.id}: at most {MAX_CLASSES} destinations")
        sources = _node_list(spec, rule.sources, params[rule.sources])
        if not (sources.size == 1 and sources[0] == -1) and (
                np.any(sources < 0) or np.unique(sources).size != sources.size):
            raise ValueError(f"{spec.id}: {rule.sources} must be different node numbers, or -1 alone "
                             "for every node")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, BackpressureRule)
        n = int(graph.n_nodes)
        constraint = str(params[rule.constraint])
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least 2 nodes")
        limit = MAX_MATCHING_NODES if constraint == "matching" else MAX_NODES
        if n > limit:
            raise ValueError(f"{spec.id}: at most {limit} nodes with the constraint '{constraint}'"
                             + (" (a maximum-weight matching is computed in every slot)"
                                if constraint == "matching" else ""))
        destinations = _node_list(spec, rule.destinations, params[rule.destinations])
        sources = _node_list(spec, rule.sources, params[rule.sources])
        if sources.size == 1 and sources[0] == -1:
            sources = np.arange(n, dtype=np.int64)
        for name, nodes in ((rule.destinations, destinations), (rule.sources, sources)):
            if int(nodes.max()) >= n:
                raise ValueError(f"{spec.id}: {name} names node {int(nodes.max())}, but the network has "
                                 f"only the nodes 0 to {n - 1}")
        indptr = np.asarray(graph.indptr, np.int64)
        head = np.asarray(graph.indices, np.int64)
        tail = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
        if tail.size == 0:
            raise ValueError(f"{spec.id}: the network has no links")
        if tail.size * destinations.size > MAX_WORK:
            raise ValueError(f"{spec.id}: links x destinations is {tail.size * destinations.size}; "
                             f"at most {MAX_WORK}")
        # packets can be anywhere the sources lead to; from all those nodes every destination
        # must be reachable (assumption C.2 of the source)
        a = sp.csr_array((np.ones(head.size), head, indptr), shape=(n, n))
        visited = np.zeros(n, bool)
        for s in sources:
            if not visited[s]:
                visited[breadth_first_order(a, int(s), directed=True, return_predecessors=False)] = True
        for d in destinations:
            stuck = visited & ~can_reach(indptr, head, n, int(d))
            if stuck.any():
                raise ValueError(f"{spec.id}: packets can get to node {int(np.flatnonzero(stuck)[0])}, "
                                 f"from which the destination {int(d)} cannot be reached; every "
                                 "packet must be able to reach its destination")
        # which (source, class) pairs receive arrivals: every class at every source but its own destination
        arrives = np.zeros((n, destinations.size), bool)
        arrives[sources] = True
        arrives[destinations, np.arange(destinations.size)] = False
        return {"n": n, "tail": tail, "head": head, "destinations": destinations, "sources": sources,
                "out_links": np.diff(indptr).astype(np.int64), "arrives": arrives,
                "rate": float(params[rule.arrival_rate]), "service": float(params[rule.service_probability]),
                "constraint": constraint}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("packets in the network", "longest queue (one node, one destination)",
                "packets delivered so far", "links switched on in the slot")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        state.data.update(queues=np.zeros((c["n"], c["destinations"].size), np.int64),
                          rng=generator(state.seed), arrived=0, delivered=0, on=0, on_total=0,
                          totals=[0], served=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        x = d["queues"]
        return [float(x.sum()), float(x.max()), float(d["delivered"]), float(d["on"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        x: Ints = d["queues"]
        rng: np.random.Generator = d["rng"]
        tail, head, dest = c["tail"], c["head"], c["destinations"]
        weights, classes = link_weights(x, tail, head, dest)
        chosen = choose_links(weights, tail, head, c["constraint"])
        on = np.flatnonzero(switched_on(x, tail, classes, chosen, c["out_links"]))
        d["on"] = int(on.size)
        d["on_total"] += int(on.size)
        if on.size:
            passed = on if c["service"] >= 1.0 else on[rng.random(on.size) < c["service"]]
            cls = classes[passed]
            np.subtract.at(x, (tail[passed], cls), 1)
            arrived = head[passed] == dest[cls]
            np.add.at(x, (head[passed][~arrived], cls[~arrived]), 1)
            d["delivered"] += int(arrived.sum())
            d["served"] += int(passed.size)
        if c["rate"] > 0.0:
            new = rng.poisson(c["rate"], size=x.shape) * c["arrives"]
            x += new
            d["arrived"] += int(new.sum())
        state.time = float(state.step + 1)
        total = int(x.sum())
        d["totals"].append(total)
        return "size-limit" if total > MAX_PACKETS else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        x = d["queues"]
        totals = np.asarray(d["totals"], np.float64)
        slots = totals.size - 1
        half = slots // 2
        late = totals[half:]
        return {"n_nodes": int(c["n"]), "n_links": int(c["tail"].size),
                "n_destinations": int(c["destinations"].size), "slots": int(slots),
                "packets_arrived": int(d["arrived"]), "packets_delivered": int(d["delivered"]),
                "packets_in_network": int(x.sum()), "longest_queue": int(x.max()),
                "mean_packets_in_network": float(totals.mean()),
                "late_mean_packets_in_network": float(late.mean()),
                "late_growth_per_slot": float((totals[-1] - totals[half]) / (slots - half)) if slots > half
                else 0.0,
                "mean_links_on": d["on_total"] / slots if slots else 0.0,
                "packet_hops": int(d["served"]),
                "delivered_per_slot": d["delivered"] / slots if slots else 0.0}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        x = state.data["queues"]
        return {"queue": x.sum(axis=1).astype(np.float64)}


__all__ = ["CONSTRAINTS", "MAX_MATCHING_NODES", "BackpressureEngine", "can_reach", "choose_links",
           "link_weights", "switched_on"]
