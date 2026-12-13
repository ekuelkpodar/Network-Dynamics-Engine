"""Engine E9, packets routed with a view to congestion.

Executes :class:`~unde.spec.PacketRoutingRule` on an undirected, connected
network.  Time is discrete.  In every time step

1. ``rate`` packets are created, each at a uniformly chosen node and with a
   uniformly chosen different node as destination, and join the queue of the
   node where they are created;
2. every node with a non-empty queue takes the packet that has waited longest
   and chooses, among its neighbours i, the one with the smallest effective
   distance  h d_i + (1 - h) c_i  (d_i: hops from i to the destination, c_i:
   packets waiting at i), drawing at random among equal ones;
3. all chosen packets move at once; a packet that arrives at its destination
   leaves the network, the others join the end of the queue where they arrive.

The queue lengths c_i used in step 2 are those after step 1, the same for all
nodes.  Hop distances between all pairs of nodes are computed once per network.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, PacketRoutingRule
from .base import Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState

#: the table of hop distances has (number of nodes)^2 entries of one byte
MAX_NODES = 20_000
#: two effective distances closer than this count as equal
_TIE = 1e-12

# positions in the counter array
_MADE, _DELIVERED, _ACTIVE, _TRANSIT, _LONGEST, _FREE = 0, 1, 2, 3, 4, 5


@njit(cache=True, nogil=True)
def hop_distances(indptr, indices):  # type: ignore[no-untyped-def]
    """Hop distance between every pair of nodes (255 if unreachable or longer)."""
    n = indptr.shape[0] - 1
    dist = np.full((n, n), 255, np.uint8)
    queue = np.empty(n, np.int64)
    for s in range(n):
        dist[s, s] = 0
        queue[0] = s
        head, tail = 0, 1
        while head < tail:
            u = queue[head]
            head += 1
            if dist[s, u] >= 254:
                continue
            for j in range(indptr[u], indptr[u + 1]):
                v = indices[j]
                if dist[s, v] == 255:
                    dist[s, v] = dist[s, u] + 1
                    queue[tail] = v
                    tail += 1
    return dist


@njit(cache=True, nogil=True)
def next_hop(indptr, indices, dist, waiting, node, destination, awareness, rng):  # type: ignore[no-untyped-def]
    """The neighbour of ``node`` a packet for ``destination`` is sent to: the
    one that minimises awareness * (hops to the destination) + (1 - awareness)
    * (packets waiting there); one of them at random if several are equal."""
    best = -1
    best_value = 0.0
    equal = 0
    for a in range(indptr[node], indptr[node + 1]):
        i = indices[a]
        value = awareness * dist[i, destination] + (1.0 - awareness) * waiting[i]
        if best < 0 or value < best_value - _TIE:
            best, best_value, equal = i, value, 1
        elif value <= best_value + _TIE:
            equal += 1
            if uniform(rng) * equal < 1.0:
                best = i
    return best


@njit(cache=True, nogil=True)
def sending_load(indptr, indices, dist):  # type: ignore[no-untyped-def]
    """For every node, the expected number of times it has to send a packet,
    summed over one packet for each ordered pair (source, destination), when
    every packet goes to a neighbour one hop closer to its destination and
    neighbours that are equally close are equally likely (routing by distance
    alone).  A node sends the packets it creates and those it relays, not those
    addressed to it."""
    n = indptr.shape[0] - 1
    load = np.zeros(n, np.float64)
    flow = np.empty(n, np.float64)
    order = np.empty(n, np.int64)
    for j in range(n):
        # nodes by decreasing distance to j (counting sort on one byte)
        count = np.zeros(256, np.int64)
        for v in range(n):
            count[dist[j, v]] += 1
        start = n
        for d in range(256):
            start -= count[d]
            count[d] = start
        for v in range(n):
            order[count[dist[j, v]]] = v
            count[dist[j, v]] += 1
        flow[:] = 1.0
        for k in range(n):
            u = order[k]
            if u == j:
                continue
            closer = 0
            for a in range(indptr[u], indptr[u + 1]):
                if dist[j, indices[a]] + 1 == dist[j, u]:
                    closer += 1
            share = flow[u] / closer
            for a in range(indptr[u], indptr[u + 1]):
                w = indices[a]
                if dist[j, w] + 1 == dist[j, u] and w != j:
                    flow[w] += share
            load[u] += flow[u]
    return load


@njit(cache=True, nogil=True)
def _join(node, packet, following, head, tail, waiting):  # type: ignore[no-untyped-def]
    following[packet] = -1
    if tail[node] < 0:
        head[node] = packet
    else:
        following[tail[node]] = packet
    tail[node] = packet
    waiting[node] += 1


@njit(cache=True, nogil=True)
def route_step(indptr, indices, dist, rate, awareness, rng, step, destination, born, following,  # type: ignore[no-untyped-def]
               free, head, tail, waiting, counters):
    """One time step (see the module docstring).  Packets live in slots:
    ``destination``, ``born`` (step of creation) and ``following`` (next packet
    in the same queue); ``free`` is a stack of unused slots with
    ``counters[_FREE]`` entries, which must number at least ``rate``."""
    n = indptr.shape[0] - 1
    for _ in range(rate):
        source = randint(rng, n)
        target = randint(rng, n - 1)
        if target >= source:
            target += 1
        counters[_FREE] -= 1
        packet = free[counters[_FREE]]
        destination[packet] = target
        born[packet] = step
        _join(source, packet, following, head, tail, waiting)
        counters[_MADE] += 1
        counters[_ACTIVE] += 1
    seen = waiting.copy()
    moved = np.empty(n, np.int64)
    to = np.empty(n, np.int64)
    n_moved = 0
    for node in range(n):
        if seen[node] == 0:
            continue
        packet = head[node]
        to[n_moved] = next_hop(indptr, indices, dist, seen, node, destination[packet], awareness, rng)
        moved[n_moved] = packet
        n_moved += 1
        head[node] = following[packet]
        if head[node] < 0:
            tail[node] = -1
        waiting[node] -= 1
    for k in range(n_moved):
        packet = moved[k]
        if to[k] == destination[packet]:
            counters[_DELIVERED] += 1
            counters[_ACTIVE] -= 1
            counters[_TRANSIT] += step - born[packet] + 1
            free[counters[_FREE]] = packet
            counters[_FREE] += 1
        else:
            _join(to[k], packet, following, head, tail, waiting)
    counters[_LONGEST] = waiting.max()


class PacketRoutingEngine(SteppedEngine):
    """Engine E9 for :class:`~unde.spec.PacketRoutingRule`.  The network starts empty."""

    code = "E9"
    default_max_steps = 10_000_000
    time_label = "Time step"
    substrate_kinds = ("static",)
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, PacketRoutingRule)
        rate = float(params[rule.rate])
        if rate != int(rate) or rate < 1:
            raise ValueError(f"{spec.id}: {rule.rate} must be a whole number of packets, 1 or more")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        n = graph.n_nodes
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least 2 nodes")
        if n > MAX_NODES:
            raise ValueError(f"{spec.id}: at most {MAX_NODES} nodes (the model keeps the distance "
                             "between every pair of nodes)")
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        dist = hop_distances(indptr, indices)
        if int(dist.max()) == 255:
            raise ValueError(f"{spec.id}: the network must be connected, with no two nodes more than "
                             "254 hops apart (every packet must be able to reach its destination)")
        return {"indptr": indptr, "indices": indices, "dist": dist, "rate": int(float(params[rule.rate])),
                "awareness": float(params[rule.awareness])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("packets in the network", "longest queue", "packets delivered")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        slots = max(1024, 4 * c["rate"])
        counters = np.zeros(6, np.int64)
        counters[_FREE] = slots
        state.data.update(
            rng=seed_state(np.uint64(state.seed)), destination=np.empty(slots, np.int64),
            born=np.empty(slots, np.int64), following=np.full(slots, -1, np.int64),
            free=np.arange(slots - 1, -1, -1, dtype=np.int64), head=np.full(n, -1, np.int64),
            tail=np.full(n, -1, np.int64), waiting=np.zeros(n, np.int64), counters=counters)

    def _row(self, state: SteppedState) -> list[float]:
        k = state.data["counters"]
        return [float(k[_ACTIVE]), float(k[_LONGEST]), float(k[_DELIVERED])]

    def _grow(self, d: dict[str, Any]) -> None:
        """Double the number of packet slots."""
        old = d["destination"].size
        for name in ("destination", "born", "following"):
            d[name] = np.concatenate([d[name], np.full(old, -1, np.int64)])
        k = d["counters"]
        free = np.empty(2 * old, np.int64)
        free[: k[_FREE]] = d["free"][: k[_FREE]]
        free[k[_FREE]: k[_FREE] + old] = np.arange(2 * old - 1, old - 1, -1)
        k[_FREE] += old
        d["free"] = free

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        while d["counters"][_FREE] < c["rate"]:
            self._grow(d)
        route_step(c["indptr"], c["indices"], c["dist"], c["rate"], c["awareness"], d["rng"], state.step,
                   d["destination"], d["born"], d["following"], d["free"], d["head"], d["tail"],
                   d["waiting"], d["counters"])
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, k = state.compiled.data, state.data["counters"]
        steps = len(state.rows) - 1
        half = steps // 2
        # Eq. (2) of the source over the second half of the run
        rho = ((state.rows[steps][0] - state.rows[half][0]) / ((steps - half) * c["rate"])
               if steps > half else float("nan"))
        return {"n_nodes": int(state.compiled.graph.n_nodes), "n_steps": int(steps),
                "packets_created": int(k[_MADE]), "packets_delivered": int(k[_DELIVERED]),
                "packets_in_network": int(k[_ACTIVE]), "order_parameter": float(rho),
                "longest_queue": int(k[_LONGEST]),
                "mean_delivery_time": float(k[_TRANSIT] / k[_DELIVERED]) if k[_DELIVERED] else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"queue": state.data["waiting"].copy()}
