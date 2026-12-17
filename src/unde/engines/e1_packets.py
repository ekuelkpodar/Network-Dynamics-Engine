"""Engine E1, infection carried by routed packets (Meloni, Arenas, Moreno
2009, unbounded delivery).

Executes :class:`~unde.spec.TrafficEpidemicRule` on an undirected, connected
network, in discrete time.  Nodes are susceptible or infected; packets travel
between them, and the infection passes only along a link that a packet uses.
In every time step

1. ``flow`` x N packets are created (N: number of nodes), each at a uniformly
   chosen node with a uniformly chosen different node as destination;
2. every packet in the network, the new ones included, moves one hop to a
   neighbour that is one hop closer to its destination, drawn at random among
   such neighbours (shortest-path routing; no queues: a node forwards all the
   packets it holds).  A packet that arrives at its destination is removed;
3. every packet sent by a node that is infected at the start of the step
   infects the node that receives it with the infection probability;
4. every node infected at the start of the step recovers with the recovery
   probability.  A node that a packet infected in this step is infected at
   the next step whatever its state was, so a node that recovers can be
   infected again in the same step.

The routing itself is the kernel of engine E9's packet routing
(:func:`unde.engines.e9_routing.next_hop` with distance alone).  A run ends
when no node is infected.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TrafficEpidemicRule
from .base import Compiled
from .e9_routing import MAX_NODES, hop_distances, next_hop
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: flow x N may differ from a whole number by this much (rounding of the product)
_WHOLE = 1e-9


@njit(cache=True, nogil=True)
def traffic_step(indptr, indices, dist, created, infection, recovery, rng, infected, position,  # type: ignore[no-untyped-def]
                 destination, count, idle, received):
    """One time step (see the module docstring).  ``position`` and
    ``destination`` hold the ``count`` packets in the network and must have
    room for ``created`` more; ``received`` accumulates the packets every node
    receives.  Returns the new number of packets; ``infected`` is updated in place."""
    n = indptr.shape[0] - 1
    for _ in range(created):
        source = randint(rng, n)
        target = randint(rng, n - 1)
        if target >= source:
            target += 1
        position[count] = source
        destination[count] = target
        count += 1
    hit = np.zeros(n, np.bool_)
    k = 0
    while k < count:
        node, goal = position[k], destination[k]
        to = next_hop(indptr, indices, dist, idle, node, goal, 1.0, rng)
        received[to] += 1
        if infected[node] == 1 and uniform(rng) < infection:
            hit[to] = True
        if to == goal:
            count -= 1
            position[k] = position[count]
            destination[k] = destination[count]
        else:
            position[k] = to
            k += 1
    for i in range(n):
        if hit[i]:
            infected[i] = 1
        elif infected[i] == 1 and uniform(rng) < recovery:
            infected[i] = 0
    return count


def packets_per_step(spec: ModelSpec, flow: float, n: int) -> int:
    """flow x N as a whole number of packets, or an error naming the flows that give one."""
    created = flow * n
    if created < 1.0 - _WHOLE or abs(created - round(created)) > _WHOLE:
        raise ValueError(f"{spec.id}: the flow times the number of nodes ({n}) must be a whole number "
                         f"of packets per step, 1 or more; flows that are multiples of 1/{n} are")
    return round(created)


class TrafficEpidemicEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.TrafficEpidemicRule`.  The network starts without packets."""

    code = "E1"
    default_max_steps = 10_000_000
    time_label = "Time step"
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")
    needs_max_time = True
    threaded = True

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TrafficEpidemicRule)
        if not float(params[rule.flow]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.flow} must be positive")
        for name in (rule.infection, rule.recovery):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} is a probability and must lie between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TrafficEpidemicRule)
        n = graph.n_nodes
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least 2 nodes")
        if n > MAX_NODES:
            raise ValueError(f"{spec.id}: at most {MAX_NODES} nodes (the model keeps the distance "
                             "between every pair of nodes)")
        created = packets_per_step(spec, float(params[rule.flow]), n)
        indptr = np.asarray(graph.indptr, np.int64)
        indices = np.asarray(graph.indices, np.int64)
        dist = hop_distances(indptr, indices)
        if int(dist.max()) == 255:
            raise ValueError(f"{spec.id}: the network must be connected, with no two nodes more than "
                             "254 hops apart (every packet must be able to reach its destination)")
        return {"indptr": indptr, "indices": indices, "dist": dist, "created": created,
                "infection": float(params[rule.infection]), "recovery": float(params[rule.recovery]),
                "idle": np.zeros(n, np.int64)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, TrafficEpidemicRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (*self.states(compiled), "packets in the network")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        infected = np.zeros(n, np.int8)
        infected[choose_nodes(init, n, generator(state.seed))] = 1
        slots = max(1024, 8 * c["created"])
        state.codes = infected.copy()
        state.data.update(rng=seed_state(np.uint64(state.seed)), infected=infected,
                          position=np.empty(slots, np.int64), destination=np.empty(slots, np.int64),
                          count=0, received=np.zeros(n, np.int64))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        k = float(d["infected"].sum())
        return [d["infected"].size - k, k, float(d["count"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        while d["position"].size < d["count"] + c["created"]:
            for name in ("position", "destination"):
                d[name] = np.concatenate([d[name], np.empty(d[name].size, np.int64)])
        d["count"] = int(traffic_step(c["indptr"], c["indices"], c["dist"], c["created"], c["infection"],
                                      c["recovery"], d["rng"], d["infected"], d["position"],
                                      d["destination"], d["count"], c["idle"], d["received"]))
        state.codes = d["infected"].copy()
        state.time = float(state.step + 1)
        return None if d["infected"].any() else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = d["infected"].size
        rows = np.asarray(state.rows, np.float64).reshape(-1, 3)
        steps = rows.shape[0] - 1
        late = rows[(steps + 1) // 2:, 1] / n  # the second half of the recorded steps
        return {"n_nodes": int(n), "steps": int(steps), "packets_per_step": int(state.compiled.data["created"]),
                "final_infected_fraction": float(rows[-1, 1] / n),
                "late_mean_infected_fraction": float(late.mean()),
                "extinct": int(not d["infected"].any()),
                "packet_moves_per_step": float(d["received"].sum() / steps) if steps else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        steps = max(len(state.rows) - 1, 1)
        return {"final_state": d["infected"].copy(), "packets_received_per_step": d["received"] / steps}
