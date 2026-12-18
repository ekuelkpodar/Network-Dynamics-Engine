"""Engine E1, directed diffusion (Intanagonwiwat, Govindan, Estrin,
Heidemann, Silva, IEEE/ACM Trans. Netw. 11, 2 (2003)).

Executes :class:`~unde.spec.DirectedDiffusionRule` on a static undirected
network, as a message-level model: one step is one round in which every
source emits one event (the source's sources emit two events a second, so
a round stands for half a second).  Each link has a fixed random delay,
uniform on [0.5, 1.5] (chosen); a message reaches a node first along the
path of least total delay.  Cost is one unit per transmission and one per
reception (the source's analytic measure): a broadcast costs 1 plus one per
live neighbour, a message sent to one neighbour costs 2.

``diffusion``: every ``interest`` rounds the sinks' interest is flooded (a
broadcast by every live node), which sets up gradients to every
neighbour.  Every ``explore`` rounds the sources' events go out as
exploratory events along all gradients (a flood; a node forwards a given
event once).  Each sink then reinforces the neighbour from which it first
received the new event, that neighbour the one it first heard it from, and
so on back to a source (one message per hop).  Paths not reinforced again
lapse (the source's soft-state negative reinforcement).  In other rounds
events travel only along reinforced links; a node forwards each event
once, so with ``identical_events`` (all sources report the same thing, as
in the source's comparison) copies from different sources are suppressed.

``omniscient``: every round each source sends along its least-delay tree
to all sinks, built for free on the live network (the source's idealised
scheme).  ``flooding``: every source floods every event.

Node failures: every ``outage`` rounds a fraction ``failure`` of the nodes
other than sources and sinks, chosen at random, is turned off until the
next draw.
"""

from __future__ import annotations

import heapq
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_diffusion import dd_grid_placement
from ..run.config import InitSpec, StopSpec
from ..spec import DirectedDiffusionRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def least_delay(n: int, nbrs: list[list[tuple[int, float]]], starts: list[int],
                alive: NDArray[np.bool_]) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """First-arrival times, the neighbour each node first heard from, and the
    start node each first copy came from (Dijkstra over live nodes)."""
    t = np.full(n, np.inf)
    pred = np.full(n, -1, np.int64)
    origin = np.full(n, -1, np.int64)
    heap: list[tuple[float, int]] = []
    for s in starts:
        if alive[s]:
            t[s], origin[s] = 0.0, s
            heap.append((0.0, s))
    heapq.heapify(heap)
    done = np.zeros(n, np.bool_)
    while heap:
        tv, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = True
        for u, w in nbrs[v]:
            if alive[u] and tv + w < t[u]:
                t[u], pred[u], origin[u] = tv + w, v, origin[v]
                heapq.heappush(heap, (tv + w, u))
    return t, pred, origin


class DirectedDiffusionEngine(SteppedEngine):
    """Engine E1 for directed diffusion (see the module docstring)."""

    code = "E1"
    default_max_steps = 400
    substrate_kinds = ("static",)
    time_label = "Round"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DirectedDiffusionRule)
        for name in (rule.sources_param, rule.sinks_param, rule.explore_param, rule.interest_param,
                     rule.outage_param, rule.source_gap_param, rule.sink_gap_param):
            x = float(params[name])
            if x != int(x) or x < 1:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 1")
        if not 0.0 <= float(params[rule.failure_param]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.failure_param} must be in [0, 1)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DirectedDiffusionRule)
        n = graph.n_nodes
        k_src, k_snk = int(float(params[rule.sources_param])), int(float(params[rule.sinks_param]))
        if rule.placement == "grid-edges":
            side = int(n ** 0.5 + 0.5)
            if side * side != n:
                raise ValueError(f"{spec.id}: grid-edges placement needs a square grid of nodes")
            sources, sinks = dd_grid_placement(side, k_src, k_snk, int(float(params[rule.source_gap_param])),
                                               int(float(params[rule.sink_gap_param])))
        else:
            if k_src + k_snk > n:
                raise ValueError(f"{spec.id}: more sources and sinks than nodes")
            sources, sinks = [], []
        return {"ptr": np.asarray(graph.indptr, np.int64), "idx": np.asarray(graph.indices, np.int64),
                "k_src": k_src, "k_snk": k_snk, "sources": sources, "sinks": sinks,
                "explore": int(float(params[rule.explore_param])),
                "interest": int(float(params[rule.interest_param])),
                "failure": float(params[rule.failure_param]), "outage": int(float(params[rule.outage_param])),
                "scheme": rule.scheme, "identical": rule.identical_events}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cost this round", "events delivered this round", "reinforced links")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 427])))
        ptr, idx = c["ptr"], c["idx"]
        delay: dict[tuple[int, int], float] = {}
        nbrs: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for v in range(n):
            for u in idx[ptr[v]:ptr[v + 1]]:
                key = (min(v, int(u)), max(v, int(u)))
                if key not in delay:
                    delay[key] = float(rng.uniform(0.5, 1.5))
                nbrs[v].append((int(u), delay[key]))
        if c["sources"]:
            sources, sinks = list(c["sources"]), list(c["sinks"])
        else:
            pick = rng.choice(n, c["k_src"] + c["k_snk"], replace=False)
            sources, sinks = [int(x) for x in pick[:c["k_src"]]], [int(x) for x in pick[c["k_src"]:]]
        state.data.update(rng=rng, nbrs=nbrs, sources=sources, sinks=sinks, alive=np.ones(n, np.bool_),
                          reinforced={}, cost=0, data_cost=0, interest_cost=0, explore_cost=0,
                          reinforce_cost=0, delivered=0, expected=0, delay_sum=0.0, round_cost=0,
                          round_delivered=0, tx=np.zeros(n, np.int64), repaths=0)

    # costs --------------------------------------------------------------
    def _broadcast(self, state: SteppedState, senders: NDArray[np.bool_]) -> int:
        d = state.data
        cost = 0
        for v in np.flatnonzero(senders):
            d["tx"][v] += 1
            cost += 1 + sum(1 for u, _ in d["nbrs"][v] if d["alive"][u])
        return cost

    def _deliver(self, state: SteppedState, times: NDArray[np.float64]) -> None:
        d = state.data
        for k in d["sinks"]:
            d["expected"] += 1
            if np.isfinite(times[k]):
                d["delivered"] += 1
                d["round_delivered"] += 1
                d["delay_sum"] += float(times[k])

    def _events(self, state: SteppedState) -> list[list[int]]:
        """The start nodes of each distinct event of the round."""
        d, c = state.data, state.compiled.data
        return [list(d["sources"])] if c["identical"] else [[s] for s in d["sources"]]

    # schemes ------------------------------------------------------------
    def _flood(self, state: SteppedState, starts: list[int]) -> tuple[NDArray[np.float64], NDArray[np.int64],
                                                                      NDArray[np.int64], int]:
        d = state.data
        n = state.compiled.graph.n_nodes
        t, pred, origin = least_delay(n, d["nbrs"], starts, d["alive"])
        return t, pred, origin, self._broadcast(state, np.isfinite(t))

    def _explore(self, state: SteppedState) -> int:
        d = state.data
        cost = 0
        reinforced: dict[int, set[int]] = {}
        for starts in self._events(state):
            t, pred, _, c = self._flood(state, starts)
            cost += c
            self._deliver(state, t)
            traced: set[int] = set()
            for k in d["sinks"]:
                v = k
                while np.isfinite(t[v]) and pred[v] >= 0:
                    u = int(pred[v])
                    if v in traced:
                        break  # joins a path this event has reinforced already
                    traced.add(v)
                    reinforced.setdefault(u, set()).add(v)
                    d["reinforce_cost"] += 2
                    d["cost"] += 2
                    v = u
        d["explore_cost"] += cost
        if reinforced != d["reinforced"]:
            d["repaths"] += 1
        d["reinforced"] = reinforced
        return cost

    def _along(self, state: SteppedState, starts: list[int], out: dict[int, set[int]]) -> tuple[
            NDArray[np.float64], int]:
        """Send an event from the starts along the links in ``out`` only."""
        d = state.data
        n = state.compiled.graph.n_nodes
        delay = {(v, u): w for v in out for u, w in d["nbrs"][v] if u in out[v]}
        sub: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for (v, u), w in delay.items():
            sub[v].append((u, w))
        t, _, _ = least_delay(n, sub, starts, d["alive"])
        cost = 0
        for x in np.flatnonzero(np.isfinite(t)):
            for u in out.get(int(x), ()):
                d["tx"][x] += 1
                cost += 1 + int(d["alive"][u])
        return t, cost

    def _diffusion_round(self, state: SteppedState) -> int:
        cost = 0
        for starts in self._events(state):
            t, c = self._along(state, starts, state.data["reinforced"])
            cost += c
            self._deliver(state, t)
        return cost

    def _omniscient_round(self, state: SteppedState) -> int:
        d = state.data
        n = state.compiled.graph.n_nodes
        cost = 0
        got = np.full(n, np.inf)
        for s in d["sources"]:
            t, pred, _ = least_delay(n, d["nbrs"], [s], d["alive"])
            tree: dict[int, set[int]] = {}
            for k in d["sinks"]:
                v = k
                while np.isfinite(t[v]) and pred[v] >= 0:
                    tree.setdefault(int(pred[v]), set()).add(v)
                    v = int(pred[v])
            tt, c = self._along(state, [s], tree)
            cost += c
            if state.compiled.data["identical"]:
                got = np.minimum(got, tt)
            else:
                self._deliver(state, tt)
        if state.compiled.data["identical"]:
            self._deliver(state, got)
        return cost

    def _flooding_round(self, state: SteppedState) -> int:
        d = state.data
        n = state.compiled.graph.n_nodes
        cost = 0
        got = np.full(n, np.inf)
        for s in d["sources"]:
            t, _, _, c = self._flood(state, [s])
            cost += c
            if state.compiled.data["identical"]:
                got = np.minimum(got, t)
            else:
                self._deliver(state, t)
        if state.compiled.data["identical"]:
            self._deliver(state, got)
        return cost

    # stepping -----------------------------------------------------------
    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        links = sum(len(v) for v in d["reinforced"].values())
        return [float(d["round_cost"]), float(d["round_delivered"]), float(links)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d, c = state.data, state.compiled.data
        r = state.step
        n = state.compiled.graph.n_nodes
        if c["failure"] > 0 and r % c["outage"] == 0:
            d["alive"][:] = True
            keep = set(d["sources"]) | set(d["sinks"])
            pool = np.array([v for v in range(n) if v not in keep], np.int64)
            off = d["rng"].choice(pool, int(c["failure"] * pool.size + 0.5), replace=False)
            d["alive"][off] = False
        d["round_delivered"] = 0
        before = d["cost"]
        if c["scheme"] == "diffusion":
            if r % c["interest"] == 0:
                _, _, _, ic = self._flood(state, list(d["sinks"]))
                d["interest_cost"] += ic
                d["cost"] += ic
            if r % c["explore"] == 0:
                d["cost"] += self._explore(state)
            else:
                dc = self._diffusion_round(state)
                d["data_cost"] += dc
                d["cost"] += dc
        else:
            dc = self._omniscient_round(state) if c["scheme"] == "omniscient" else self._flooding_round(state)
            d["data_cost"] += dc
            d["cost"] += dc
        d["round_cost"] = d["cost"] - before
        state.time = float(r + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        n = state.compiled.graph.n_nodes
        rounds = max(state.step, 1)
        return {"rounds": int(state.step), "cost": int(d["cost"]), "data_cost": int(d["data_cost"]),
                "interest_cost": int(d["interest_cost"]), "exploratory_cost": int(d["explore_cost"]),
                "reinforcement_cost": int(d["reinforce_cost"]),
                "cost_per_node_per_round": d["cost"] / n / rounds,
                "delivery_ratio": d["delivered"] / d["expected"] if d["expected"] else float("nan"),
                "mean_delay": d["delay_sum"] / d["delivered"] if d["delivered"] else float("nan"),
                "reinforced_links": sum(len(v) for v in d["reinforced"].values()),
                "path_changes": int(d["repaths"])}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        n = state.compiled.graph.n_nodes
        on = np.zeros(n, np.int64)
        for v, outs in d["reinforced"].items():
            on[v] = 1
            for u in outs:
                on[u] = 1
        role = np.zeros(n, np.int64)
        role[d["sources"]] = 1
        role[d["sinks"]] = 2
        return {"alive": d["alive"].astype(np.int64), "on_reinforced_path": on, "transmissions": d["tx"].copy(),
                "role": role}
