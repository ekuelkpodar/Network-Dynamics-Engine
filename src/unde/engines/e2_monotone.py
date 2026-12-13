"""Engine E2: monotone activation.

Nodes switch on once and never off.  The engine expands a frontier in discrete
rounds: the nodes activated in round t-1 act on their out-neighbours in round
t.  Two mechanisms are supported (see :class:`~unde.spec.ActivationRule`).

For threshold rules with fixed thresholds the final active set does not depend
on the order of updates, because activation is monotone; synchronous rounds
therefore reach the same final set as any asynchronous schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ActivationRule, ModelSpec
from ..substrates.static import StaticGraph
from .base import STOP_REASONS, BatchOutput, Compiled, check_nodes
from .rng import randint, seed_state, uniform

#: relative margin applied to a threshold given as the ratio of two parameters
RATIO_RTOL = 1e-12


@njit(cache=True)
def _round(  # type: ignore[no-untyped-def]
    frontier, nf, step, mech, p_uniform, use_w,
    indptr, indices, weights, in_deg, thr, active_step, cnt, infl, nxt, rng,
):
    """One round.  ``mech``: 0 edge-probability, 1 fraction threshold, 2 weight threshold,
    3 edge weight above the cutoff ``p_uniform``."""
    k = 0
    for i in range(nf):
        v = frontier[i]
        for j in range(indptr[v], indptr[v + 1]):
            w = indices[j]
            if active_step[w] >= 0:
                continue
            if mech == 0:
                p = weights[j] if use_w else p_uniform
                ok = uniform(rng) < p
            elif mech == 1:
                cnt[w] += 1
                ok = cnt[w] / in_deg[w] >= thr[w]
            elif mech == 3:
                ok = weights[j] > p_uniform
            else:
                infl[w] += weights[j]
                ok = infl[w] >= thr[w]
            if ok:
                active_step[w] = step
                nxt[k] = w
                k += 1
    return k


@njit(cache=True)
def _setup(n, seed_nodes, n_random, random_thr, thr_in, rng):  # type: ignore[no-untyped-def]
    active_step = np.full(n, -1, np.int64)
    frontier = np.empty(n, np.int64)
    nf = 0
    if n_random > 0:
        while nf < n_random:
            u = randint(rng, n)
            if active_step[u] < 0:
                active_step[u] = 0
                frontier[nf] = u
                nf += 1
    else:
        for i in range(seed_nodes.shape[0]):
            active_step[seed_nodes[i]] = 0
            frontier[nf] = seed_nodes[i]
            nf += 1
    if random_thr:
        thr = np.empty(n, np.float64)
        for u in range(n):
            thr[u] = 1.0 - uniform(rng)  # uniform on (0, 1]
    else:
        thr = thr_in
    return active_step, frontier, nf, thr


@njit(cache=True, parallel=True)
def _batch(  # type: ignore[no-untyped-def]
    seeds, n, seed_nodes, n_random, max_rounds, mech, p_uniform, use_w, random_thr, thr_in,
    indptr, indices, weights, in_deg, n_grid, keep_node,
):
    n_real = seeds.shape[0]
    size = np.zeros(n_real, np.int64)
    rounds = np.zeros(n_real, np.int64)
    reason = np.zeros(n_real, np.int64)
    series = np.zeros((n_real if n_grid > 0 else 1, max(n_grid, 1)), np.int64)
    node = np.full((n_real if keep_node else 1, n if keep_node else 1), np.nan, np.float32)
    for r in prange(n_real):
        rng = seed_state(seeds[r])
        active_step, frontier, nf, thr = _setup(n, seed_nodes, n_random, random_thr, thr_in, rng)
        nxt = np.empty(n, np.int64)
        cnt = np.zeros(n if mech == 1 else 1, np.int64)
        infl = np.zeros(n if mech == 2 else 1, np.float64)
        total = nf
        step = 0
        if n_grid > 0:
            series[r, 0] = total
        why = 0
        while nf > 0:
            if step >= max_rounds:
                why = 2
                break
            step += 1
            k = _round(frontier, nf, step, mech, p_uniform, use_w,
                       indptr, indices, weights, in_deg, thr, active_step, cnt, infl, nxt, rng)
            frontier, nxt = nxt, frontier
            nf = k
            total += k
            if k > 0:
                rounds[r] = step
            if step < n_grid:
                series[r, step] = total
        for g in range(step + 1, n_grid):
            series[r, g] = total
        size[r] = total
        reason[r] = why
        if keep_node:
            for u in range(n):
                if active_step[u] >= 0:
                    node[r, u] = active_step[u]
    return size, rounds, reason, series, node


@dataclass
class E2State:
    """Interactive state of one E2 realisation."""

    compiled: Compiled
    active_step: NDArray[np.int64]
    frontier: NDArray[np.int64]
    nxt: NDArray[np.int64]
    nf: int
    thr: NDArray[np.float64]
    cnt: NDArray[np.int64]
    infl: NDArray[np.float64]
    rng: NDArray[np.uint64]
    step: int = 0
    last_change: int = 0
    stop_reason: str | None = None


class MonotoneActivationEngine:
    """E2.  Executes :class:`ActivationRule` specs on static graphs."""

    code = "E2"

    default_max_steps = 10_000_000  # rounds; a cascade needs at most n_nodes rounds

    def compile(
        self, spec: ModelSpec, graph: StaticGraph, params: dict[str, Any], variant: str | None = None
    ) -> Compiled:
        rule = spec.rule_for(variant)
        if not isinstance(rule, ActivationRule):
            raise TypeError(f"E2 cannot execute rule kind {rule.kind!r}")
        if rule.topic_mix is not None:
            from .e2_topics import mixed_graph

            # topic-aware rules run on the graph that carries the item's link values
            graph = mixed_graph(spec, graph, params, rule)
        n = graph.n_nodes
        no_w = np.empty(0, np.float64)
        thr_in = np.empty(0, np.float64)
        random_thr = False
        p_uniform = 0.0
        use_w = False
        weights = no_w
        if rule.mechanism == "edge-weight-cutoff":
            mech = 3
            assert rule.cutoff is not None
            if graph.weights is None:
                raise ValueError(f"{spec.id} needs a weighted graph: the weight of a link is the "
                                 "proximity of the two nodes it joins")
            p_uniform = float(params[rule.cutoff])
            weights = graph.weights
        elif rule.mechanism == "edge-probability":
            mech = 0
            assert rule.probability is not None
            source = "uniform"
            if rule.probability_source_param is not None:
                source = str(params[rule.probability_source_param])
            if rule.topic_mix is not None:
                source = "edge-weights"
            if source == "edge-weights":
                if graph.weights is None:
                    raise ValueError("edge-weights requested as probabilities but the graph is unweighted")
                if np.any((graph.weights < 0) | (graph.weights > 1)):
                    raise ValueError("edge weights used as probabilities must lie in [0, 1]")
                use_w = True
                weights = graph.weights
            else:
                p_uniform = float(params[rule.probability])
        else:
            influence = rule.influence
            if influence == "parameter":
                assert rule.influence_param is not None
                influence = params[rule.influence_param]
            if rule.topic_mix is not None:
                influence = "edge-weight"
            if influence == "inverse-in-degree":
                mech = 1
            else:
                mech = 2
                if graph.weights is None:
                    raise ValueError("edge-weight influence needs a weighted graph")
                if np.any(graph.weights < 0):
                    raise ValueError("influence weights must be non-negative")
                tot_in = np.zeros(n)
                np.add.at(tot_in, graph.indices, graph.weights)
                if np.any(tot_in > 1.0 + 1e-9):
                    raise ValueError("the in-edge weights of every node must sum to at most 1")
                weights = graph.weights
            if rule.thresholds == "uniform01":
                random_thr = True
            else:
                assert rule.threshold_param is not None
                thr_in = np.broadcast_to(
                    np.asarray(params[rule.threshold_param], np.float64), (n,)
                ).copy()
                if rule.threshold_denominator_param is not None:
                    den = np.broadcast_to(
                        np.asarray(params[rule.threshold_denominator_param], np.float64), (n,))
                    if np.any(thr_in <= 0) or np.any(den <= 0):
                        raise ValueError(f"{rule.threshold_param} and {rule.threshold_denominator_param} "
                                         "must be greater than 0")
                    # Whether a node whose active fraction equals the ratio exactly activates
                    # must not depend on how the quotient happens to be rounded (0.06 / 0.2 is
                    # stored as slightly more than 3/10, 0.04 / 0.2 as slightly less than 1/5):
                    # the margin moves the stored threshold to the intended side.
                    ties_activate = (rule.threshold_tie_param is None
                                     or params[rule.threshold_tie_param] == rule.threshold_tie_activates)
                    thr_in = thr_in / den * (1.0 - RATIO_RTOL if ties_activate else 1.0 + RATIO_RTOL)
                elif rule.threshold_counts:
                    if np.any(thr_in < 1) or np.any(thr_in != np.floor(thr_in)):
                        raise ValueError(f"{rule.threshold_param} is a number of active neighbours: "
                                         "whole numbers of at least 1")
                elif np.any(thr_in <= 0) or np.any(thr_in > 1):
                    raise ValueError("thresholds must lie in (0, 1]")
        # with count thresholds the kernel's share (count / in-degree) is the count itself
        in_deg = np.ones(n, np.int64) if rule.threshold_counts else graph.in_degree.astype(np.int64)
        data = {
            "mech": mech, "p_uniform": p_uniform, "use_w": use_w, "random_thr": random_thr,
            "thr_in": thr_in, "weights": weights, "in_deg": in_deg,
            "with_neighbours": (rule.seed_neighbours_param is not None
                                and params[rule.seed_neighbours_param] == rule.seed_neighbours_value),
        }
        return Compiled(spec, graph, params, data, rule)

    @staticmethod
    def _neighbourhoods(compiled: Compiled, init: InitSpec, seed: int) -> NDArray[np.int64]:
        """The initially chosen nodes of one realisation together with all the nodes they
        have a link to.  In ``random`` mode the nodes are drawn from a NumPy generator
        seeded with the realisation's seed, the same for a single run and inside an ensemble."""
        g = compiled.graph
        n = g.n_nodes
        if init.mode == "random":
            if init.count > n:
                raise ValueError("more seed nodes than nodes")
            chosen = np.random.Generator(np.random.PCG64(int(seed))).choice(n, size=init.count, replace=False)
        elif init.mode == "nodes":
            chosen = check_nodes(init.nodes, n)
        else:
            raise ValueError(f"E2 does not support init mode {init.mode!r}")
        around = [g.indices[g.indptr[u]:g.indptr[u + 1]] for u in chosen]
        return np.unique(np.concatenate([np.asarray(chosen, np.int64), *around])).astype(np.int64)

    @staticmethod
    def _seeding(compiled: Compiled, init: InitSpec) -> tuple[NDArray[np.int64], int]:
        n = compiled.graph.n_nodes
        if init.mode == "random":
            if init.count > n:
                raise ValueError("more seed nodes than nodes")
            return np.empty(0, np.int64), init.count
        if init.mode == "nodes":
            return check_nodes(init.nodes, n), 0
        raise ValueError(f"E2 does not support init mode {init.mode!r}")

    def initialise(self, compiled: Compiled, init: InitSpec, seed: int) -> E2State:
        d = compiled.data
        n = compiled.graph.n_nodes
        nodes, n_random = self._seeding(compiled, init)
        if d["with_neighbours"]:
            nodes, n_random = self._neighbourhoods(compiled, init, seed), 0
        rng = seed_state(np.uint64(seed))
        active_step, frontier, nf, thr = _setup(n, nodes, n_random, d["random_thr"], d["thr_in"], rng)
        return E2State(
            compiled, active_step, frontier, np.empty(n, np.int64), int(nf), thr,
            np.zeros(n if d["mech"] == 1 else 1, np.int64),
            np.zeros(n if d["mech"] == 2 else 1, np.float64), rng,
        )

    def advance(self, state: E2State, stop: StopSpec) -> str:
        d = state.compiled.data
        g = state.compiled.graph
        limit = self.default_max_steps if stop.max_steps is None else stop.max_steps
        if stop.max_time is not None:
            limit = min(limit, int(stop.max_time))
        why = 0
        while state.nf > 0:
            if state.step >= limit:
                why = 2
                break
            state.step += 1
            k = _round(
                state.frontier, state.nf, state.step, d["mech"], d["p_uniform"], d["use_w"],
                g.indptr, g.indices, d["weights"], d["in_deg"], state.thr,
                state.active_step, state.cnt, state.infl, state.nxt, state.rng,
            )
            state.frontier, state.nxt = state.nxt, state.frontier
            state.nf = int(k)
            if k > 0:
                state.last_change = state.step
        state.stop_reason = STOP_REASONS[why]
        return state.stop_reason

    def finished(self, state: E2State) -> bool:
        return state.nf == 0

    def observe(self, state: E2State) -> dict[str, Any]:
        return {
            "time": float(state.step),
            "active_step": state.active_step.copy(),
            "n_active": int(np.count_nonzero(state.active_step >= 0)),
            "duration": state.last_change,
        }

    def run_batch(
        self,
        compiled: Compiled,
        init: InitSpec,
        seeds: NDArray[np.uint64],
        stop: StopSpec,
        *,
        n_grid: int = 0,
        keep_series: bool = False,
        keep_node_times: bool = False,
    ) -> BatchOutput:
        d = compiled.data
        g = compiled.graph
        nodes, n_random = self._seeding(compiled, init)
        limit = self.default_max_steps if stop.max_steps is None else stop.max_steps
        if stop.max_time is not None:
            limit = min(limit, int(stop.max_time))
        grid = n_grid if keep_series else 0

        def batch(some: NDArray[np.uint64], start: NDArray[np.int64], n_start: int) -> tuple[Any, ...]:
            out: tuple[Any, ...] = _batch(
                some, g.n_nodes, start, n_start, limit, d["mech"],
                d["p_uniform"], d["use_w"], d["random_thr"], d["thr_in"],
                g.indptr, g.indices, d["weights"], d["in_deg"], grid, keep_node_times,
            )
            return out

        all_seeds = np.asarray(seeds, np.uint64)
        if d["with_neighbours"] and all_seeds.size:
            # the neighbourhoods differ between realisations, so each is its own call
            parts = [batch(all_seeds[i:i + 1], self._neighbourhoods(compiled, init, int(all_seeds[i])), 0)
                     for i in range(all_seeds.size)]
            size, rounds, reason, series, node = (np.concatenate([p[j] for p in parts]) for j in range(5))
        else:
            size, rounds, reason, series, node = batch(all_seeds, nodes, n_random)
        return BatchOutput(
            scalars={"cascade_size": size, "duration": rounds},
            stop_reason=reason,
            t=np.arange(grid, dtype=np.float64) if keep_series else None,
            series={"active": series} if keep_series else None,
            node={"first_activation_time": node} if keep_node_times else None,
        )
