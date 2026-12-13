"""Engine E1, epidemic with two levels of mixing: local contacts within a
group (or with graph neighbours) and global contacts with everyone.

Executes :class:`~unde.spec.TwoLevelMixingRule` specs (Ball, Mollison,
Scalia-Tomba 1997, Sec. 3.1) in continuous time and exactly, event by event.

Every individual is susceptible (S), infective (I) or removed (R).  When an
individual is infected it draws the length T of its infectious period.  While
infective it contacts each local neighbour at the points of a Poisson process
of rate ``local_rate`` and each other individual of the population at the
points of a Poisson process of rate ``global_rate`` / N; a contact infects a
susceptible.  Only the first contact of a pair can matter, because a
contacted individual is never susceptible again, so the engine draws for each
pair whether a contact happens within T and, if so, when:

* local: an exponential time with rate ``local_rate``, kept if it is below T;
* global: the number of other individuals contacted is binomial with N - 1
  trials and probability 1 - exp(-``global_rate`` T / N); they are chosen
  uniformly without repetition and each is contacted after an exponential
  time with rate ``global_rate`` / N conditioned to be below T.

The pending contacts and removals are kept in a heap.  The local neighbours
are the other members of the individual's group on a hypergraph in which
every node belongs to exactly one group (households), or the neighbours in a
static undirected graph (overlapping neighbourhoods such as the source's
ring).  A run ends when nobody is infective.  It is cut into steps of a
quarter of the mean infectious period.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .. import analytic_points as results
from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TwoLevelMixingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

_S, _I, _R = 0, 1, 2
_REMOVAL, _LOCAL, _GLOBAL = 0, 1, 2

#: steps per mean infectious period
STEPS_PER_PERIOD = 4


class TwoLevelMixingEngine(SteppedEngine):
    """Engine E1 for the epidemic with local and global contacts (see the
    module docstring)."""

    code = "E1"
    default_max_steps = 1_000_000
    time_label = "Time"
    substrate_kinds = ("higher-order", "static")
    init_modes = ("random", "nodes")
    #: a run ends with "size-limit" rather than hold more pending contacts than this
    pending_limit = 5_000_000

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TwoLevelMixingRule)
        for name in (rule.local_rate, rule.global_rate):
            if float(params[name]) < 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        for name in (rule.period_mean, rule.period_shape):
            if not float(params[name]) > 0.0:
                raise ValueError(f"{spec.id}: {name} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TwoLevelMixingRule)
        n = graph.n_nodes
        if n < 2:
            raise ValueError(f"{spec.id}: the population needs at least two individuals")
        data: dict[str, Any] = {
            "local": float(params[rule.local_rate]), "global": float(params[rule.global_rate]),
            "period": str(params[rule.period]), "mean": float(params[rule.period_mean]),
            "shape": float(params[rule.period_shape]), "grouped": graph.kind == "higher-order",
            "threshold": math.nan, "expected_fraction": math.nan, "outbreak_probability": math.nan,
        }
        if data["grouped"]:
            if not graph.is_partition():
                raise ValueError(f"{spec.id}: every node must belong to exactly one group "
                                 "(build the hypergraph with 'gatherings' or 'equal_groups')")
            group = np.empty(n, np.int64)
            group[graph.edge_nodes] = np.repeat(np.arange(graph.n_edges), graph.sizes)
            data.update(group=group, ptr=np.asarray(graph.edge_ptr, np.int64),
                        members=np.asarray(graph.edge_nodes, np.int64), n_groups=int(graph.n_edges))
            sizes = np.asarray(graph.sizes, np.int64)
            if int(sizes.max()) <= results.HOUSEHOLD_SIZE_LIMIT:
                # pi_n: the fraction of individuals who live in a group of size n
                shares = np.bincount(sizes, weights=sizes.astype(np.float64))[1:] / n
                args = (shares, data["period"], data["mean"], data["shape"])
                data["threshold"] = results.two_level_threshold(data["local"], data["global"], *args)
                data["expected_fraction"] = results.two_level_final_fraction(
                    data["local"], data["global"], *args)
                data["outbreak_probability"] = results.two_level_outbreak_probability(
                    data["local"], data["global"], *args)
        else:
            if graph.weights is not None:
                raise ValueError(f"{spec.id}: {spec.name} has one local rate for every pair of "
                                 "neighbours; use a network without link weights")
            data.update(ptr=np.asarray(graph.indptr, np.int64), members=np.asarray(graph.indices, np.int64))
        return data

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, TwoLevelMixingRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    # ---- the process -------------------------------------------------------
    @staticmethod
    def _period(c: dict[str, Any], rng: np.random.Generator) -> float:
        if c["period"] == "exponential":
            return float(rng.exponential(c["mean"]))
        if c["period"] == "gamma":
            return float(rng.gamma(c["shape"], c["mean"] / c["shape"]))
        return float(c["mean"])

    @staticmethod
    def _neighbours(c: dict[str, Any], node: int) -> NDArray[np.int64]:
        if c["grouped"]:
            g = int(c["group"][node])
            members: NDArray[np.int64] = c["members"][c["ptr"][g]:c["ptr"][g + 1]]
            others: NDArray[np.int64] = members[members != node]
            return others
        out: NDArray[np.int64] = c["members"][c["ptr"][node]:c["ptr"][node + 1]]
        return out

    def _infect(self, state: SteppedState, node: int, t: float, how: int) -> None:
        """``node`` becomes infective at time ``t``: schedule its removal and
        the first contact of every pair that has one within its period."""
        c, d = state.compiled.data, state.data
        rng: np.random.Generator = d["rng"]
        codes = state.codes
        assert codes is not None
        n = codes.size
        codes[node] = _I
        d["counts"][_S] -= 1
        d["counts"][_I] += 1
        d["infected_at"][node] = t
        d["by"][how] += 1
        if c["grouped"]:
            d["cases"][c["group"][node]] += 1
        span = self._period(c, rng)
        d["severity"] += span
        heap: list[tuple[float, int, int, int]] = d["heap"]
        d["seq"] += 1
        heapq.heappush(heap, (t + span, d["seq"], _REMOVAL, node))
        if span <= 0.0:
            return
        if c["local"] > 0.0:
            near = self._neighbours(c, node)
            near = near[codes[near] == _S]
            if near.size:
                wait = rng.exponential(1.0 / c["local"], near.size)
                for j, w in zip(near[wait < span].tolist(), wait[wait < span].tolist(), strict=True):
                    d["seq"] += 1
                    heapq.heappush(heap, (t + w, d["seq"], _LOCAL, j))
        if c["global"] > 0.0:
            rate = c["global"] / n
            reach = -math.expm1(-rate * span)  # probability that a given other individual is contacted
            k = int(rng.binomial(n - 1, reach))
            if k:
                # k distinct individuals other than ``node``, uniformly
                if 4 * k < n:
                    picked: set[int] = set()
                    while len(picked) < k:
                        picked.update(rng.integers(0, n - 1, k - len(picked)).tolist())
                    targets = np.fromiter(picked, np.int64, k)
                else:
                    targets = rng.permutation(n - 1)[:k].astype(np.int64)
                targets += targets >= node
                # an exponential time with this rate, given that it is below ``span``
                wait = -np.log1p(-rng.random(k) * reach) / rate
                open_ = codes[targets] == _S
                for j, w in zip(targets[open_].tolist(), wait[open_].tolist(), strict=True):
                    d["seq"] += 1
                    heapq.heappush(heap, (t + w, d["seq"], _GLOBAL, j))

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        rng = generator(state.seed)
        nodes = choose_nodes(init, n, rng)
        if not nodes.size:
            raise ValueError("at least one individual must be infected at the start")
        state.codes = np.zeros(n, np.int8)
        state.data.update(rng=rng, heap=[], seq=0, counts=[n, 0, 0], by=[0, 0, 0],
                          infected_at=np.full(n, np.nan), severity=0.0, last_event=0.0,
                          n_initial=int(nodes.size),
                          cases=np.zeros(c["n_groups"], np.int64) if c["grouped"] else None)
        for node in nodes.tolist():
            self._infect(state, int(node), 0.0, _REMOVAL)

    def _row(self, state: SteppedState) -> list[float]:
        return [float(v) for v in state.data["counts"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        codes = state.codes
        assert codes is not None
        heap: list[tuple[float, int, int, int]] = d["heap"]
        end = state.time + c["mean"] / STEPS_PER_PERIOD
        if stop.max_time is not None:
            end = min(end, float(stop.max_time))
        while heap and heap[0][0] <= end:
            t, _, what, node = heapq.heappop(heap)
            if what == _REMOVAL:
                codes[node] = _R
                d["counts"][_I] -= 1
                d["counts"][_R] += 1
                d["last_event"] = t
            elif codes[node] == _S:
                self._infect(state, node, t, what)
                d["last_event"] = t
                if len(heap) > self.pending_limit:
                    state.time = t
                    return "size-limit"
        if d["counts"][_I] == 0:
            state.time = float(d["last_event"])
            return "absorbed"
        state.time = end
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        ever = n - d["counts"][_S]
        at_risk = n - d["n_initial"]
        out: dict[str, Any] = {
            "n_nodes": int(n), "final_size": int(ever),
            "attack_fraction": float((ever - d["n_initial"]) / at_risk) if at_risk else math.nan,
            "local_infections": int(d["by"][_LOCAL]), "global_infections": int(d["by"][_GLOBAL]),
            "severity": float(d["severity"]), "duration": float(d["last_event"]),
            "threshold": float(c["threshold"]), "expected_fraction": float(c["expected_fraction"]),
            "outbreak_probability": float(c["outbreak_probability"]),
        }
        if c["grouped"]:
            out["groups_infected"] = int(np.count_nonzero(d["cases"]))
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "infection_time": state.data["infected_at"].copy()}
