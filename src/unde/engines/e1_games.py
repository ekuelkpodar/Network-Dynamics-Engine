"""Engine E1, matrix games: every node plays one matrix game with each of its
neighbours and changes its strategy by a learning procedure.

Executes :class:`~unde.spec.MatrixGameRule` specs on an undirected
:class:`~unde.substrates.static.StaticGraph` without link weights.  It shares
the engine code E1 with the other discrete-state engines;
:func:`unde.engines.engine_for` picks the implementation from the kind of rule.

The game.  ``G[v, w]`` is what a player using strategy ``v`` gets from one
neighbour using ``w``.  A node uses one strategy against all its neighbours
and its payoff is the sum over them.  The kernels keep, for every node, the
number of its neighbours on each strategy, so the payoff of every strategy of
a node costs K x K operations whatever the number of its neighbours.

``log-linear`` procedure (continuous time).  Every node revises at the moments
of its own Poisson stream of rate 1.  The kernel draws the exponential waiting
time to the next revision of the merged stream (rate N) and the node uniformly
at random; the node then takes strategy ``v`` with probability proportional to
``exp(beta * payoff of v)``, its own current strategy included.  This is an
exact simulation of the Markov process.  A run is cut into steps of one unit
of time; because waiting times are exponential, the revision pending at the
end of a step can be forgotten and drawn again.

``regret-matching`` procedure (discrete periods, all nodes at once).  For
every node the kernel keeps the K x K sums ``D[j, k]`` over the periods in
which the node played ``j`` of (payoff ``k`` would have given) - (payoff ``j``
gave), the other nodes' play being what it was.  After ``t`` periods a node
that last played ``j`` moves to ``k`` with probability
``max(D[j, k], 0) / (t * mu)`` and repeats ``j`` otherwise.  One step is one
period: the play of the period is added to the sums, then all nodes draw
their next strategy from the sums.  The run is *absorbed* when no node has a
positive sum from its current strategy and no node could gain by changing
alone (a pure equilibrium): from then on the sums from the current strategies
can only fall, so nobody ever moves again.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import MatrixGameRule, ModelSpec
from .base import Compiled
from .rng import exponential, randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: indices into the kernels' integer counters
REVISIONS, CHANGES = range(2)


@njit(cache=True, nogil=True)
def _count_neighbours(indptr, indices, codes, cnt):  # type: ignore[no-untyped-def]
    """cnt[i, w] = number of neighbours of node i on strategy w."""
    cnt[:, :] = 0
    for i in range(codes.shape[0]):
        for j in range(indptr[i], indptr[i + 1]):
            cnt[i, codes[indices[j]]] += 1


@njit(cache=True, nogil=True)
def _revise(indptr, indices, codes, cnt, tally, occupancy, ic, payoff, beta, rng, t, t_end):  # type: ignore[no-untyped-def]
    """Log-linear revisions from time ``t`` to ``t_end``."""
    n = codes.shape[0]
    k = payoff.shape[0]
    u = np.empty(k, np.float64)
    while True:
        t_next = t + exponential(rng, float(n))
        if t_next >= t_end:
            for v in range(k):
                occupancy[v] += tally[v] * (t_end - t)
            return
        for v in range(k):
            occupancy[v] += tally[v] * (t_next - t)
        t = t_next
        i = randint(rng, n)
        best = -math.inf
        for v in range(k):
            s = 0.0
            for w in range(k):
                s += payoff[v, w] * cnt[i, w]
            u[v] = s
            if s > best:
                best = s
        total = 0.0
        for v in range(k):
            u[v] = math.exp(beta * (u[v] - best))
            total += u[v]
        x = uniform(rng) * total
        new = k - 1
        acc = 0.0
        for v in range(k):
            acc += u[v]
            if x < acc:
                new = v
                break
        ic[REVISIONS] += 1
        old = codes[i]
        if new != old:
            ic[CHANGES] += 1
            codes[i] = new
            tally[old] -= 1
            tally[new] += 1
            for j in range(indptr[i], indptr[i + 1]):
                cnt[indices[j], old] -= 1
                cnt[indices[j], new] += 1


@njit(cache=True, nogil=True)
def _period(indptr, indices, codes, cnt, tally, occupancy, ic, payoff, sums, mu, rng, done, nxt):  # type: ignore[no-untyped-def]
    """One period of regret matching.  ``done`` periods are already in
    ``sums``.  Returns the largest regret after this period and whether play
    can never change again."""
    n = codes.shape[0]
    k = payoff.shape[0]
    t = done + 1
    u = np.empty(k, np.float64)
    equilibrium = True
    anyone_may_move = False
    worst = 0.0
    for v in range(k):
        occupancy[v] += tally[v]
    for i in range(n):
        for v in range(k):
            s = 0.0
            for w in range(k):
                s += payoff[v, w] * cnt[i, w]
            u[v] = s
        j = codes[i]
        for v in range(k):
            sums[i, j, v] += u[v] - u[j]
            if u[v] > u[j]:
                equilibrium = False
        for a in range(k):
            for b in range(k):
                if sums[i, a, b] > worst:
                    worst = sums[i, a, b]
        x = uniform(rng) * mu * t
        new = j
        acc = 0.0
        for v in range(k):
            r = sums[i, j, v]
            if v != j and r > 0.0:
                anyone_may_move = True
                acc += r
                if new == j and x < acc:
                    new = v
        nxt[i] = new
    for i in range(n):
        if nxt[i] != codes[i]:
            ic[CHANGES] += 1
            tally[codes[i]] -= 1
            tally[nxt[i]] += 1
            codes[i] = nxt[i]
    ic[REVISIONS] += n
    _count_neighbours(indptr, indices, codes, cnt)
    return worst / t, equilibrium and not anyone_may_move


def payoff_matrix(spec: ModelSpec, name: str, value: Any) -> NDArray[np.float64]:
    """The K x K payoff matrix written row by row in a vector parameter."""
    flat = np.atleast_1d(np.asarray(value, np.float64))
    k = round(math.sqrt(flat.size))
    if flat.ndim != 1 or k * k != flat.size or k < 2:
        raise ValueError(f"{spec.id}: {name} must list a square payoff matrix row by row "
                         "(4 numbers for two strategies, 9 for three, ...)")
    return np.ascontiguousarray(flat.reshape(k, k))


def largest_gain(payoff: NDArray[np.float64]) -> float:
    """The largest payoff difference between two strategies against the same
    strategy of one neighbour."""
    return float((payoff.max(axis=0) - payoff.min(axis=0)).max())


class MatrixGameEngine(SteppedEngine):
    """Engine E1 for matrix games on a network (see the module docstring)."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Time"
    threaded = True
    substrate_kinds = ("static",)
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, MatrixGameRule)
        payoff_matrix(spec, rule.payoffs, params[rule.payoffs])
        if rule.procedure == "log-linear":
            if float(params[rule.sensitivity]) < 0.0:
                raise ValueError(f"{spec.id}: {rule.sensitivity} must not be negative")
        elif not float(params[rule.inertia]) > 1.0:
            raise ValueError(f"{spec.id}: {rule.inertia} must be greater than 1 (at 1 or below a "
                             "player could be certain to change strategy, which the procedure excludes)")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, MatrixGameRule)
        n = graph.n_nodes
        if n < 1:
            raise ValueError(f"{spec.id}: the network has no nodes")
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(a node gets the same game from every neighbour)")
        payoff = payoff_matrix(spec, rule.payoffs, params[rule.payoffs])
        k = payoff.shape[0]
        names = rule.states if k == len(rule.states) else tuple(f"strategy {v}" for v in range(k))
        degree = np.diff(graph.indptr).astype(np.int64)
        data: dict[str, Any] = {
            "indptr": np.ascontiguousarray(graph.indptr, np.int64),
            "indices": np.ascontiguousarray(graph.indices, np.int64),
            "payoff": payoff, "k": k, "names": names, "uniform": params[rule.start] == "uniform",
            "regret": rule.procedure == "regret-matching",
        }
        if rule.procedure == "log-linear":
            data["beta"] = float(params[rule.sensitivity])
        else:
            bound = (k - 1) * float(degree.max()) * largest_gain(payoff)
            # with no links or equal payoffs nobody ever has a regret; any positive value serves
            data["mu"] = float(params[rule.inertia]) * bound if bound > 0.0 else 1.0
        return data

    def requires_max_time(self, rule: Any) -> bool:
        """Log-linear revision has no state the run can end in."""
        return isinstance(rule, MatrixGameRule) and rule.procedure == "log-linear"

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, MatrixGameRule)
        return rule.states

    def states(self, compiled: Compiled) -> tuple[str, ...]:
        names: tuple[str, ...] = compiled.data["names"]
        return names

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        extra = ("largest regret",) if compiled.data["regret"] else ()
        return (*self.states(compiled), "average payoff per node", *extra)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, k = state.compiled.graph.n_nodes, c["k"]
        rng = generator(state.seed)
        if c["uniform"]:
            codes = rng.integers(0, k, n).astype(np.int8)
        else:
            codes = np.zeros(n, np.int8)
            codes[choose_nodes(init, n, rng)] = 1
        cnt = np.zeros((n, k), np.int64)
        _count_neighbours(c["indptr"], c["indices"], codes, cnt)
        state.codes = codes
        state.data.update(
            cnt=cnt, tally=np.bincount(codes, minlength=k).astype(np.int64),
            occupancy=np.zeros(k, np.float64), ic=np.zeros(2, np.int64),
            rng=seed_state(np.uint64(rng.integers(0, 2**63))), initial=codes.copy(),
            regret=0.0, settled_at=None, periods=0)
        if c["regret"]:
            state.data.update(sums=np.zeros((n, k, k), np.float64), nxt=np.zeros(n, np.int8))

    def _average_payoff(self, state: SteppedState) -> float:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        return float((c["payoff"][state.codes] * d["cnt"]).sum()) / state.codes.size

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        row = [float(x) for x in d["tally"]] + [self._average_payoff(state)]
        if state.compiled.data["regret"]:
            row.append(float(d["regret"]))
        return row

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        if c["regret"]:
            if d["settled_at"] is not None:
                return "absorbed"
            worst, settled = _period(c["indptr"], c["indices"], state.codes, d["cnt"], d["tally"],
                                     d["occupancy"], d["ic"], c["payoff"], d["sums"], c["mu"], d["rng"],
                                     d["periods"], d["nxt"])
            d["periods"] += 1
            state.time = float(d["periods"])
            d["regret"] = float(worst)
            if settled:
                d["settled_at"] = state.time
                return "absorbed"
            return None
        t_end = state.time + 1.0
        if stop.max_time is not None:
            t_end = min(t_end, float(stop.max_time))
        _revise(c["indptr"], c["indices"], state.codes, d["cnt"], d["tally"], d["occupancy"], d["ic"],
                c["payoff"], c["beta"], d["rng"], state.time, t_end)
        state.time = t_end
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        out: dict[str, Any] = {"n_nodes": n, "n_strategies": int(c["k"]), "duration": float(state.time),
                               "changes": int(d["ic"][CHANGES]),
                               "average_payoff": self._average_payoff(state)}
        # node-time already accounted in the occupancy sums
        weight = n * state.time
        for v, name in enumerate(c["names"]):
            label = name.replace(" ", "_")
            out[f"final_{label}"] = int(d["tally"][v])
            out[f"time_share_{label}"] = float(d["occupancy"][v] / weight) if weight > 0 else float("nan")
        if c["regret"]:
            done = d["settled_at"] is not None
            out.update(periods=int(d["periods"]), largest_regret=float(d["regret"]), settled=int(done),
                       settled_period=float(d["settled_at"]) if done else float("nan"))
        else:
            out["revisions"] = int(d["ic"][REVISIONS])
        return out

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}
