"""Engine E1, two models of selection in a finite population: the Moran
process on a graph and indirect reciprocity by image scoring.

:class:`GraphSelectionEngine` executes :class:`~unde.spec.GraphSelectionRule`,
the process of Lieberman, Hauert and Nowak (2005).  Every node holds one
individual, a resident (fitness 1) or a mutant (fitness r).  In an elementary
event one individual reproduces and its offspring replaces the individual on
a node its own node links to.  The kernel keeps, for every node, the weight
with which its individual is chosen (its fitness, times the weight of its
outgoing links when links rather than individuals are chosen) in a binary
indexed tree, so that choosing the parent and updating after a replacement
both cost a number of operations proportional to log N.  The tree is rebuilt
from the node states at the start of every step, so rounding does not build
up.  One step is N elementary events (one unit of time).  The run is
*absorbed* when all nodes hold the same type.

:class:`ImageScoringEngine` executes :class:`~unde.spec.ImageScoringRule`,
the model of Nowak and Sigmund (1998).  There is no network: the source draws
donor and recipient at random from the whole population.  One step is one
generation (all interactions, then reproduction with mutation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import GraphSelectionRule, ImageScoringRule, ModelSpec
from .base import STOP_REASONS, Compiled
from .rng import randint, seed_state, uniform
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: indices into the kernel's integer counters of the graph process
N_MUTANT, EVENTS, CHANGES = range(3)

#: most agents of an image-scoring population
MOST_AGENTS = 100_000
#: most agents when every agent keeps its own record of the others (n x n numbers)
MOST_AGENTS_RECORDS = 5_000
#: most interactions per generation
MOST_INTERACTIONS = 20_000_000
#: most record updates per generation (interactions x agents) with onlookers
MOST_RECORD_UPDATES = 500_000_000


# ------------------------------------------------------------ graph process
@njit(cache=True, nogil=True)
def _tree_build(tree, value):  # type: ignore[no-untyped-def]
    """Fill a binary indexed tree (1-based, ``tree[0]`` unused) from ``value``."""
    n = value.shape[0]
    for i in range(1, n + 1):
        tree[i] = value[i - 1]
    for i in range(1, n + 1):
        parent = i + (i & -i)
        if parent <= n:
            tree[parent] += tree[i]


@njit(cache=True, nogil=True)
def _tree_add(tree, i, delta):  # type: ignore[no-untyped-def]
    i += 1
    n = tree.shape[0]
    while i < n:
        tree[i] += delta
        i += i & -i


@njit(cache=True, nogil=True)
def _tree_find(tree, target, top):  # type: ignore[no-untyped-def]
    """Index of the first entry at which the running sum exceeds ``target``."""
    pos = 0
    step = top
    n = tree.shape[0]
    while step > 0:
        nxt = pos + step
        if nxt < n and tree[nxt] <= target:
            pos = nxt
            target -= tree[nxt]
        step >>= 1
    return pos


@njit(cache=True, nogil=True)
def _reproduce(indptr, indices, cum, weighted, codes, chosen, fitness, value, tree, top, total,  # type: ignore[no-untyped-def]
               ic, rng, events):
    """Do up to ``events`` elementary events; returns whether one type holds every node."""
    n = codes.shape[0]
    for _ in range(events):
        if ic[N_MUTANT] == 0 or ic[N_MUTANT] == n:
            return True
        ic[EVENTS] += 1
        i = _tree_find(tree, uniform(rng) * total[0], top)
        if i >= n:
            i = n - 1
        lo, hi = indptr[i], indptr[i + 1]
        if hi == lo:
            continue  # nowhere to place the offspring
        if weighted:
            x = uniform(rng) * cum[hi - 1]
            a, b = lo, hi - 1
            while a < b:
                mid = (a + b) // 2
                if cum[mid] > x:
                    b = mid
                else:
                    a = mid + 1
            e = a
        else:
            e = lo + randint(rng, hi - lo)
        j = indices[e]
        if codes[j] != codes[i]:
            codes[j] = codes[i]
            new = chosen[j] * (fitness if codes[j] == 1 else 1.0)
            _tree_add(tree, j, new - value[j])
            total[0] += new - value[j]
            value[j] = new
            ic[N_MUTANT] += 1 if codes[j] == 1 else -1
            ic[CHANGES] += 1
    return ic[N_MUTANT] == 0 or ic[N_MUTANT] == n


@njit(cache=True, nogil=True)
def _refresh(codes, chosen, fitness, value, tree, total):  # type: ignore[no-untyped-def]
    """Recompute every node's weight, their sum and the tree from the node states."""
    whole = 0.0
    for i in range(codes.shape[0]):
        value[i] = chosen[i] * (fitness if codes[i] == 1 else 1.0)
        whole += value[i]
    total[0] = whole
    _tree_build(tree, value)


@njit(cache=True, nogil=True)
def _generations(indptr, indices, cum, weighted, codes, chosen, fitness, value, tree, top, total,  # type: ignore[no-untyped-def]
                 ic, rng, most):
    """Up to ``most`` steps of N events each, exactly as the engine does them
    one at a time.  Returns (steps done, whether one type holds every node)."""
    n = codes.shape[0]
    for done in range(most):
        _refresh(codes, chosen, fitness, value, tree, total)
        if _reproduce(indptr, indices, cum, weighted, codes, chosen, fitness, value, tree, top, total,
                      ic, rng, n):
            return done + 1, True
    return most, False


class GraphSelectionEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.GraphSelectionRule`.  The initial nodes hold the mutant."""

    code = "E1"
    default_max_steps = 100_000
    time_label = "Generations"
    threaded = True
    substrate_kinds = ("static",)
    allow_directed = True
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, GraphSelectionRule)
        if not float(params[rule.fitness]) > 0.0:
            raise ValueError(f"{spec.id}: {rule.fitness} must be greater than 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, GraphSelectionRule)
        n = graph.n_nodes
        if n < 2:
            raise ValueError(f"{spec.id}: the network needs at least two nodes")
        indptr = np.ascontiguousarray(graph.indptr, np.int64)
        weighted = graph.weights is not None
        if weighted:
            w = np.asarray(graph.weights, np.float64)
            if np.any(w < 0.0) or not np.all(np.isfinite(w)):
                raise ValueError(f"{spec.id}: link weights must be finite and not negative")
            # running sum of the weights within each row
            total = np.cumsum(w)
            before = np.concatenate([[0.0], total])[indptr[:-1]]
            cum = total - np.repeat(before, np.diff(indptr))
            strength = np.bincount(np.repeat(np.arange(n), np.diff(indptr)), weights=w, minlength=n)
        else:
            cum = np.zeros(1)
            strength = np.diff(indptr).astype(np.float64)
        update = str(params[rule.update])
        chosen = np.ones(n) if update == "vertex" else strength
        if not chosen.sum() > 0.0:
            raise ValueError(f"{spec.id}: the network has no links")
        top = 1
        while top * 2 <= n:
            top *= 2
        return {"indptr": indptr, "indices": np.ascontiguousarray(graph.indices, np.int64),
                "cum": np.ascontiguousarray(cum), "weighted": weighted, "chosen": chosen,
                "fitness": float(params[rule.fitness]), "top": top}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, GraphSelectionRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, generator(state.seed))] = 1
        ic = np.zeros(3, np.int64)
        ic[N_MUTANT] = int(codes.sum())
        state.codes = codes
        state.data.update(ic=ic, rng=seed_state(np.uint64(state.seed)), initial=codes.copy(),
                          value=np.zeros(n), tree=np.zeros(n + 1), total=np.zeros(1), absorbed_at=None)

    def _row(self, state: SteppedState) -> list[float]:
        mutants = int(state.data["ic"][N_MUTANT])
        return [float(state.compiled.graph.n_nodes - mutants), float(mutants)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        ic = d["ic"]
        events = n
        if stop.max_time is not None:
            # whole elementary events only: the last one at or before max_time
            events = min(n, int(np.floor(float(stop.max_time) * n + 1e-9)) - int(ic[EVENTS]))
            if events <= 0:
                state.time = float(stop.max_time)
                return "time-limit"
        assert state.codes is not None
        _refresh(state.codes, c["chosen"], c["fitness"], d["value"], d["tree"], d["total"])
        done = _reproduce(c["indptr"], c["indices"], c["cum"], c["weighted"], state.codes, c["chosen"],
                          c["fitness"], d["value"], d["tree"], c["top"], d["total"], ic, d["rng"], events)
        state.time = float(ic[EVENTS]) / n
        if done:
            d["absorbed_at"] = state.time
            return "absorbed"
        return None

    def _one(self, compiled: Compiled, init: InitSpec, seed: int, stop: StopSpec) -> tuple[dict[str, Any], int]:
        """One realisation of an ensemble.  Without a time limit all steps are
        done inside the kernel (same events as the step-by-step run, without
        its per-step bookkeeping, which dominates on small networks)."""
        if stop.max_time is not None:
            return super()._one(compiled, init, seed, stop)
        state = self.initialise(compiled, init, seed)
        c, d = compiled.data, state.data
        limit = self.default_max_steps if stop.max_steps is None else int(stop.max_steps)
        assert state.codes is not None
        steps, done = _generations(c["indptr"], c["indices"], c["cum"], c["weighted"], state.codes,
                                   c["chosen"], c["fitness"], d["value"], d["tree"], c["top"],
                                   d["total"], d["ic"], d["rng"], max(limit, 0))
        state.step = int(steps)
        state.time = float(d["ic"][EVENTS]) / compiled.graph.n_nodes
        if done:
            d["absorbed_at"] = state.time
        state.stop_reason = "absorbed" if done else "step-limit"
        return self.scalars(state), STOP_REASONS.index(state.stop_reason)

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        resident, mutant = (s.replace(" ", "_") for s in state.compiled.rule.states)
        n = state.compiled.graph.n_nodes
        mutants = int(d["ic"][N_MUTANT])
        done = d["absorbed_at"] is not None
        return {"n_nodes": n, f"final_{mutant}": mutants, f"final_{resident}": n - mutants,
                "fixed": int(mutants == n), "extinct": int(mutants == 0),
                "initial_mutants": int(d["initial"].sum()),
                "events": int(d["ic"][EVENTS]), "replacements": int(d["ic"][CHANGES]),
                "duration": float(state.time),
                "absorbed_time": float(d["absorbed_at"]) if done else float("nan")}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"]}


# ------------------------------------------------------------ image scoring
@njit(cache=True, nogil=True)
def _generation(k, score, record, payoff, cum, child, counts, rng, interactions, benefit, cost,  # type: ignore[no-untyped-def]
                baseline, both, mutation, limit, public, p_look):
    """One generation.  Returns (acts of help, total payoff before reproduction)."""
    n = k.shape[0]
    payoff[:] = 0.0
    if public:
        score[:] = 0
    else:
        record[:, :] = 0
    helped = 0
    for _ in range(interactions):
        donor = randint(rng, n)
        other = randint(rng, n - 1)
        if other >= donor:
            other += 1
        seen = score[other] if public else record[other, donor]
        if k[donor] <= seen:
            payoff[donor] -= cost
            payoff[other] += benefit
            helped += 1
            move = 1
        else:
            move = -1
        payoff[donor] += baseline
        if both:
            payoff[other] += baseline
        if public:
            score[donor] = min(limit, max(-limit, score[donor] + move))
        else:
            # record[i, j]: the score of i in the eyes of j
            record[donor, other] = min(limit, max(-limit, record[donor, other] + move))
            for j in range(n):
                if j != donor and j != other and uniform(rng) < p_look:
                    record[donor, j] = min(limit, max(-limit, record[donor, j] + move))
    total = 0.0
    for i in range(n):
        if payoff[i] > 0.0:
            total += payoff[i]
        cum[i] = total
    n_strategies = 2 * limit + 2
    for i in range(n):
        if total > 0.0:
            x = uniform(rng) * total
            a, b = 0, n - 1
            while a < b:
                mid = (a + b) // 2
                if cum[mid] > x:
                    b = mid
                else:
                    a = mid + 1
            parent = a
        else:
            parent = randint(rng, n)  # nobody earned anything: all are equally fit
        strategy = k[parent]
        if mutation > 0.0 and uniform(rng) < mutation:
            new = randint(rng, n_strategies - 1) - limit
            if new >= strategy:
                new += 1
            strategy = new
        child[i] = strategy
    for i in range(n):
        k[i] = child[i]
        counts[k[i] + limit] += 1
    return helped, total


class ImageScoringEngine(SteppedEngine):
    """Engine E1 for :class:`~unde.spec.ImageScoringRule` (see the module docstring)."""

    code = "E1"
    default_max_steps = 30_000  # generations shown in the source's Fig. 2
    time_label = "Generation"
    substrate_kinds = ("none",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ImageScoringRule)
        public = str(params[rule.information]) == "public"
        n, m = float(params[rule.agents]), float(params[rule.interactions])
        most = MOST_AGENTS if public else MOST_AGENTS_RECORDS
        if n != int(n) or not (2 if public else 3) <= n <= most:
            raise ValueError(f"{spec.id}: {rule.agents} must be a whole number from "
                             f"{2 if public else 3} to {most}")
        if m != int(m) or not 1 <= m <= MOST_INTERACTIONS:
            raise ValueError(f"{spec.id}: {rule.interactions} must be a whole number from 1 to "
                             f"{MOST_INTERACTIONS}")
        if not public and n * m > MOST_RECORD_UPDATES:
            raise ValueError(f"{spec.id}: with onlookers {rule.agents} x {rule.interactions} must not "
                             f"exceed {MOST_RECORD_UPDATES}")
        limit = float(params[rule.score_limit])
        if limit != int(limit) or not 1 <= limit <= 100:
            raise ValueError(f"{spec.id}: {rule.score_limit} must be a whole number from 1 to 100")
        for name in (rule.benefit, rule.cost, rule.baseline):
            if not float(params[name]) >= 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        if float(params[rule.baseline]) < float(params[rule.cost]):
            raise ValueError(f"{spec.id}: {rule.baseline} must be at least {rule.cost}, so that no "
                             "payoff is negative (offspring are left in proportion to payoff)")
        if not 0.0 <= float(params[rule.mutation]) <= 1.0:
            raise ValueError(f"{spec.id}: {rule.mutation} is a probability and must lie in [0, 1]")
        if not public and not 0.0 <= float(params[rule.observers]) <= n - 2:
            raise ValueError(f"{spec.id}: {rule.observers} must lie between 0 and {rule.agents} - 2, "
                             "the number of agents that can look on")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ImageScoringRule)
        n = int(params[rule.agents])
        public = str(params[rule.information]) == "public"
        return {"n": n, "interactions": int(params[rule.interactions]),
                "benefit": float(params[rule.benefit]), "cost": float(params[rule.cost]),
                "baseline": float(params[rule.baseline]),
                "both": str(params[rule.baseline_to]) == "both",
                "mutation": float(params[rule.mutation]), "limit": int(params[rule.score_limit]),
                "public": public,
                "p_look": 0.0 if public else float(params[rule.observers]) / (n - 2)}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("cooperative share", "average strategy", "helping rate", "average payoff")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, limit = c["n"], c["limit"]
        k = generator(state.seed).integers(-limit, limit + 2, size=n).astype(np.int64)
        side = 1 if c["public"] else n
        state.data.update(
            rng=seed_state(np.uint64(state.seed)), k=k, score=np.zeros(n, np.int64),
            record=np.zeros((side, side), np.int8), payoff=np.zeros(n), cum=np.zeros(n),
            child=np.zeros(n, np.int64), counts=np.zeros(2 * limit + 2, np.int64),
            helped=0, last_rate=0.0, last_payoff=0.0, cooperative_sum=0.0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        k = d["k"]
        return [float(np.count_nonzero(k <= 0) / k.size), float(k.mean()), float(d["last_rate"]),
                float(d["last_payoff"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        k = d["k"]
        if c["mutation"] == 0.0 and np.all(k == k[0]):
            return "absorbed"  # one strategy is left and no other can appear
        helped, _payoffs = _generation(
            k, d["score"], d["record"], d["payoff"], d["cum"], d["child"], d["counts"], d["rng"],
            c["interactions"], c["benefit"], c["cost"], c["baseline"], c["both"], c["mutation"],
            c["limit"], c["public"], c["p_look"])
        d["helped"] += int(helped)
        d["last_rate"] = helped / c["interactions"]
        d["last_payoff"] = float(d["payoff"].sum()) / c["n"]
        d["cooperative_sum"] += float(np.count_nonzero(k <= 0) / k.size)
        state.time += 1.0
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        k = d["k"]
        generations = int(state.time)
        values, counts = np.unique(k, return_counts=True)
        now = float(np.count_nonzero(k <= 0) / k.size)
        return {
            "cooperative_share": float(d["cooperative_sum"] / generations) if generations else now,
            "helping_rate": float(d["helped"] / (generations * c["interactions"])) if generations else 0.0,
            "final_cooperative_share": now,
            "final_average_strategy": float(k.mean()),
            "most_common_strategy": int(values[np.argmax(counts)]),
            "strategies_present": int(values.size),
            "last_helping_rate": float(d["last_rate"]),
            "last_average_payoff": float(d["last_payoff"]),
            "generations": generations,
        }

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        c, d = state.compiled.data, state.data
        counts = d["counts"].astype(np.float64)
        share = counts / counts.sum() if counts.sum() > 0 else counts
        return {"agent_strategy": d["k"].copy(),
                "strategy": np.arange(-c["limit"], c["limit"] + 2),
                "strategy_time_share": share}
