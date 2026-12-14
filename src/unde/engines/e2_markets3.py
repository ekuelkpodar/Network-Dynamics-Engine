"""Engine E2, two threshold processes of the markets3 package: best replies in
a two-action coordination game (which a node can abandon again) and the
withdrawal of interbank lending by banks short of liquidity (which is for
good).

:class:`ThresholdPlayEngine` executes :class:`~unde.spec.ThresholdPlayRule`,
the best-response dynamics of Morris (2000), Sec. 2: with the group X of
nodes playing action 1, the next group is the operator
``Pi_q(X) = {x : share of x's neighbours in X >= q}``, applied to all nodes at
once; the choice ``keep-action-1`` runs the monotone operator
``X union Pi_q(X)`` of the source's Sec. 5 instead.  The engine keeps the
network as a sparse matrix and one step is one product with the vector of
actions.  The comparison ``number of neighbours on action 1 >= q x number of
neighbours`` is made with a relative margin of 1e-12 on the right-hand side,
so that a node with exactly the share q of its neighbours on action 1 takes
action 1 (the source's rule for ties) whatever the rounding of the product.
A run ends at a configuration that a step leaves unchanged or, by exact
comparison with the configuration of two steps before, at two configurations
that alternate.

:class:`FundingWithdrawalEngine` executes
:class:`~unde.spec.FundingWithdrawalRule`, the liquidity condition of Gai,
Haldane and Kapadia (2011), Eq. 1.  For every bank the condition is turned
into the share of its lenders that must hoard before it hoards too,
``buffer / (withdrawn x interbank liabilities)``, and the rounds are run by
the round kernel of the monotone activation engine
(:mod:`unde.engines.e2_monotone`), which keeps a count of hoarding lenders per
bank.  A bank whose buffer is not positive hoards from the start.  The buffer
is a sum of terms that cancel in part, so "not positive" and "exactly enough"
are decided with a margin of 1e-12 times the sum of the sizes of the terms.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import FundingWithdrawalRule, ModelSpec, ThresholdPlayRule
from .base import Compiled
from .e2_monotone import _round
from .rng import seed_state
from .stepped import SteppedEngine, SteppedState, choose_nodes, generator

#: relative margin of the comparisons that decide ties
MARGIN = 1e-12
#: share of the banks above which the source calls an episode systemic (Sec. 4)
SYSTEMIC_SHARE = 0.1


def best_replies(adjacency: Any, degree: NDArray[np.float64], actions: NDArray[np.int8],
                 threshold: float) -> NDArray[np.int8]:
    """The best reply of every node to ``actions`` (0 or 1 per node): 1 where at
    least the share ``threshold`` of the neighbours play 1.  A node without
    neighbours keeps its action."""
    on_one = adjacency @ actions.astype(np.float64)
    reply = on_one >= threshold * degree * (1.0 - MARGIN)
    out: NDArray[np.int8] = np.where(degree > 0, reply, actions > 0).astype(np.int8)
    return out


def group_cohesion(adjacency: Any, degree: NDArray[np.float64], members: NDArray[np.bool_]) -> float:
    """Cohesion of a group (Morris, Sec. 4.1): the smallest share, over its
    members, of a member's neighbours that are in the group.  Members without
    neighbours are left out; NaN for a group with no member that has neighbours."""
    inside = (adjacency @ members.astype(np.float64))[members & (degree > 0)]
    if inside.size == 0:
        return float("nan")
    return float((inside / degree[members & (degree > 0)]).min())


class ThresholdPlayEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.ThresholdPlayRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 100_000
    time_label = "Period"
    init_modes = ("random", "nodes")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ThresholdPlayRule)
        if not 0.0 < float(params[rule.threshold]) < 1.0:
            raise ValueError(f"{spec.id}: {rule.threshold} must lie strictly between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ThresholdPlayRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights "
                             "(every neighbour counts the same)")
        n = graph.n_nodes
        adjacency = sp.csr_array((np.ones(graph.indices.size), np.asarray(graph.indices, np.int64),
                                  np.asarray(graph.indptr, np.int64)), shape=(n, n))
        return {"adjacency": adjacency, "degree": np.diff(graph.indptr).astype(np.float64),
                "q": float(params[rule.threshold]), "keep": params[rule.revision] == "keep-action-1"}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, ThresholdPlayRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (compiled.rule.states[1], "nodes that changed")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        n = state.compiled.graph.n_nodes
        codes = np.zeros(n, np.int8)
        codes[choose_nodes(init, n, generator(state.seed))] = 1
        state.codes = codes
        state.data.update(before=None, changed=0, period=0, ever=codes > 0, initial=codes.copy())

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(np.count_nonzero(state.codes)), float(state.data["changed"])]

    def _next(self, state: SteppedState) -> NDArray[np.int8]:
        assert state.codes is not None
        c = state.compiled.data
        new = best_replies(c["adjacency"], c["degree"], state.codes, c["q"])
        if c["keep"]:
            new = np.maximum(new, state.codes)
        return new

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        assert state.codes is not None
        d = state.data
        new = self._next(state)
        if np.array_equal(new, state.codes):
            d.update(changed=0, period=1)
            return "absorbed"
        state.time += 1.0
        cycle = d["before"] is not None and np.array_equal(new, d["before"])
        d.update(before=state.codes, changed=int(np.count_nonzero(new != state.codes)))
        state.codes = new
        d["ever"] = d["ever"] | (new > 0)
        if cycle:
            d["period"] = 2
            return "absorbed"
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        on_one = state.codes > 0
        fixed = bool(np.array_equal(self._next(state), state.codes))
        count = int(on_one.sum())
        return {
            "n_nodes": n, "n_action_1": count, "share_action_1": count / n if n else float("nan"),
            "ever_action_1": int(np.count_nonzero(d["ever"])),
            "contagion": int(n > 0 and count == n),
            "equilibrium": int(fixed), "period": int(1 if fixed else d["period"]),
            "duration": float(state.time),
            "cohesion_action_1": group_cohesion(c["adjacency"], c["degree"], on_one),
            "cohesion_action_0": group_cohesion(c["adjacency"], c["degree"], ~on_one),
        }

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        return {"final_state": state.codes.copy(), "initial_state": state.data["initial"],
                "ever_action_1": state.data["ever"].astype(np.int8)}


def repo_liabilities(collateral: Any, reverse_repo: Any, initial_haircut: float) -> NDArray[np.float64]:
    """Repo funding raised at the start from all collateral (Gai, Haldane and
    Kapadia, Eq. 4 with no bank-specific haircut): (1 - h) A^C + A^RR."""
    out: NDArray[np.float64] = ((1.0 - initial_haircut) * np.asarray(collateral, np.float64)
                                + np.asarray(reverse_repo, np.float64))
    return out


def liquidity_terms(liquid: Any, collateral: Any, reverse_repo: Any, initial_haircut: float,
                    haircut: float, own_haircut: Any = 0.0, shock: Any = 0.0) -> tuple[NDArray[np.float64],
                                                                                         NDArray[np.float64]]:
    """The left-hand side of the liquidity condition (Eq. 1 of the source) of
    a bank none of whose lenders hoards, without new borrowing, and the sum of
    the sizes of its terms (the scale against which "zero" is judged).

    A^L + (1 - h - h_i) A^C + (1 - h - h_i) / (1 - h) A^RR - L^R - epsilon_i,
    with L^R from :func:`repo_liabilities`."""
    own = np.asarray(own_haircut, np.float64)
    a_l, a_c, a_rr = (np.asarray(x, np.float64) for x in (liquid, collateral, reverse_repo))
    terms = (a_l, (1.0 - haircut - own) * a_c, (1.0 - haircut - own) / (1.0 - haircut) * a_rr,
             -repo_liabilities(a_c, a_rr, initial_haircut), -np.asarray(shock, np.float64))
    total = np.asarray(sum(terms), np.float64)
    scale = np.asarray(sum(np.abs(t) for t in terms), np.float64)
    return total, scale


class FundingWithdrawalEngine(SteppedEngine):
    """Engine E2 for :class:`~unde.spec.FundingWithdrawalRule` (see the module docstring)."""

    code = "E2"
    default_max_steps = 10_000_000  # rounds; a run needs at most as many as there are banks
    time_label = "Round"
    allow_directed = True
    init_modes = ("random", "nodes")

    @staticmethod
    def _values(rule: FundingWithdrawalRule, params: dict[str, Any]) -> dict[str, Any]:
        return {name: params[getattr(rule, name)] for name in
                ("liquid", "collateral", "reverse_repo", "interbank", "initial_haircut", "haircut",
                 "own_haircut", "shock", "withdrawn")}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, FundingWithdrawalRule)
        v = self._values(rule, params)
        for name in ("initial_haircut", "haircut"):
            if not 0.0 <= float(v[name]) < 1.0:
                raise ValueError(f"{spec.id}: {getattr(rule, name)} must be at least 0 and below 1")
        if np.any(np.asarray(v["own_haircut"], np.float64) + float(v["haircut"]) > 1.0):
            raise ValueError(f"{spec.id}: {rule.haircut} and {rule.own_haircut} together must not "
                             "exceed 1 (collateral cannot raise a negative amount)")
        sizes = {np.asarray(v[name]).size for name in ("liquid", "collateral", "reverse_repo", "interbank",
                                                       "own_haircut", "shock")} - {1}
        if len(sizes) > 1:
            raise ValueError(f"{spec.id}: parameters given per bank must all have one value per bank")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, FundingWithdrawalRule)
        n = graph.n_nodes
        v = self._values(rule, params)
        for name in ("liquid", "collateral", "reverse_repo", "interbank", "own_haircut", "shock"):
            if np.asarray(v[name]).ndim and np.asarray(v[name]).size != n:
                raise ValueError(f"{spec.id}: {getattr(rule, name)} must be one number or one per bank ({n})")
        total, scale = liquidity_terms(v["liquid"], v["collateral"], v["reverse_repo"],
                                       float(v["initial_haircut"]), float(v["haircut"]),
                                       v["own_haircut"], v["shock"])
        buffer = np.broadcast_to(total, (n,)).astype(np.float64)
        margin = MARGIN * np.broadcast_to(scale, (n,))
        loss = float(v["withdrawn"]) * np.broadcast_to(np.asarray(v["interbank"], np.float64), (n,))
        need = np.full(n, np.inf)
        np.divide(buffer - margin, loss, out=need, where=loss > 0.0)
        return {"buffer": buffer, "short": np.flatnonzero(buffer <= margin).astype(np.int64),
                "need": need, "in_deg": np.asarray(graph.in_degree, np.int64),
                "indptr": np.ascontiguousarray(graph.indptr), "indices": np.ascontiguousarray(graph.indices)}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        assert isinstance(rule, FundingWithdrawalRule)
        return rule.states

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return (compiled.rule.states[1], "began this round")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        chosen = choose_nodes(init, n, generator(state.seed))
        start = np.union1d(chosen, c["short"]).astype(np.int64)
        when = np.full(n, -1, np.int64)
        when[start] = 0
        frontier = np.empty(n, np.int64)
        frontier[:start.size] = start
        codes = np.zeros(n, np.int8)
        codes[start] = 1
        state.codes = codes
        state.data.update(when=when, frontier=frontier, nxt=np.empty(n, np.int64), nf=int(start.size),
                          cnt=np.zeros(n, np.int64), new=int(start.size), chosen=chosen,
                          rng=seed_state(np.uint64(state.seed)))

    def _row(self, state: SteppedState) -> list[float]:
        assert state.codes is not None
        return [float(np.count_nonzero(state.codes)), float(state.data["new"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        if d["nf"] == 0:
            d["new"] = 0
            return "absorbed"
        no_weights = np.empty(0, np.float64)
        k = int(_round(d["frontier"], d["nf"], int(state.time) + 1, 1, 0.0, False, c["indptr"], c["indices"],
                       no_weights, c["in_deg"], c["need"], d["when"], d["cnt"], np.zeros(1), d["nxt"],
                       d["rng"]))
        d["frontier"], d["nxt"] = d["nxt"], d["frontier"]
        d.update(nf=k, new=k)
        if k == 0:
            return "absorbed"
        state.time += 1.0
        state.codes[d["frontier"][:k]] = 1
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        assert state.codes is not None
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        count = int(np.count_nonzero(state.codes))
        share = count / n if n else float("nan")
        return {"n_nodes": n, "n_hoarding": count, "share_hoarding": share,
                "systemic": int(n > 0 and share >= SYSTEMIC_SHARE), "duration": float(state.time),
                "n_chosen": int(d["chosen"].size), "n_short_at_start": int(c["short"].size)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        when = state.data["when"]
        return {"final_state": state.codes.copy(),
                "hoarding_round": np.where(when >= 0, when, np.nan).astype(np.float64),
                "liquidity_buffer": state.compiled.data["buffer"].copy()}
