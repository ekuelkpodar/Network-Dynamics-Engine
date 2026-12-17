"""Engine E1, Gale and Shapley's deferred-acceptance procedure (Amer. Math.
Monthly 69, 9 (1962)).

Executes :class:`~unde.spec.DeferredAcceptanceRule` with no network.  There
are n applicants and m colleges, each college with quota q; every applicant
ranks every college and every college every applicant, with no ties.  With
``preferences='random'`` the rankings are independent uniform random
orders (chosen; the source fixes none); the two worked examples of the
source (Example 1 and the four-couple example that 'requires ten
iterations') are also available, as marriage problems (n = m, q = 1).

One step is one stage of the procedure.  With applicants proposing, every
applicant who is neither on a waiting list nor rejected by every college
applies to their next choice; each college puts the q best of its new
applicants and its waiting list on its new waiting list and rejects the
rest.  With colleges proposing (the source's inverted, 'rush week'
procedure) each college bids for as many of its next choices as it has
places left; each applicant keeps the best bid and rejects the others.
The run ends when nobody can propose any more; the waiting lists are then
accepted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..analytic_matching import GS_EXAMPLE_1, GS_EXAMPLE_TEN, gs_blocking_pairs, gs_example
from ..run.config import InitSpec, StopSpec
from ..spec import DeferredAcceptanceRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class DeferredAcceptanceEngine(SteppedEngine):
    """Engine E1 for deferred acceptance (see the module docstring)."""

    code = "E1"
    default_max_steps = 1_000_000
    substrate_kinds = ("none",)
    time_label = "Stage"
    needs_max_time = False

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, DeferredAcceptanceRule)
        for name in (rule.applicants_param, rule.colleges_param, rule.quota_param):
            x = float(params[name])
            if x != int(x) or x < 1:
                raise ValueError(f"{spec.id}: {name} must be a whole number, at least 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, DeferredAcceptanceRule)
        if rule.preferences == "random":
            n, m = int(float(params[rule.applicants_param])), int(float(params[rule.colleges_param]))
            q = int(float(params[rule.quota_param]))
        else:
            table = GS_EXAMPLE_1 if rule.preferences == "example-1" else GS_EXAMPLE_TEN
            n = m = len(table)
            q = 1
        return {"n": n, "m": m, "q": q, "applicants_propose": rule.proposers == "applicants",
                "preferences": rule.preferences}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("proposals this stage", "rejections this stage", "applicants held")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, m = c["n"], c["m"]
        if c["preferences"] == "random":
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 405])))
            a_rank = np.argsort(rng.random((n, m)), axis=1).argsort(axis=1).astype(np.int64)
            c_rank = np.argsort(rng.random((m, n)), axis=1).argsort(axis=1).astype(np.int64)
        else:
            a_rank, c_rank = gs_example(GS_EXAMPLE_1 if c["preferences"] == "example-1" else GS_EXAMPLE_TEN)
        if c["applicants_propose"]:
            p_rank, r_rank, p_cap, r_cap = a_rank, c_rank, 1, c["q"]
        else:
            p_rank, r_rank, p_cap, r_cap = c_rank, a_rank, c["q"], 1
        state.data.update(a_rank=a_rank, c_rank=c_rank, p_order=np.argsort(p_rank, axis=1), r_rank=r_rank,
                          p_cap=p_cap, r_cap=r_cap, next=np.zeros(p_rank.shape[0], np.int64),
                          held=[[] for _ in range(r_rank.shape[0])],
                          holding=np.zeros(p_rank.shape[0], np.int64),
                          proposals=0, last=(0, 0))

    def _free(self, state: SteppedState) -> NDArray[np.int64]:
        d = state.data
        cols = d["p_order"].shape[1]
        return np.flatnonzero((d["holding"] < d["p_cap"]) & (d["next"] < cols))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        held = sum(len(h) for h in d["held"])
        return [float(d["last"][0]), float(d["last"][1]), float(held)]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        free = self._free(state)
        if free.size == 0:
            return "absorbed"
        order, r_rank, cols = d["p_order"], d["r_rank"], d["p_order"].shape[1]
        offers: dict[int, list[int]] = {}
        made = 0
        for p in free:
            for _ in range(int(d["p_cap"] - d["holding"][p])):
                if d["next"][p] >= cols:
                    break
                r = int(order[p, d["next"][p]])
                d["next"][p] += 1
                offers.setdefault(r, []).append(int(p))
                d["holding"][p] += 1
                made += 1
        rejected = 0
        for r, new in offers.items():
            pool = sorted(d["held"][r] + new, key=lambda p: r_rank[r, p])
            d["held"][r] = pool[:d["r_cap"]]
            for p in pool[d["r_cap"]:]:
                d["holding"][p] -= 1
                rejected += 1
        d["proposals"] += made
        d["last"] = (made, rejected)
        state.time = float(state.step + 1)
        return "absorbed" if self._free(state).size == 0 else None

    def _assignment(self, state: SteppedState) -> NDArray[np.int64]:
        """College of each applicant (-1 if none)."""
        d, c = state.data, state.compiled.data
        out = np.full(c["n"], -1, np.int64)
        for r, ps in enumerate(d["held"]):
            for p in ps:
                if c["applicants_propose"]:
                    out[p] = r
                else:
                    out[r] = p
        return out

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d, c = state.data, state.compiled.data
        a = self._assignment(state)
        ok = a >= 0
        a_ranks = d["a_rank"][np.flatnonzero(ok), a[ok]]
        c_ranks = d["c_rank"][a[ok], np.flatnonzero(ok)]
        return {"stages": int(state.step), "proposals": int(d["proposals"]),
                "assigned": int(ok.sum()), "unassigned": int((~ok).sum()),
                "blocking_pairs": gs_blocking_pairs(d["a_rank"], d["c_rank"], a, c["q"]),
                "mean_applicant_rank": float(a_ranks.mean() + 1) if a_ranks.size else float("nan"),
                "mean_college_rank": float(c_ranks.mean() + 1) if c_ranks.size else float("nan")}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """The rankings used: applicant_rank[i, j] is applicant i's rank of
        college j, college_rank[j, i] college j's rank of applicant i (0 = first)."""
        d = state.data
        return {"applicant_rank": d["a_rank"].copy(), "college_rank": d["c_rank"].copy()}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        """Per applicant: the college assigned (-1 if none) and its rank there (1 = first choice)."""
        d = state.data
        a = self._assignment(state)
        rank = np.where(a >= 0, d["a_rank"][np.arange(a.size), np.maximum(a, 0)] + 1, -1)
        return {"college": a, "rank": rank.astype(np.int64)}
