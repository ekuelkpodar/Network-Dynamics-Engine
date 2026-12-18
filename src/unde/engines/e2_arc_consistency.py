"""Engine E2, arc consistency in a network of binary constraints (A. K.
Mackworth, 'Consistency in networks of relations', Artificial Intelligence
8, 99-118 (1977)).

Executes :class:`~unde.spec.ArcConsistencyRule` on a static network.  Every
node i is a variable with domain D_i, a subset of {0, ..., K - 1}; every
link is a binary constraint, stored as two arcs (i, j) and (j, i).
``not-equal``: x_i != x_j (graph colouring); ``less-than``: the value at the
lower node index is the smaller one (the strict ordering of the source's
Fig. 1).

Start (NC-1): each value of each domain passes its unary predicate with
probability p, or the initial values fix a node's value (a value below 0
leaves the domain whole).  REVISE((i, j)) deletes every x of D_i that has no
y in D_j with P_ij(x, y).

``ac1``: one step is one pass of REVISE over all arcs; the run stops after a
pass with no change.  ``ac3``: the queue starts with all arcs; one step
revises the arcs that are on the queue at its start, in order; after a
successful REVISE((k, m)) the arcs (i, k), i != m, join the queue unless
already on it.  The run stops when the queue is empty.  Both end at the same
domains: the largest arc-consistent ones contained in the start.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ArcConsistencyRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


class ArcConsistencyEngine(SteppedEngine):
    """Engine E2 for AC-1 and AC-3 (see the module docstring)."""

    code = "E2"
    default_max_steps = 1_000_000
    substrate_kinds = ("static",)
    time_label = "Pass"
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ArcConsistencyRule)
        k = float(params[rule.values_param])
        if k != int(k) or not 1 <= k <= 1000:
            raise ValueError(f"{spec.id}: {rule.values_param} must be a whole number from 1 to 1000")
        p = float(params[rule.unary_param])
        if not 0 <= p <= 1:
            raise ValueError(f"{spec.id}: {rule.unary_param} must be in [0, 1]")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ArcConsistencyRule)
        n = graph.n_nodes
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        nb: list[set[int]] = [set() for _ in range(n)]
        for u in range(n):
            for v in idx[ptr[u]:ptr[u + 1]]:
                if int(v) != u:
                    nb[u].add(int(v))
                    nb[int(v)].add(u)
        arcs = [(i, j) for i in range(n) for j in sorted(nb[i])]
        return {"n": n, "nb": [sorted(s) for s in nb], "arcs": arcs, "K": int(float(params[rule.values_param])),
                "p": float(params[rule.unary_param]), "constraint": rule.constraint, "algorithm": rule.algorithm}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("values left", "empty domains", "arcs revised")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c, d = state.compiled.data, state.data
        n, k = c["n"], c["K"]
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 430])))
        dom = rng.random((n, k)) < c["p"] if c["p"] < 1 else np.ones((n, k), np.bool_)
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-430: give one initial value per node (a value to fix, or -1)")
            for i, v in enumerate(np.asarray(init.values, np.float64)):
                if v >= 0:
                    x = int(v)
                    if x >= k:
                        raise ValueError(f"PM-430: initial value {x} is not in the domain 0..{k - 1}")
                    dom[i] = False
                    dom[i, x] = True
        d.update(dom=dom, start=dom.copy(), calls=0, succeeded=0, queue=deque(c["arcs"]),
                 queued=set(c["arcs"]), last_calls=0, removed_at=np.full((n, k), -1, np.int64))

    def _support(self, c: dict[str, Any], dom: NDArray[np.bool_], i: int, j: int) -> NDArray[np.bool_]:
        """Values x of variable i that have a partner y in D_j."""
        dj = dom[j]
        k = c["K"]
        xs = np.arange(k)
        if not dj.any():
            return np.zeros(k, np.bool_)
        if c["constraint"] == "not-equal":
            if dj.sum() >= 2:
                return np.ones(k, np.bool_)
            out: NDArray[np.bool_] = xs != int(np.flatnonzero(dj)[0])
            return out
        vals = np.flatnonzero(dj)
        out = xs < vals.max() if i < j else xs > vals.min()
        return out

    def _revise(self, state: SteppedState, i: int, j: int) -> bool:
        c, d = state.compiled.data, state.data
        d["calls"] += 1
        dom = d["dom"]
        keep = dom[i] & self._support(c, dom, i, j)
        gone = dom[i] & ~keep
        if not gone.any():
            return False
        d["removed_at"][i, gone] = state.step + 1
        dom[i] = keep
        d["succeeded"] += 1
        return True

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [float(d["dom"].sum()), float((~d["dom"].any(axis=1)).sum()), float(d["last_calls"])]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        before = d["calls"]
        state.time = float(state.step + 1)
        if c["algorithm"] == "ac1":
            change = False
            for i, j in c["arcs"]:
                change = self._revise(state, i, j) or change
            d["last_calls"] = d["calls"] - before
            return None if change else "absorbed"
        q, queued = d["queue"], d["queued"]
        for _ in range(len(q)):
            kk, m = q.popleft()
            queued.discard((kk, m))
            if self._revise(state, kk, m):
                for i in c["nb"][kk]:
                    if i != m and (i, kk) not in queued:
                        q.append((i, kk))
                        queued.add((i, kk))
        d["last_calls"] = d["calls"] - before
        return None if q else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        dom = d["dom"]
        sizes = dom.sum(axis=1)
        return {"revise_calls": int(d["calls"]), "successful_revisions": int(d["succeeded"]),
                "values_deleted": int(d["start"].sum() - dom.sum()), "values_left": int(dom.sum()),
                "empty_domains": int((sizes == 0).sum()), "fixed_variables": int((sizes == 1).sum())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        dom = d["dom"]
        first = np.where(dom.any(axis=1), dom.argmax(axis=1), -1)
        out = {"domain_size": dom.sum(axis=1).astype(np.int64), "smallest_value": first.astype(np.int64)}
        if dom.shape[1] <= 62:  # the domains as bit sets (bit x set: value x left)
            weights = np.int64(1) << np.arange(dom.shape[1], dtype=np.int64)
            out["domain_bits"] = (dom.astype(np.int64) * weights).sum(axis=1)
            out["start_bits"] = (d["start"].astype(np.int64) * weights).sum(axis=1)
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        r, v = np.nonzero(d["removed_at"] >= 0)
        return {"deleted_variable": r.astype(np.int64), "deleted_value": v.astype(np.int64),
                "deleted_at": d["removed_at"][r, v].astype(np.int64)}
