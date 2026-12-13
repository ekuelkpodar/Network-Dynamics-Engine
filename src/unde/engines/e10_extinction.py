"""Engine E10, removal sequences on a directed network of dependence.

Executes :class:`~unde.spec.ExtinctionRule`: nodes are removed one at a time
in a chosen order, and after each removal every node that has lost all the
nodes it lives on disappears too, which can in turn leave others without
support.  One step is one removal together with the losses it causes.

An arc u -> v means that v lives on u (in a food web: u is eaten by v).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ExtinctionRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

#: removal orders: (pick the largest or the smallest number of links, or neither; spare unsupported nodes)
ORDERS: dict[str, tuple[int, bool]] = {
    "most-connected": (1, False),
    "random": (0, False),
    "most-connected-basal-protected": (1, True),
    "least-connected": (-1, False),
}


@njit(cache=True, nogil=True)
def _remove(node, out_ptr, out_idx, in_ptr, in_idx, alive, codes, degree, support,  # type: ignore[no-untyped-def]
            dependent, stack, lost_at, step):
    """Remove ``node`` (code 1) and, repeatedly, every dependent node left with
    no supporter (code 2).  Keeps ``degree`` (links to present nodes, both
    directions) and ``support`` (present supporters) up to date and writes
    ``step`` to ``lost_at`` for every node that goes.  Returns the number of
    secondary losses."""
    alive[node] = False
    codes[node] = 1
    lost_at[node] = step
    stack[0] = node
    top = 1
    lost = 0
    while top > 0:
        top -= 1
        u = stack[top]
        for j in range(in_ptr[u], in_ptr[u + 1]):
            degree[in_idx[j]] -= 1
        for j in range(out_ptr[u], out_ptr[u + 1]):
            v = out_idx[j]
            degree[v] -= 1
            support[v] -= 1
            if alive[v] and dependent[v] and support[v] == 0:
                alive[v] = False
                codes[v] = 2
                lost_at[v] = step
                lost += 1
                stack[top] = v
                top += 1
    return lost


class ExtinctionEngine(SteppedEngine):
    """Engine E10 for :class:`~unde.spec.ExtinctionRule`."""

    code = "E10"
    default_max_steps = 10_000_000
    time_label = "Removals"
    allow_directed = True
    needs_directed = True

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ExtinctionRule)
        if graph.kind != "static" or not graph.directed:
            raise ValueError(f"{spec.id} needs a directed graph: an arrow points from a node to "
                             "a node that lives on it")
        pick, spare = ORDERS[str(params[rule.order])]
        in_degree = np.diff(graph.in_indptr).astype(np.int64)
        return {"pick": pick, "spare": spare, "level": float(params[rule.level]),
                "out_ptr": graph.indptr, "out_idx": graph.indices.astype(np.int64),
                "in_ptr": graph.in_indptr, "in_idx": graph.in_indices.astype(np.int64),
                "in_degree": in_degree, "degree": in_degree + np.diff(graph.indptr),
                "dependent": in_degree > 0}

    def state_names(self, rule: Any) -> tuple[str, ...]:
        return ("present", "removed", "secondary loss")

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return self.states(compiled)

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = state.compiled.graph.n_nodes
        state.codes = np.zeros(n, np.int8)
        state.data.update(rng=generator(state.seed), alive=np.ones(n, np.bool_),
                          degree=c["degree"].copy(), support=c["in_degree"].copy(),
                          stack=np.empty(n, np.int64), lost_at=np.zeros(n, np.int64),
                          removed=0, secondary=0,
                          removals_at_level=0)

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        n = state.compiled.graph.n_nodes
        return [float(n - d["removed"] - d["secondary"]), float(d["removed"]), float(d["secondary"])]

    def _candidates(self, state: SteppedState) -> NDArray[np.bool_]:
        c, alive = state.compiled.data, state.data["alive"]
        out: NDArray[np.bool_] = alive & c["dependent"] if c["spare"] else alive
        return out

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        candidates = np.flatnonzero(self._candidates(state))
        if not candidates.size:
            return "absorbed"
        if c["pick"]:
            degree = d["degree"][candidates]
            candidates = candidates[degree == (degree.max() if c["pick"] > 0 else degree.min())]
        # several nodes with the same number of links: one of them at random
        node = int(candidates[d["rng"].integers(candidates.size)])
        d["secondary"] += int(_remove(node, c["out_ptr"], c["out_idx"], c["in_ptr"], c["in_idx"],
                                      d["alive"], state.codes, d["degree"], d["support"],
                                      c["dependent"], d["stack"], d["lost_at"], d["removed"] + 1))
        d["removed"] += 1
        state.time = float(d["removed"])
        if not d["removals_at_level"] and d["removed"] + d["secondary"] >= c["level"] * n - 1e-9:
            d["removals_at_level"] = d["removed"]
        return None if self._candidates(state).any() else "absorbed"

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        reached = d["removals_at_level"]
        return {"n_nodes": n, "n_removed": d["removed"], "n_secondary": d["secondary"],
                "secondary_fraction": d["secondary"] / n,
                "robustness": reached / n if reached else math.nan,
                "n_unsupported": int(n - np.count_nonzero(c["dependent"]))}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        assert state.codes is not None
        # lost_at: the removal (1, 2, ...) at which the node was removed or lost; 0: still present
        return {"final_state": state.codes.copy(), "lost_at": state.data["lost_at"].copy()}
