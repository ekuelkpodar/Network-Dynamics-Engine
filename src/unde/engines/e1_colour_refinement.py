"""Engine E1, the Weisfeiler-Lehman method in the form given by Cai, Fürer
and Immerman (Combinatorica 12, 389 (1992), Section 5).

Executes :class:`~unde.spec.ColourRefinementRule` on a static undirected
network.  Initial vertex colours come from the initial condition (mode
``values``: one colour label per vertex) or are all equal.

* Dimension 1 (vertex refinement): the new colour of g is its old colour
  together with the number of neighbours of each colour (the number of
  non-neighbours of each colour then follows).
* Dimension 2: every ordered pair (u, v) starts with the colour of its
  isomorphism type (u = v or not, adjacent or not, and the colours of u
  and v); the new colour of (u, v) is the old one together with the
  multiset over all vertices g of (W(g, v), W(u, g)) (the source's sift).

Colours are renumbered after every round from the sorted list of new
colour descriptions, so colours mean the same in every part of the
network.  One step is one round; the run stops when a round splits no
colour class (the stable colouring).  With ``split`` = s > 0 the vertices
below s and from s on are read as two graphs G and H (their disjoint union
is the network) and the run reports whether their colour multisets differ,
which is how the method tells graphs apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ColourRefinementRule, ModelSpec
from .base import Compiled
from .stepped import SteppedEngine, SteppedState


def _renumber(keys: list[Any]) -> NDArray[np.int64]:
    table = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.asarray([table[k] for k in keys], np.int64)


class ColourRefinementEngine(SteppedEngine):
    """Engine E1 for colour refinement and 2-dimensional Weisfeiler-Lehman."""

    code = "E1"
    default_max_steps = 10_000
    substrate_kinds = ("static",)
    time_label = "Round"
    needs_max_time = False
    init_modes = ("random", "values")

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ColourRefinementRule)
        x = float(params[rule.split_param])
        if x != int(x) or x < 0:
            raise ValueError(f"{spec.id}: {rule.split_param} must be a whole number, at least 0")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, ColourRefinementRule)
        n = graph.n_nodes
        split = int(float(params[rule.split_param]))
        if split >= n:
            raise ValueError(f"{spec.id}: the split must lie inside the network")
        if rule.dimension == 2 and n > 400:
            raise ValueError(f"{spec.id}: dimension 2 is limited to 400 vertices")
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        adj = np.zeros((n, n), np.bool_) if rule.dimension == 2 else None
        nbrs = [idx[ptr[v]:ptr[v + 1]] for v in range(n)]
        if adj is not None:
            for v in range(n):
                adj[v, nbrs[v]] = True
        return {"n": n, "split": split, "dim": rule.dimension, "nbrs": nbrs, "adj": adj}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("colour classes", "vertex colour classes")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n = c["n"]
        if init.mode == "values":
            if init.values is None or len(init.values) != n:
                raise ValueError("PM-496: give one colour label per vertex")
            vc = _renumber([float(x) for x in init.values])
        else:
            vc = np.zeros(n, np.int64)
        if c["dim"] == 1:
            colours = vc
        else:
            adj = c["adj"]
            iu, iv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            keys = list(zip((iu == iv).ravel().tolist(), adj.ravel().tolist(), vc[iu].ravel().tolist(),
                            vc[iv].ravel().tolist(), strict=True))
            colours = _renumber(keys).reshape(n, n)
        state.data.update(colours=colours, classes=int(np.unique(colours).size), stable=False)

    def _vertex_colours(self, state: SteppedState) -> NDArray[np.int64]:
        col = state.data["colours"]
        return col if state.compiled.data["dim"] == 1 else np.diag(col).copy()

    def _row(self, state: SteppedState) -> list[float]:
        return [float(state.data["classes"]), float(np.unique(self._vertex_colours(state)).size)]

    def _refine(self, state: SteppedState) -> NDArray[np.int64]:
        c = state.compiled.data
        col = state.data["colours"]
        n = c["n"]
        if c["dim"] == 1:
            keys = [(int(col[v]), tuple(sorted(col[c["nbrs"][v]].tolist()))) for v in range(n)]
            return _renumber(keys)
        big = int(col.max()) + 1
        keys = []
        for u in range(n):
            pair = col[:, :] + big * col[u, :][:, None]  # row g, column v: W(g, v) + big * W(u, g)
            pair.sort(axis=0)
            for v in range(n):
                keys.append((int(col[u, v]), pair[:, v].tobytes()))
        return _renumber(keys).reshape(n, n)

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        d = state.data
        new = self._refine(state)
        classes = int(np.unique(new).size)
        state.time = float(state.step + 1)
        if classes == d["classes"]:
            d["stable"] = True
            return "absorbed"
        d["colours"], d["classes"] = new, classes
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        out: dict[str, Any] = {"rounds": int(state.step), "colour_classes": d["classes"],
                               "vertex_classes": int(np.unique(self._vertex_colours(state)).size),
                               "stable": bool(d["stable"])}
        s = c["split"]
        if s > 0:
            col = d["colours"]
            if c["dim"] == 1:
                a, b = np.sort(col[:s]), np.sort(col[s:])
            else:
                a, b = np.sort(col[:s, :s].ravel()), np.sort(col[s:, s:].ravel())
            out["distinguished"] = bool(a.size != b.size or not np.array_equal(a, b))
        return out

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"colour": self._vertex_colours(state)}
