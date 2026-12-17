"""Engine E1, triadic percolation (Sun, Radicchi, Kurths, Bianconi 2023).

Executes :class:`~unde.spec.TriadicPercolationRule` on a static undirected
network (the structural network).  At the start each run draws the
regulatory network: every link gets a Poisson(c+) number of positive and a
Poisson(c-) number of negative regulators, nodes drawn uniformly at random
(a node regulates a link with one sign only).  Every link is active with
probability p0.  Then at every step:

1. a node is active if it is in the giant (largest) component of the
   network of active links;
2. a link is switched off if an active node regulates it negatively or no
   active node regulates it positively; every other link is active with
   probability p.

The order parameter R is the share of active nodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, TriadicPercolationRule
from .base import Compiled
from .rng import seed_state, uniform
from .stepped import SteppedEngine, SteppedState


@njit(cache=True)
def _find(parent, i):  # type: ignore[no-untyped-def]
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def giant(n, src, dst, on, parent, size, active):  # type: ignore[no-untyped-def]
    """Mark the nodes of the largest component of the active links; returns its size."""
    for i in range(n):
        parent[i] = i
        size[i] = 1
    for e in range(src.shape[0]):
        if on[e]:
            a = _find(parent, src[e])
            b = _find(parent, dst[e])
            if a != b:
                if size[a] < size[b]:
                    a, b = b, a
                parent[b] = a
                size[a] += size[b]
    best = 0
    root = 0
    for i in range(n):
        r = _find(parent, i)
        if size[r] > best:
            best = size[r]
            root = r
    for i in range(n):
        active[i] = 1 if _find(parent, i) == root else 0
    return best


@njit(cache=True)
def regulate(on, active, pos_ptr, pos, neg_ptr, neg, p, rng):  # type: ignore[no-untyped-def]
    """Step 2: the new activity of every link; returns the number active."""
    count = 0
    for e in range(on.shape[0]):
        ok = False
        for k in range(pos_ptr[e], pos_ptr[e + 1]):
            if active[pos[k]]:
                ok = True
                break
        if ok:
            for k in range(neg_ptr[e], neg_ptr[e + 1]):
                if active[neg[k]]:
                    ok = False
                    break
        on[e] = 1 if ok and uniform(rng) < p else 0
        count += on[e]
    return count


def regulators(n_links: int, n_nodes: int, c_pos: float, c_neg: float,
               rng: np.random.Generator) -> tuple[NDArray[np.int64], ...]:
    """The regulatory network: CSR arrays (pos_ptr, pos, neg_ptr, neg)."""
    k_pos = rng.poisson(c_pos, n_links)
    k_neg = rng.poisson(c_neg, n_links)
    pos = rng.integers(0, n_nodes, int(k_pos.sum()))
    neg = rng.integers(0, n_nodes, int(k_neg.sum()))
    pos_ptr = np.zeros(n_links + 1, np.int64)
    neg_ptr = np.zeros(n_links + 1, np.int64)
    np.cumsum(k_pos, out=pos_ptr[1:])
    np.cumsum(k_neg, out=neg_ptr[1:])
    # a node regulates a link with one sign only: redraw negative regulators that are also positive
    for e in np.flatnonzero(k_neg):
        mine = set(pos[pos_ptr[e]:pos_ptr[e + 1]].tolist())
        for j in range(neg_ptr[e], neg_ptr[e + 1]):
            while int(neg[j]) in mine:
                neg[j] = rng.integers(0, n_nodes)
    return pos_ptr, pos.astype(np.int64), neg_ptr, neg.astype(np.int64)


class TriadicPercolationEngine(SteppedEngine):
    """Engine E1 for triadic percolation (see the module docstring)."""

    code = "E1"
    default_max_steps = 200
    substrate_kinds = ("static",)

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, TriadicPercolationRule)
        for name in (rule.positive_param, rule.negative_param):
            if not float(params[name]) >= 0.0:
                raise ValueError(f"{spec.id}: {name} must not be negative")
        for name in (rule.retain_param, rule.initial_param):
            if not 0.0 <= float(params[name]) <= 1.0:
                raise ValueError(f"{spec.id}: {name} must be between 0 and 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        assert isinstance(rule, TriadicPercolationRule)
        if graph.weights is not None:
            raise ValueError(f"{spec.id}: {spec.name} is defined for networks without link weights")
        ptr, idx = np.asarray(graph.indptr, np.int64), np.asarray(graph.indices, np.int64)
        src = np.repeat(np.arange(graph.n_nodes, dtype=np.int64), np.diff(ptr))
        keep = src < idx
        return {"src": src[keep], "dst": idx[keep], "c_pos": float(params[rule.positive_param]),
                "c_neg": float(params[rule.negative_param]), "p": float(params[rule.retain_param]),
                "p0": float(params[rule.initial_param])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("giant component R", "active links")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        n, m = state.compiled.graph.n_nodes, c["src"].size
        setup = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(state.seed), 567])))
        pos_ptr, pos, neg_ptr, neg = regulators(m, n, c["c_pos"], c["c_neg"], setup)
        on = (setup.random(m) < c["p0"]).astype(np.int8)
        state.data.update(rng=seed_state(np.uint64(state.seed)), on=on, active=np.zeros(n, np.int8),
                          parent=np.zeros(n, np.int64), size=np.zeros(n, np.int64), pos_ptr=pos_ptr,
                          pos=pos, neg_ptr=neg_ptr, neg=neg, r=0.0, links=float(on.mean()) if m else 0.0,
                          rs=[])

    def _row(self, state: SteppedState) -> list[float]:
        return [state.data["r"], state.data["links"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n = state.compiled.graph.n_nodes
        big = giant(n, c["src"], c["dst"], d["on"], d["parent"], d["size"], d["active"])
        d["r"] = big / n
        d["rs"].append(d["r"])
        m = c["src"].size
        k = regulate(d["on"], d["active"], d["pos_ptr"], d["pos"], d["neg_ptr"], d["neg"], c["p"], d["rng"])
        d["links"] = k / m if m else 0.0
        state.time = float(state.step + 1)
        return None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        rs = np.asarray(state.data["rs"])
        tail = rs[len(rs) // 2:] if rs.size else rs
        return {"steps": int(rs.size), "R": state.data["r"],
                "R_late_min": float(tail.min()) if tail.size else 0.0,
                "R_late_max": float(tail.max()) if tail.size else 0.0}

    def events(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"R": np.asarray(state.data["rs"])}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        return {"active": state.data["active"].astype(np.int64)}
