"""Engine E10, colour-avoiding percolation (Krause, Danziger and Zlatic,
arXiv:1503.04058, the preprint of Phys. Rev. X 6 (2016) 041022).

Executes :class:`~unde.spec.ColorAvoidingRule`.  Every node has one
colour.  Two nodes are colour-avoiding connected (CAC) if, for every
colour c, a path joins them that avoids every node of colour c, their
own colours excepted.  The engine finds the largest CAC component the
source's way: for each colour c remove its nodes and take the largest
remaining component L_cbar; L_color is the set of nodes that, for every
colour, are in L_cbar or linked to it.

Links are added in one random order, so the graph at every step is an
Erdos-Renyi graph of the step's mean degree and the graphs are nested.
At each step the engine also tests random pairs for colour-avoiding
connectivity directly, from the definition, to compare the fraction of
CAC pairs with S_color^2 (the source's Fig. 1c).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

from ..analytic_coloravoid import color_avoiding_size, er_giant_component
from ..run.config import InitSpec, StopSpec
from ..spec import ColorAvoidingRule, ModelSpec
from .base import Compiled
from .e10_clusters import random_pairs
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("nodes", "colors", "min_degree", "max_degree", "steps", "pairs")


def largest_cac(adj: sp.csr_matrix, color: NDArray[np.int64], colors: int
                ) -> tuple[NDArray[np.bool_], list[NDArray[np.int64]]]:
    """The largest colour-avoiding connected component (a mask), and for every colour
    the component labels of the graph without it (-1 on that colour's nodes)."""
    n = adj.shape[0]
    inside = np.ones(n, bool)
    labels = []
    for c in range(colors):
        keep = np.flatnonzero(color != c)
        lab = np.full(n, -1, np.int64)
        if keep.size:
            _, sub = connected_components(adj[keep][:, keep], directed=False)
            lab[keep] = sub
            big = int(np.argmax(np.bincount(sub)))
            in_big = lab == big
            near = in_big | (adj @ in_big.astype(np.float64) > 0)
            inside &= near
        else:
            inside[:] = False
        labels.append(lab)
    return inside, labels


def cac_pair(adj: sp.csr_matrix, color: NDArray[np.int64], labels: list[NDArray[np.int64]],
             s: int, t: int) -> bool:
    """Whether s and t are colour-avoiding connected, from the definition: for every
    colour c they are joined in the graph without c's other nodes."""
    if s == t:
        return True
    row = adj.indices[adj.indptr[s]:adj.indptr[s + 1]]
    if t in set(row.tolist()):
        return True
    for c, lab in enumerate(labels):
        def reach(v: int, lab: NDArray[np.int64] = lab, c: int = c) -> set[int]:
            if color[v] != c:
                return {int(lab[v])}
            nb = adj.indices[adj.indptr[v]:adj.indptr[v + 1]]
            return {int(lab[w]) for w in nb if color[w] != c}
        if not reach(s) & reach(t):
            return False
    return True


class ColorAvoidingEngine(SteppedEngine):
    """Engine E10 for colour-avoiding percolation (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Mean degree"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: ColorAvoidingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, ColorAvoidingRule)
        v = self._values(params, rule)
        for name in ("nodes", "colors", "steps", "pairs"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["max_degree"] < v["min_degree"]:
            raise ValueError(f"{spec.id}: the largest mean degree is below the smallest")
        if v["max_degree"] >= v["nodes"] - 1:
            raise ValueError(f"{spec.id}: the mean degree must be below N - 1")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        v = self._values(params, rule)
        return {**v, "n": int(v["nodes"]), "c": int(v["colors"])}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("giant component", "colour-avoiding component", "predicted colour-avoiding "
                "component", "colour-avoiding pairs")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        n = c["n"]
        a, b = random_pairs(n, min(1.0, 1.2 * c["max_degree"] / (n - 1)), rng)
        order = rng.permutation(a.size)
        state.data.update(rng=rng, a=a[order], b=b[order], color=rng.integers(0, c["c"], n),
                          k=0.0, giant=0.0, cac=0.0, predicted=0.0, pairs=0.0,
                          mask=np.zeros(n, bool))

    def _row(self, state: SteppedState) -> list[float]:
        d = state.data
        return [d["giant"], d["cac"], d["predicted"], d["pairs"]]

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        c, d = state.compiled.data, state.data
        n, steps = c["n"], int(c["steps"])
        frac = state.step / max(steps - 1, 1)
        k = c["min_degree"] + (c["max_degree"] - c["min_degree"]) * frac
        m = min(round(k * n / 2.0), d["a"].size)
        a, b = d["a"][:m], d["b"][:m]
        adj = sp.coo_matrix((np.ones(m), (a, b)), shape=(n, n)).tocsr()
        adj = (adj + adj.T).tocsr()
        _, lab = connected_components(adj, directed=False)
        mask, labels = largest_cac(adj, d["color"], c["c"])
        rng = d["rng"]
        tests = int(c["pairs"])
        hits = 0
        for _ in range(tests):
            s, t = (int(x) for x in rng.choice(n, size=2, replace=False))
            hits += cac_pair(adj, d["color"], labels, s, t)
        d.update(k=2.0 * m / n, giant=float(np.bincount(lab).max()) / n, cac=float(mask.mean()),
                 predicted=color_avoiding_size(2.0 * m / n, c["c"]),
                 pairs=hits / tests if tests else 0.0, mask=mask, adj=adj)
        state.time = d["k"]
        return "absorbed" if state.step + 1 >= steps else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        c, d = state.compiled.data, state.data
        return {"n_nodes": c["n"], "colors": c["c"], "mean_degree": d["k"],
                "giant_component": d["giant"], "predicted_giant": er_giant_component(d["k"]),
                "color_avoiding_component": d["cac"], "predicted_color_avoiding": d["predicted"],
                "color_avoiding_pairs": d["pairs"], "threshold": c["c"] / (c["c"] - 1.0)}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"color": d["color"].astype(np.float64), "in_cac": d["mask"].astype(np.float64)}
