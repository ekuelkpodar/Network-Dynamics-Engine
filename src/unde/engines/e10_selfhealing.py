"""Engine E10, self-healing distribution networks (Quattrociocchi,
Caldarelli and Scala, PLoS ONE 9 (2014) e87986).

Executes :class:`~unde.spec.SelfHealingRule`.  The underlying graph G is a
square grid, a small world made from that grid by moving one end of each
link to a random node with probability p, or a Barabasi-Albert graph with
the same number of nodes.  The source is the grid's corner (node 0) or the
Barabasi-Albert hub.  If rewiring disconnects G, only the source's
component is kept.  A uniformly random spanning tree of G, drawn with
Wilson's algorithm, holds the active links; a random share r of the other
links are dormant backups.

A step fixes the number k of failed tree links (log-spaced from the
smallest to the largest value).  For each trial k tree links are failed at
random and the protocol of the source's Methods runs in synchronous rounds:
every unserved node that touches a served node through a usable link
(a dormant backup, or a surviving active link of a cut-off subtree, which
the protocol turns dormant) picks one such neighbour at random and joins.
Rounds repeat until no usable link joins a served and an unserved node, so
the served set is the source's component in (V, E_D + E_A - E_F), the
maximal tree of the source's definition.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import scipy.sparse as sp
from numba import njit
from numpy.typing import NDArray

from ..run.config import InitSpec, StopSpec
from ..spec import ModelSpec, SelfHealingRule
from .base import Compiled
from .stepped import SteppedEngine, SteppedState, generator

NAMES = ("side", "redundancy", "rewiring", "attach", "min_failures", "max_failures", "steps",
         "trials")


@njit(cache=True)
def _seed(value):  # type: ignore[no-untyped-def]
    """Seed the generator the compiled kernels draw from."""
    np.random.seed(value)  # noqa: NPY002  (seeds numba's own generator)


@njit(cache=True)
def wilson_tree(indptr, indices, root):  # type: ignore[no-untyped-def]
    """Parent of every node in a uniformly random spanning tree rooted at ``root``
    (Wilson's loop-erased random walks); the root's parent is -1."""
    n = indptr.size - 1
    intree = np.zeros(n, np.bool_)
    nxt = -np.ones(n, np.int64)
    intree[root] = True
    for i in range(n):
        u = i
        while not intree[u]:
            d = indptr[u + 1] - indptr[u]
            nxt[u] = indices[indptr[u] + np.random.randint(d)]  # noqa: NPY002
            u = nxt[u]
        u = i
        while not intree[u]:
            intree[u] = True
            u = nxt[u]
    return nxt


@njit(cache=True)
def heal(indptr, indices, usable, served):  # type: ignore[no-untyped-def]
    """Run the healing protocol in place on ``served``.  ``usable[h]`` says whether
    the link in CSR slot h may be woken.  Returns (rounds, links woken)."""
    n = indptr.size - 1
    rounds = 0
    woken = 0
    pick = np.empty(n, np.int64)
    while True:
        joined = 0
        for v in range(n):
            pick[v] = -1
            if served[v]:
                continue
            seen = 0
            for h in range(indptr[v], indptr[v + 1]):
                if usable[h] and served[indices[h]]:
                    seen += 1
                    # reservoir choice: a random served neighbour through a usable link
                    if np.random.randint(seen) == 0:  # noqa: NPY002
                        pick[v] = h
        for v in range(n):
            if pick[v] >= 0:
                served[v] = True
                joined += 1
        if joined == 0:
            return rounds, woken
        rounds += 1
        woken += joined


@njit(cache=True)
def _served_by_tree(parent, order, failed):  # type: ignore[no-untyped-def]
    """Nodes still joined to the root through unfailed tree links; ``order`` lists
    the nodes root first, every node after its parent."""
    n = parent.size
    ok = np.zeros(n, np.bool_)
    ok[order[0]] = True
    for i in range(1, n):
        v = order[i]
        ok[v] = ok[parent[v]] and not failed[v]
    return ok


def build_graph(topology: str, side: int, rewiring: float, attach: int,
                rng: np.random.Generator) -> tuple[nx.Graph, int]:
    """The underlying graph (nodes 0..N-1) and its source node."""
    if topology == "scale_free":
        g = nx.barabasi_albert_graph(side * side, attach, seed=int(rng.integers(2**31)))
        return g, int(max(g.degree, key=lambda x: x[1])[0])
    grid = nx.convert_node_labels_to_integers(nx.grid_2d_graph(side, side))
    if topology == "grid":
        return grid, 0
    n = grid.number_of_nodes()
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for a, b in grid.edges():
        if rng.random() < rewiring:
            while True:
                c = int(rng.integers(n))
                if c != a and not g.has_edge(a, c) and not grid.has_edge(a, c):
                    break
            g.add_edge(a, c)
        else:
            g.add_edge(a, b)
    if not nx.is_connected(g):
        keep = sorted(nx.node_connected_component(g, 0))
        g = nx.convert_node_labels_to_integers(g.subgraph(keep).copy(), ordering="sorted")
    return g, 0


class SelfHealingEngine(SteppedEngine):
    """Engine E10 for self-healing distribution networks (see the module docstring)."""

    code = "E10"
    default_max_steps = 100_000
    time_label = "Failures"
    substrate_kinds = ("none",)
    threaded = True

    def _values(self, params: dict[str, Any], rule: SelfHealingRule) -> dict[str, float]:
        return {k: float(params[getattr(rule, f"{k}_param")]) for k in NAMES}

    def check_params(self, spec: ModelSpec, params: dict[str, Any], rule: Any) -> None:
        assert isinstance(rule, SelfHealingRule)
        v = self._values(params, rule)
        for name in ("side", "attach", "min_failures", "max_failures", "steps", "trials"):
            if v[name] != int(v[name]):
                raise ValueError(f"{spec.id}: {name} must be a whole number")
        if v["max_failures"] < v["min_failures"]:
            raise ValueError(f"{spec.id}: the largest number of failures is below the smallest")
        if v["max_failures"] > v["side"] ** 2 - 1:
            raise ValueError(f"{spec.id}: there are only N - 1 tree links to fail")
        if rule.topology == "scale_free" and v["attach"] >= v["side"] ** 2:
            raise ValueError(f"{spec.id}: a Barabasi-Albert graph needs more nodes than links "
                             "per new node")

    def _check(self, spec: ModelSpec, graph: Any, params: dict[str, Any], rule: Any) -> dict[str, Any]:
        return {**self._values(params, rule), "topology": rule.topology}

    def series_names(self, compiled: Compiled) -> tuple[str, ...]:
        return ("served after healing", "served before healing", "predicted before healing",
                "healing rounds", "links woken")

    def _begin(self, state: SteppedState, init: InitSpec) -> None:
        c = state.compiled.data
        rng = generator(state.seed)
        _seed(int(rng.integers(2**31)))
        g, source = build_graph(c["topology"], int(c["side"]), c["rewiring"], int(c["attach"]),
                                rng)
        n = g.number_of_nodes()
        adj = sp.csr_matrix(nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr"))
        indptr, indices = adj.indptr.astype(np.int64), adj.indices.astype(np.int64)
        parent = wilson_tree(indptr, indices, source)
        # depths and a root-first order through the tree
        tree = nx.Graph([(v, int(parent[v])) for v in range(n) if v != source])
        tree.add_node(source)
        depth_of = nx.single_source_shortest_path_length(tree, source)
        order = np.array(sorted(range(n), key=lambda v: depth_of[v]), np.int64)
        depth = np.array([depth_of[v] for v in range(n)], np.int64)
        # each CSR slot is a tree link (owned by its child), a dormant backup or unused
        rows = np.repeat(np.arange(n), np.diff(indptr))
        is_tree = (parent[rows] == indices) | (parent[indices] == rows)
        child = np.where(parent[rows] == indices, rows, indices)
        lo, hi = np.minimum(rows, indices), np.maximum(rows, indices)
        spare = np.unique(lo[~is_tree] * n + hi[~is_tree])
        dormant = rng.permutation(spare)[:round(c["redundancy"] * spare.size)]
        is_dormant = np.isin(lo * n + hi, dormant) & ~is_tree
        steps = int(c["steps"])
        ks = np.unique(np.round(np.geomspace(max(c["min_failures"], 1.0),
                                             max(c["max_failures"], 1.0), steps)).astype(int))
        if c["min_failures"] == 0:
            ks = np.unique(np.concatenate([[0], ks]))
        state.data.update(rng=rng, n=n, source=source, parent=parent, order=order, depth=depth,
                          indptr=indptr, indices=indices, is_tree=is_tree, child=child,
                          is_dormant=is_dormant, ks=ks, links=g.number_of_edges(),
                          dormant=int(dormant.size), spare=int(spare.size),
                          row=[1.0, 1.0, 1.0, 0.0, 0.0], served=np.ones(n, bool), k=0)

    def _row(self, state: SteppedState) -> list[float]:
        return list(state.data["row"])

    def _step(self, state: SteppedState, stop: StopSpec) -> str | None:
        from ..analytic_selfhealing import unhealed_service

        c, d = state.compiled.data, state.data
        k = int(d["ks"][state.step])
        n, rng = d["n"], d["rng"]
        healed, before, rounds, woken = [], [], [], []
        candidates = np.array([v for v in range(n) if v != d["source"]], np.int64)
        for _ in range(int(c["trials"])):
            failed = np.zeros(n, np.bool_)
            failed[rng.choice(candidates, size=k, replace=False)] = True
            served = _served_by_tree(d["parent"], d["order"], failed)
            before.append(served.mean())
            usable = d["is_dormant"] | (d["is_tree"] & ~failed[d["child"]])
            r, w = heal(d["indptr"], d["indices"], usable, served)
            healed.append(served.mean())
            rounds.append(r)
            woken.append(w)
        d.update(k=k, served=served,
                 row=[float(np.mean(healed)), float(np.mean(before)),
                      unhealed_service(d["depth"], k), float(np.mean(rounds)),
                      float(np.mean(woken))])
        state.time = float(k)
        return "absorbed" if state.step + 1 >= d["ks"].size else None

    def scalars(self, state: SteppedState) -> dict[str, Any]:
        d = state.data
        return {"n_nodes": d["n"], "source": d["source"], "links": d["links"],
                "tree_links": d["n"] - 1, "dormant_links": d["dormant"],
                "redundancy": d["dormant"] / d["spare"] if d["spare"] else 0.0,
                "failures": d["k"], "served_after_healing": d["row"][0],
                "served_before_healing": d["row"][1], "mean_tree_depth": float(d["depth"].mean())}

    def node(self, state: SteppedState) -> dict[str, NDArray[Any]]:
        d = state.data
        return {"served": d["served"].astype(np.float64), "depth": d["depth"].astype(np.float64)}
