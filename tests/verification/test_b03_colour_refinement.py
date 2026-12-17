"""Verification of PM-496, colour refinement and the 2-dimensional
Weisfeiler-Lehman method, against Cai, Fürer and Immerman, Combinatorica
12, 389-410 (1992)."""

from __future__ import annotations

import itertools
from typing import Any

import igraph as ig
import numpy as np
import pytest

from unde import simulate
from unde.analytic_cfi import cfi_gadget, cfi_graph
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-496")
Graph = tuple[int, list[tuple[int, int]], list[int]]
K5 = [(i, j) for i in range(5) for j in range(i + 1, 5)]
PETERSEN = [tuple(e) for e in ig.Graph.Famous("Petersen").get_edgelist()]


def _union(a: Graph, b: Graph) -> Graph:
    return a[0] + b[0], a[1] + [(u + a[0], v + a[0]) for u, v in b[1]], list(a[2]) + list(b[2])


def _compare(a: Graph, b: Graph, variant: str | None = None) -> dict[str, Any]:
    n, edges, colours = _union(a, b)
    g = StaticGraph.from_edges(n, np.array([u for u, _ in edges]), np.array([v for _, v in edges]))
    r = simulate(M, g, {"split": a[0]}, initial=np.array(colours, float), seed=1, variant=variant)
    assert r.stop_reason == "absorbed"
    return r.scalars


def _min_separator(t_edges: list[tuple[int, int]], n: int) -> int:
    """Definition 6.3: the smallest S whose removal leaves no component above n/2."""
    g = ig.Graph(n=n, edges=t_edges)
    for s in range(n):
        for sep in itertools.combinations(range(n), s):
            h = g.copy()
            h.delete_vertices(sep)
            if max((len(c) for c in h.connected_components()), default=0) <= n / 2:
                return s
    return n


def _ig(g: Graph) -> ig.Graph:
    return ig.Graph(n=g[0], edges=g[1])


def test_colour_refinement_misses_regular_graphs() -> None:
    """Two triangles and a hexagon are both 2-regular: 1-dim W-L leaves one
    colour class, while 2-dim W-L sees that the hexagon has paths of length
    two between non-adjacent vertices only, and tells them apart."""
    tri: Graph = (6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], [0] * 6)
    hexagon: Graph = (6, [(i, (i + 1) % 6) for i in range(6)], [0] * 6)
    one = _compare(tri, hexagon)
    assert not one["distinguished"] and one["vertex_classes"] == 1
    assert _compare(tri, hexagon, "two-dimensional")["distinguished"]


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_gadget_has_the_stated_automorphisms(k: int) -> None:
    """Lemma 6.1: with the pairs {a_i, b_i} coloured i, X_k has exactly
    2^(k-1) automorphisms, swapping the pairs in an even subset."""
    edges, colours, pairs = cfi_gadget(k)
    g = ig.Graph(n=len(colours), edges=edges)
    assert len(colours) == 2 * k + 2 ** (k - 1)
    autos = g.get_isomorphisms_vf2(color1=colours, color2=colours)
    assert len(autos) == 2 ** (k - 1)
    for p in autos:
        swapped = [i for i, (a, b) in enumerate(pairs) if p[a] == b]
        assert len(swapped) % 2 == 0


def test_twists_give_two_graphs() -> None:
    """Lemma 6.2 on K4: X^(G) with t twisted edges is isomorphic to X(G) for
    even t and to X~(G) for odd t, and X(G) is not isomorphic to X~(G)."""
    k4 = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    x, xt = cfi_graph(k4, 0), cfi_graph(k4, 1)
    assert not _ig(x).isomorphic_vf2(_ig(xt), color1=x[2], color2=xt[2])
    for twists in ([1, 4], [0, 2, 5], [0, 1, 2, 3], [5]):
        h = cfi_graph(k4, twists)
        target = x if len(twists) % 2 == 0 else xt
        assert _ig(h).isomorphic_vf2(_ig(target), color1=h[2], color2=target[2])


def test_cfi_pair_is_not_told_apart() -> None:
    """Theorem 6.4 with Theorem 5.2 (k-dim W-L equivalence is C^(k+1)
    equivalence): K5 has no separator of 2 vertices, so 1-dim W-L cannot
    tell X(K5) from X~(K5); the Petersen graph has none of 3, so 2-dim W-L
    cannot tell X(P) from X~(P), although neither pair is isomorphic."""
    assert _min_separator(K5, 5) == 3
    assert _min_separator(PETERSEN, 10) == 4
    for t_edges, variant in ((K5, None), (PETERSEN, None), (PETERSEN, "two-dimensional")):
        x, xt = cfi_graph(t_edges, 0), cfi_graph(t_edges, 1)
        assert not _ig(x).isomorphic_vf2(_ig(xt), color1=x[2], color2=xt[2])
        out = _compare(x, xt, variant)
        assert not out["distinguished"]
        assert out["stable"]


def test_almost_all_random_graphs_are_identified() -> None:
    """Babai, Erdős and Selkow (cited in Section 1): 1-dim W-L gives every
    vertex of almost every graph its own colour.  In G(50, 1/2) at least 18
    of 20 samples end with 50 classes."""
    discrete = 0
    for s in range(20):
        rng = np.random.default_rng(s)
        u, v = np.nonzero(np.triu(rng.random((50, 50)) < 0.5, 1))
        r = simulate(M, StaticGraph.from_edges(50, u, v), {"split": 0}, seed=s)
        discrete += r.scalars["vertex_classes"] == 50
    assert discrete >= 18


def test_refinement_stabilises_within_n_rounds() -> None:
    """Every round before the last splits a class, so the stable colouring
    comes within n rounds; it is equitable (vertices of one colour have the
    same number of neighbours of every colour)."""
    for s in range(5):
        rng = np.random.default_rng(100 + s)
        n = 40
        u, v = np.nonzero(np.triu(rng.random((n, n)) < 0.08, 1))
        g = StaticGraph.from_edges(n, u, v)
        r = simulate(M, g, {"split": 0}, seed=s)
        assert r.stop_reason == "absorbed" and r.scalars["rounds"] <= n
        classes = r.series["vertex colour classes"]
        assert np.all(np.diff(classes)[:-1] > 0) and classes[-1] == classes[-2]  # last round splits nothing
        col = r.node["colour"]
        ptr, idx = np.asarray(g.indptr), np.asarray(g.indices)
        counts = {w: np.bincount(col[idx[ptr[w]:ptr[w + 1]]], minlength=col.max() + 1) for w in range(n)}
        for c in np.unique(col):
            members = np.flatnonzero(col == c)
            assert all(np.array_equal(counts[int(members[0])], counts[int(w)]) for w in members)
