"""Verification of core percolation (PM-243) against Liu, Csóka, Zhou, Pósfai (2012)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde import analytic, simulate
from unde.substrates import barabasi_albert, erdos_renyi, path, random_regular, ring, star
from unde.substrates.static import StaticGraph


def _greedy_leaf_removal(g: StaticGraph, rng: np.random.Generator) -> tuple[set[int], int]:
    """The paper's procedure, written out with sets: while there is a leaf, take one
    at random and remove it with its neighbour; then drop isolated nodes.
    Returns the core's nodes and its number of edges."""
    adj = {u: set(map(int, g.indices[g.indptr[u]:g.indptr[u + 1]])) for u in range(g.n_nodes)}
    while True:
        leaves = [u for u, nb in adj.items() if len(nb) == 1]
        if not leaves:
            break
        leaf = leaves[int(rng.integers(len(leaves)))]
        (neighbour,) = adj[leaf]
        for u in (leaf, neighbour):
            for v in adj.pop(u):
                if v in adj:
                    adj[v].discard(u)
    core = {u for u, nb in adj.items() if nb}
    return core, sum(len(adj[u]) for u in core) // 2


@pytest.mark.parametrize("mean_degree", [2.0, 3.2, 4.5])
def test_core_does_not_depend_on_removal_order(mean_degree: float) -> None:
    """The paper states that the result of greedy leaf removal is independent of the
    order of removals.  The engine's order (by node number, pass by pass) gives the
    same core, node for node, as leaves taken in random order by a separate routine."""
    for seed in range(4):
        g = erdos_renyi(400, mean_degree, seed=seed)
        r = simulate("PM-243", g)
        mine = set(np.flatnonzero(r.node["final_state"] == 2).tolist())
        for order in range(3):
            core, edges = _greedy_leaf_removal(g, np.random.default_rng(100 * seed + order))
            assert mine == core
            assert r.scalars["core_size"] == len(core) and r.scalars["core_edges"] == edges
        # a removed node is a leaf (or isolated) or the neighbour of a leaf: never both, never neither
        assert np.count_nonzero(r.node["final_state"] != 2) == g.n_nodes - len(mine)


def test_trees_have_no_core_and_leafless_graphs_are_all_core() -> None:
    """The paper's two special cases: a network without cycles has no core (its
    example: the Barabási–Albert model with m = 1); a network without leaves is
    all core (its example: regular graphs of degree k > 1)."""
    for tree in (barabasi_albert(3000, 1, seed=2), path(501), star(40)):
        assert tree.n_edges == tree.n_nodes - 1
        assert simulate("PM-243", tree).scalars["core_size"] == 0
    for g in (random_regular(2000, 3, seed=1), ring(77)):
        s = simulate("PM-243", g).scalars
        assert s["core_size"] == g.n_nodes and s["core_edges"] == g.n_edges and s["n_rounds"] == 0


@pytest.mark.parametrize("c", [3.0, 4.0, 6.0])
def test_core_matches_theory_on_poisson_graphs(c: float) -> None:
    """Eqs. (4) and (5): n_core = G(1 - alpha) - G(beta) - c (1 - beta - alpha) alpha and
    l_core = (c / 2)(1 - alpha - beta)^2, with alpha the smallest root of A(A(x)) = x.
    Erdős–Rényi graphs with N = 10^5 nodes, 20 realisations, as in the paper's Fig. 5.
    The tolerance is four standard errors of the mean over the realisations."""
    runs = [simulate("PM-243", erdos_renyi(100_000, c, seed=s)).scalars for s in range(20)]
    theory = analytic.core_percolation_poisson(c)
    for key, want in (("core_fraction", theory["n_core"]), ("core_edges_per_node", theory["l_core"])):
        values = np.array([r[key] for r in runs])
        sem = values.std(ddof=1) / math.sqrt(values.size)
        assert abs(values.mean() - want) < 4 * sem + 2e-4, (key, values.mean(), want, sem)
    # the formula for a general degree distribution, fed with one graph's degrees, agrees with
    # the Poisson simplification n_core = (1 - beta - alpha)(1 - c alpha)
    general = analytic.core_percolation(erdos_renyi(100_000, c, seed=0))
    assert general["n_core"] == pytest.approx(theory["n_core"], abs=0.01)
    assert general["l_core"] == pytest.approx(theory["l_core"], abs=0.02)


def test_core_appears_at_mean_degree_e() -> None:
    """Sec. II: for Erdős–Rényi graphs core percolation occurs at c* = e.  Below it the
    core is a vanishing fraction; above it the fraction grows continuously from zero."""
    assert analytic.core_percolation_poisson(2.5)["n_core"] < 1e-9
    assert analytic.core_percolation_poisson(math.e - 0.01)["n_core"] < 1e-9
    assert analytic.core_percolation_poisson(math.e + 0.05)["n_core"] > 1e-3
    below = [simulate("PM-243", erdos_renyi(100_000, 2.4, seed=s)).scalars["core_fraction"] for s in range(5)]
    above = [simulate("PM-243", erdos_renyi(100_000, 3.1, seed=s)).scalars["core_fraction"] for s in range(5)]
    assert max(below) < 0.002
    assert min(above) > 0.3 and np.mean(above) == pytest.approx(
        analytic.core_percolation_poisson(3.1)["n_core"], abs=0.02)
