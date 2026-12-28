"""PM-521, LRU cache networks and the a-NET approximation.

Checked against E. J. Rosensweig, J. Kurose and D. Towsley, 'Approximate
models for general cache networks' (IEEE INFOCOM 2010, submitted text of
August 2009): a-NET solves Eqs. (3)-(6); on the 10 x 10 torus of Figure 1
it underestimates the misses at nearly every cache by up to about 18%; on
the chain of Figures 3-4 the error grows towards the source and disappears
when the IRM violation is removed (SIM-IRM against APP-DRIVEN); wider trees
(Figure 5) and denser random graphs (Figure 10) are approximated better.
The single-cache approximation is checked against simulation and the exact
LRU model first.
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.engines.e11_cache_network import (
    anet_iteration,
    characteristic_time,
    exact_lru,
    simulate_single_irm,
    zipf_popularity,
)
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph, erdos_renyi, lattice, path

MODEL = next(spec for spec in SPECS if spec.id == "PM-521")


def _tree(k: int, depth: int) -> StaticGraph:
    """Complete k-ary tree, root 0, children of u at k u + 1 .. k u + k."""
    n = sum(k ** d for d in range(depth + 1))
    src = [(u - 1) // k for u in range(1, n)]
    return StaticGraph.from_edges(n, src, list(range(1, n)))


def _levels(graph: StaticGraph) -> np.ndarray:
    """Height of each node above the leaves (0: leaves) of a rooted tree at node 0."""
    n = graph.n_nodes
    depth = np.zeros(n, dtype=int)
    order = [0]
    seen = {0}
    for u in order:
        for w in graph.indices[graph.indptr[u]:graph.indptr[u + 1]].tolist():
            if w not in seen:
                seen.add(w)
                depth[w] = depth[u] + 1
                order.append(w)
    return depth.max() - depth


def test_single_cache_approximation_matches_irm_simulation() -> None:
    """For an isolated LRU cache under IRM the approximation used for contents() agrees with
    simulation (Zipf 1, 500 files, cache 50: miss probability within 2%), and the exact LRU
    model agrees with simulation on a tiny case."""
    p = zipf_popularity(500, 1.0)
    q = characteristic_time(p, 50)
    assert abs(q.sum() - 50) < 1e-9
    hits, reqs = simulate_single_irm(np.cumsum(p), 50, 2_000_000, 100_000, 3)
    sim_miss = 1 - hits.sum() / reqs.sum()
    assert abs(sim_miss / float(np.dot(p, 1 - q)) - 1) < 0.02
    p6 = np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
    q6 = exact_lru(p6, 2)
    hits, reqs = simulate_single_irm(np.cumsum(p6), 2, 2_000_000, 1000, 5)
    assert abs(q6.sum() - 2) < 1e-12
    assert np.allclose(hits / reqs, q6, atol=4e-3)


def test_anet_solves_equations_3_to_6() -> None:
    """At convergence r = lambda + forwarded misses (Eq. 3), m = r (1 - q) (Eq. 6), every
    cache holds |v| files on average (Eq. 5), and leaves of a tree see only their exogenous
    stream."""
    graph = _tree(3, 3)
    run = simulate(MODEL, graph, {"requests": 0}, seed=2, variant="sources_first")
    ev = run.events
    r, q, nxt = ev["rates"], ev["in_cache"], ev["next_hop"]
    m = r * (1 - q)
    lam = np.repeat(zipf_popularity(500, 1.0)[None, :], graph.n_nodes, axis=0)
    r2, _, _ = anet_iteration(m, lam, nxt, 50, "characteristic_time")
    assert np.abs(r2 - r).max() < 1e-6
    assert np.allclose(q.sum(axis=1), 50)
    leaves = _levels(graph) == 0
    assert np.allclose(r[leaves], lam[leaves])


def test_torus_anet_underestimates_misses() -> None:
    """Figure 1: 10 x 10 torus, 500 files, caches of 50, 4 sources, Zipf 1. a-NET predicts
    fewer misses than the simulation at nearly every cache (MPR > 1), by at most about 20%,
    and fewer hops per request (Section V)."""
    s = simulate(MODEL, lattice([10, 10], periodic=True),
                 {"requests": 2_000_000, "warmup": 300_000}, seed=1).scalars
    mpr = np.array(s["mpr"])
    assert np.mean(mpr > 1) > 0.9 and mpr.max() < 1.25
    assert 1.02 < s["mean_mpr"] < 1.15
    assert s["predicted_hops"] < s["simulated_hops"]


def test_chain_error_grows_towards_the_source_and_vanishes_without_irm_violation() -> None:
    """Figures 3-4: a chain of h = 10 caches with the source beyond the last one. SIM/APP is
    about 1 at the leaf and grows towards the source; the pseudo-simulation with IRM traffic
    at each cache's simulated input distribution (SIM-IRM) against the single-cache
    approximation fed that same distribution (APP-DRIVEN) is close to 1 everywhere."""
    run = simulate(MODEL, path(10), {"sources": 1, "requests": 3_000_000, "warmup": 300_000},
                   seed=4, variant="sources_first")
    mpr = np.array(run.scalars["mpr"])        # node 0 next to the source, node 9 the leaf
    assert abs(mpr[9] - 1) < 0.03
    assert mpr[:3].mean() > mpr[9] + 0.03
    incoming = run.events["simulated_incoming"]
    for v in (0, 2, 5):
        dist = incoming[v] / incoming[v].sum()
        q = characteristic_time(dist, 50)
        hits, reqs = simulate_single_irm(np.cumsum(dist), 50, 1_500_000, 100_000, 10 + v)
        pseudo = 1 - hits.sum() / reqs.sum()
        assert abs(pseudo / float(np.dot(dist, 1 - q)) - 1) < 0.03


def test_wider_trees_are_approximated_better() -> None:
    """Figure 5: in complete k-ary trees with the source at the root, the MPR above the leaves
    moves towards 1 as the branch factor grows (k = 2 against k = 5)."""
    out = {}
    for k, depth in ((2, 4), (5, 3)):
        g = _tree(k, depth)
        s = simulate(MODEL, g, {"sources": 1, "requests": 3_000_000, "warmup": 300_000}, seed=6,
                     variant="sources_first").scalars
        mpr = np.array(s["mpr"])
        lev = _levels(g)
        out[k] = float(np.nanmean(mpr[lev > 0]))
        assert abs(np.nanmean(mpr[lev == 0]) - 1) < 0.02
    assert out[2] > out[5] > 0.99


def test_denser_random_graphs_are_approximated_better() -> None:
    """Figure 10: random graphs on 400 nodes with 10 sources; the mean MPR is closer to 1 the
    more links the graph has."""
    mean = {}
    for k in (8, 80):
        g = erdos_renyi(400, k, seed=3)
        s = simulate(MODEL, g, {"sources": 10, "requests": 3_000_000, "warmup": 400_000},
                     seed=8).scalars
        mean[k] = s["mean_mpr"]
    assert mean[8] > mean[80] and abs(mean[80] - 1) < abs(mean[8] - 1)
