"""PM-394, self-healing distribution networks.

Checked against W. Quattrociocchi, G. Caldarelli and A. Scala,
'Self-healing networks: redundancy and structure', PLoS ONE 9 (2014)
e87986: the healing protocol of the Methods, the single-failure healing of
Fig. 1, the scale-free and small-world results of Fig. 2b-c and the
ordering of Fig. 3.  The source's grid curves (Fig. 2a) match the served
fraction before healing, which is checked as such; see the spec's notes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from unde import simulate
from unde.analytic_selfhealing import healing_redundancy, n_minus_k_cases, unhealed_service
from unde.engines.e10_selfhealing import _seed, heal, wilson_tree
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-394")


def _served(params: Mapping[str, float], seeds: int, variant: str | None = None
            ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    runs = [simulate(MODEL, None, params, seed=s, variant=variant) for s in range(seeds)]
    return runs[0].t, {k: np.mean([r.series[k] for r in runs], axis=0) for k in runs[0].series}


def test_healing_reaches_the_maximal_tree() -> None:
    """The distributed protocol ends with the source's component of
    (V, E_D + E_A - E_F), and with r = 1 a grid survives any single failure (Fig. 1)."""
    rng = np.random.default_rng(0)
    _seed(11)
    g = nx.convert_node_labels_to_integers(nx.grid_2d_graph(30, 30))
    n = g.number_of_nodes()
    adj = sp.csr_matrix(nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr"))
    indptr, indices = adj.indptr.astype(np.int64), adj.indices.astype(np.int64)
    parent = wilson_tree(indptr, indices, 0)
    tree = nx.Graph([(v, int(parent[v])) for v in range(n) if v != 0])
    assert nx.is_tree(tree) and tree.number_of_nodes() == n
    assert all(g.has_edge(v, int(parent[v])) for v in range(1, n))
    rows = np.repeat(np.arange(n), np.diff(indptr))
    is_tree = (parent[rows] == indices) | (parent[indices] == rows)
    child = np.where(parent[rows] == indices, rows, indices)
    for r in (0.0, 0.1, 0.5, 1.0):
        dormant = ~is_tree & (rng.random(rows.size) < r)
        dormant_pairs = {(min(a, b), max(a, b)) for a, b, d in
                         zip(rows, indices, dormant, strict=True) if d}
        # a link is dormant if either of its two slots was drawn: make both agree
        both = np.array([(min(a, b), max(a, b)) in dormant_pairs
                         for a, b in zip(rows, indices, strict=True)])
        for k in (1, 5, 40, 200):
            failed = np.zeros(n, bool)
            failed[rng.choice(np.arange(1, n), k, replace=False)] = True
            served = np.zeros(n, bool)
            for v in nx.node_connected_component(
                    nx.Graph([(v, int(parent[v])) for v in range(1, n) if not failed[v]]
                             + [(0, 0)]), 0):
                served[v] = True
            usable = both | (is_tree & ~failed[child])
            heal(indptr, indices, usable, served)
            m = sp.csr_matrix((usable.astype(float), indices, indptr), shape=(n, n))
            m.eliminate_zeros()
            _, lab = connected_components(m, directed=False)
            assert np.array_equal(served, lab == lab[0])
            if r == 1.0 and k == 1:
                assert served.all()
    assert math.isclose(healing_redundancy(4, 24, 16), 4 / 9)  # Fig. 1: p = 4/9
    assert n_minus_k_cases(10_000, 2) == 10_000 * 9_999


def test_before_healing_service_follows_tree_depths() -> None:
    """Before healing a node is served iff its path to the source is intact; the
    source's Fig. 2a grid curve is this unhealed fraction for a corner source."""
    t, s = _served({"steps": 3, "min_failures": 30, "max_failures": 300, "trials": 60}, 4)
    t = t[1:]
    before, predicted = s["served before healing"][1:], s["predicted before healing"][1:]
    assert np.max(np.abs(before - predicted)) < 0.04, (before, predicted)
    at = dict(zip(t.astype(int), predicted, strict=True))
    assert 0.3 < at[30] < 0.65 and 0.06 < at[95] < 0.3 and at[300] < 0.06, at
    # with r = 0.3 healing restores almost everything at these k, where the source's
    # grid has lost most of its service
    assert np.all(s["served after healing"][1:] > 0.9), s["served after healing"]
    # the exact formula against brute force on a path: node at depth d survives with
    # chance C(M - d, k) / C(M, k)
    depths = np.arange(6)
    want = np.mean([math.comb(5 - d, 2) / math.comb(5, 2) for d in depths])
    assert math.isclose(unhealed_service(depths, 2), want)


def test_scale_free_networks_heal_almost_fully() -> None:
    """Fig. 2b: with the hub as source, r = 0.3 and 0.5 keep almost all nodes served up
    to k = 1000, and r = 0.1 does worst."""
    final = {}
    for r in (0.1, 0.3, 0.5):
        _, s = _served({"redundancy": r, "steps": 3, "min_failures": 100,
                        "max_failures": 1000, "trials": 20}, 3, "scale_free")
        final[r] = s["served after healing"][-1]
        assert np.all(s["served after healing"][1:] >= s["served before healing"][1:])
    assert final[0.3] > 0.93 and final[0.5] > 0.95, final
    assert final[0.1] < final[0.3] < final[0.5], final


def test_long_range_links_help_a_grid() -> None:
    """Fig. 3 at r = 0.3: scale-free > small world > grid at large k; Fig. 2c: a small
    world's healing depends strongly on r; more rewiring heals more."""
    base = {"steps": 2, "min_failures": 2000, "max_failures": 2500, "trials": 10}
    served = {v: _served(base, 3, v)[1]["served after healing"][-1]
              for v in (None, "small_world", "scale_free")}
    assert served["scale_free"] > served["small_world"] > served[None] + 0.2, served
    low = _served({**base, "redundancy": 0.1, "min_failures": 1000, "max_failures": 1000},
                  3, "small_world")[1]["served after healing"][-1]
    high = _served({**base, "redundancy": 0.9, "min_failures": 1000, "max_failures": 1000},
                   3, "small_world")[1]["served after healing"][-1]
    assert high > 0.99 and high - low > 0.15, (low, high)
    few = _served({**base, "rewiring": 0.05}, 3, "small_world")[1]["served after healing"][-1]
    assert served["small_world"] > few, (few, served["small_world"])
