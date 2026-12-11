"""Verification of engine E10: percolation, k-core, interdependent networks."""

from __future__ import annotations

import igraph as ig
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from unde import analytic, ensemble, simulate
from unde.engines import ENGINES
from unde.models import get
from unde.run.config import InitSpec, StopSpec
from unde.substrates import erdos_renyi, interdependent, multilayer, path
from unde.substrates.static import StaticGraph


def _largest(matrix: sp.csr_array, nodes: np.ndarray) -> int:
    """Size of the largest connected component of the subgraph induced on ``nodes``."""
    if nodes.size == 0:
        return 0
    sub = matrix[nodes][:, nodes]
    _n, label = connected_components(sub, directed=False)
    return int(np.bincount(label).max())


@pytest.mark.parametrize("model", ["site-percolation", "bond-percolation"])
def test_percolation_components_match_scipy(model: str) -> None:
    """The reported giant component is the largest connected component, computed
    independently with SciPy from the same set of kept nodes or edges."""
    g = erdos_renyi(3000, 3.0, seed=5)
    spec = get("PM-073" if model == "site-percolation" else "PM-074")
    engine = ENGINES["E10"]
    a = g.to_scipy()
    for seed, q in enumerate([0.2, 0.4, 0.6, 0.9]):
        compiled = engine.compile(spec, g, {"occupation": q})
        state = engine.initialise(compiled, InitSpec(), seed)
        assert engine.advance(state, StopSpec()) == "absorbed"
        sc = engine.scalars(state)  # type: ignore[attr-defined]
        codes = state.codes
        if model == "site-percolation":
            kept = np.flatnonzero(codes != 0)
            assert sc["n_occupied"] == kept.size
            expected = _largest(a, kept)
            sub = a[kept][:, kept]
        else:
            keep = state.data["keep"]
            sub = sp.csr_array((keep.astype(float), g.indices.copy(), g.indptr.copy()), shape=a.shape)
            sub.eliminate_zeros()
            assert (abs(sub - sub.T) > 0).nnz == 0, "kept edges must be symmetric"
            assert sc["n_bonds"] == sub.nnz // 2
            kept = np.arange(g.n_nodes)
            expected = _largest(sub, kept)
        assert sc["giant_size"] == expected
        # the nodes marked as giant form one connected component of that size
        marked = np.flatnonzero(codes[kept] == 2)
        n_comp, _ = connected_components(sub[marked][:, marked], directed=False)
        assert marked.size == expected and (n_comp == 1 or expected == 0)


@pytest.mark.parametrize("q", [0.3, 0.5, 0.8])
def test_site_percolation_matches_generating_function(q: float) -> None:
    """Callaway et al. (2000), Eqs. (5), (6), (14), (15) for Poisson degrees:
    S = q[1 - G0(u)], u = 1 - q + q G1(u); and no giant component below
    q_c = 1/G1'(1) = 1/z (Eq. 12)."""
    z = 4.0
    g = erdos_renyi(100_000, z, seed=11)
    e = ensemble("PM-073", g, occupation=q, n=20, seed=1)
    assert e.scalars["giant_fraction"].mean() == pytest.approx(analytic.poisson_site_percolation(z, q), abs=0.004)
    below = ensemble("PM-073", g, occupation=0.8 / z, n=20, seed=2)
    assert below.scalars["giant_fraction"].max() < 0.005
    assert analytic.poisson_site_percolation(z, 0.8 / z) < 1e-6


@pytest.mark.parametrize("q", [0.3, 0.5, 0.8])
def test_bond_percolation_matches_generating_function(q: float) -> None:
    """Callaway et al. (2000), Eq. (7) with H1 from Eq. (5): S = 1 - G0(u)."""
    z = 4.0
    g = erdos_renyi(100_000, z, seed=12)
    e = ensemble("PM-074", g, occupation=q, n=20, seed=1)
    assert e.scalars["giant_fraction"].mean() == pytest.approx(analytic.poisson_bond_percolation(z, q), abs=0.004)
    assert e.scalars["n_bonds"].mean() == pytest.approx(q * g.n_edges, rel=0.005)
    below = ensemble("PM-074", g, occupation=0.8 / z, n=20, seed=2)
    assert below.scalars["giant_fraction"].max() < 0.005


def test_k_core_matches_igraph_coreness() -> None:
    """The k-core is exactly the set of nodes with coreness >= k (igraph), with
    and without random damage; with damage, coreness is taken on the survivors."""
    g = erdos_renyi(4000, 6.0, seed=3)
    edges = np.column_stack([np.repeat(np.arange(g.n_nodes), np.diff(g.indptr)), g.indices])
    edges = edges[edges[:, 0] < edges[:, 1]]
    full = ig.Graph(n=g.n_nodes, edges=edges.tolist())
    core = np.asarray(full.coreness())
    for k in range(1, 7):
        r = simulate("PM-076", g, k=k)
        assert np.array_equal(r.node["final_state"] == 2, core >= k)
        assert r.scalars["core_size"] == int((core >= k).sum())
    for seed in range(3):
        r = simulate("PM-076", g, k=3, occupation=0.7, seed=seed)
        kept = np.flatnonzero(r.node["final_state"] != 0)
        assert r.scalars["n_occupied"] == kept.size
        sub = full.induced_subgraph(kept.tolist())
        expect = np.zeros(g.n_nodes, bool)
        expect[kept] = np.asarray(sub.coreness()) >= 3
        assert np.array_equal(r.node["final_state"] == 2, expect)


@pytest.mark.parametrize(("k", "p"), [(2, 1.0), (3, 1.0), (5, 1.0), (6, 1.0), (3, 0.5), (5, 0.8), (7, 0.9)])
def test_k_core_matches_theory_on_poisson_graphs(k: int, p: float) -> None:
    """Dorogovtsev, Goltsev, Mendes (2006), Eqs. (4) and (11), mean degree 10.
    (k = 7 at p = 0.9 is below the 7-core threshold: both theory and simulation
    give no core.  The 7-core itself, which sits close to its threshold, is
    checked on a larger graph in test_k_core_disappears_discontinuously.)"""
    z = 10.0
    g = erdos_renyi(100_000, z, seed=21)
    e = ensemble("PM-076", g, k=k, occupation=p, n=10, seed=k)
    assert e.scalars["core_fraction"].mean() == pytest.approx(analytic.poisson_k_core(z, k, p), abs=0.004)


def test_k_core_disappears_discontinuously() -> None:
    """Dorogovtsev et al. (2006), Fig. 2 text, Erdős–Rényi graph with z1 = 10: the
    highest core 'vanishes at Q ≈ 1.2%' of nodes removed, against Q ≈ 90% for
    ordinary percolation, and for k >= 3 the core appears with 'a jump of the
    order parameter as at a first order phase transition'.

    From Eqs. (4), (8), (11): the highest core at z1 = 10 is the 7-core (no
    8-core at p = 1); it exists down to p = 0.9875 (Q = 1.25%) and there still
    holds 65% of the nodes.  The simulation is compared on a 10^6-node graph,
    because this close to the threshold a 10^5-node graph is 0.004 low."""
    z = 10.0
    assert analytic.poisson_k_core(z, 8, 1.0) == 0.0
    lo, hi = 0.9, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if analytic.poisson_k_core(z, 7, mid) > 0 else (mid, hi)
    assert 1 - hi == pytest.approx(0.012, abs=0.001)          # 'Q ≈ 1.2%'
    assert analytic.poisson_k_core(z, 7, hi) > 0.6            # a jump, not a continuous onset
    assert analytic.poisson_site_percolation(z, 0.1001) < 1e-3  # ordinary percolation: Q ≈ 90%
    assert analytic.poisson_site_percolation(z, 0.11) > 0.01
    g = erdos_renyi(1_000_000, z, seed=22)
    full = ensemble("PM-076", g, k=7, n=3).scalars["core_fraction"]
    assert full.mean() == pytest.approx(analytic.poisson_k_core(z, 7, 1.0), abs=0.002)
    assert ensemble("PM-076", g, k=8, n=1).scalars["core_fraction"][0] == 0.0
    damaged = ensemble("PM-076", g, k=7, occupation=0.97, n=3, seed=1).scalars["core_fraction"]
    assert damaged.max() == 0.0                               # 3% removed: beyond the threshold
    safe = ensemble("PM-076", g, k=7, occupation=0.995, n=3, seed=2).scalars["core_fraction"]
    assert safe.mean() == pytest.approx(analytic.poisson_k_core(z, 7, 0.995), abs=0.004)


def _mutual_clusters_reference(a: sp.csr_array, b: sp.csr_array, alive: np.ndarray) -> np.ndarray:
    """Independent implementation of Buldyrev et al.'s Sec. II procedure with
    SciPy: alternately delete, in one layer, every edge whose ends are in
    different clusters of the other layer, until nothing changes.  Returns a
    cluster label per node (-1 for removed nodes)."""
    n = alive.size
    mats = [sp.coo_array(a), sp.coo_array(b)]
    group = np.where(alive, 0, -1)
    stage = 0
    while True:
        m = mats[stage % 2]
        ok = alive[m.row] & alive[m.col] & (group[m.row] == group[m.col])
        cut = sp.coo_array((np.ones(int(ok.sum())), (m.row[ok], m.col[ok])), shape=(n, n))
        _c, label = connected_components(cut, directed=False)
        new = np.where(alive, label, -1)
        same = stage >= 1 and np.unique(new[alive]).size == np.unique(group[alive]).size
        group = new
        stage += 1
        if same:
            return group


def test_mutual_percolation_matches_brute_force() -> None:
    """Small cases: a hand-worked example, an independent implementation, and
    the defining property of the result (every final cluster is connected within
    itself in both layers)."""
    # Hand example.  A is the path 0-1-2-3; B has only the edges 0-1 and 2-3.
    # Stage 1 (A): one cluster.  Stage 2 (B): {0,1}, {2,3}.  Stage 3 (A, with the
    # edge 1-2 cut because its ends are in different B-clusters): {0,1}, {2,3}.
    a = path(4)
    b = StaticGraph.from_edges(4, [0, 2], [1, 3])
    r = simulate("PM-080", multilayer([a, b]), p=1.0)
    assert r.scalars["giant_size"] == 2 and r.stop_reason == "absorbed"

    engine = ENGINES["E10"]
    spec = get("PM-080")
    for seed in range(40):
        n = 60
        ga = erdos_renyi(n, 2.5, seed=seed)
        gb = erdos_renyi(n, 2.5, seed=1000 + seed)
        compiled = engine.compile(spec, multilayer([ga, gb]), {"p": 0.85})
        state = engine.initialise(compiled, InitSpec(), seed)
        engine.advance(state, StopSpec())
        alive = state.codes != 0
        ref = _mutual_clusters_reference(ga.to_scipy(), gb.to_scipy(), alive)
        sizes = np.bincount(ref[alive]) if alive.any() else np.zeros(1, int)
        assert engine.scalars(state)["giant_size"] == int(sizes.max())  # type: ignore[attr-defined]
        got = state.data["group"]
        # same partition (labels may differ)
        pairs = {(int(x), int(y)) for x, y in zip(got[alive], ref[alive], strict=True)}
        assert len(pairs) == np.unique(ref[alive]).size == np.unique(got[alive]).size
        for lab in np.unique(got[alive]):
            members = np.flatnonzero(got == lab)
            for mat in (ga.to_scipy(), gb.to_scipy()):
                ncomp, _ = connected_components(mat[members][:, members], directed=False)
                assert ncomp == 1


@pytest.mark.parametrize("p", [0.7, 0.8, 0.9, 1.0])
def test_mutual_percolation_matches_er_theory(p: float) -> None:
    """Buldyrev et al. (2010), Eqs. (15)-(17), two Erdős–Rényi layers with <k> = 4:
    P_inf = p (1 - f)^2 with f = exp[-4 p (1 - f)^2]."""
    k = 4.0
    theory = analytic.mutual_percolation_er(k, k, p)
    vals = []
    for seed in range(4):
        m = interdependent(100_000, k, seed=10 * seed)
        vals.append(ensemble("PM-080", m, p=p, n=4, seed=seed).scalars["giant_fraction"])
    assert np.mean(vals) == pytest.approx(theory, abs=0.005)


def test_mutual_percolation_threshold() -> None:
    """p_c = 2.4554 / <k> and P_inf(p_c) = 1.2564 / <k> (text after Eq. 22).

    The fixed-point solution used for comparison reproduces both constants: its
    own threshold, found by bisection, is 2.4554/<k> to the four decimals
    printed, and its value just above is 1.2564/<k> (the component then grows
    like a square root, so 'just above' means within 10^-5).  The simulation has
    no giant mutual component 10% below p_c and one at least as large as the
    critical value 10% above."""
    k = 4.0
    pc = analytic.mutual_percolation_er_threshold(k)
    lo, hi = 0.5 * pc, 1.5 * pc
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if analytic.mutual_percolation_er(k, k, mid) > 0 else (mid, hi)
    assert hi * k == pytest.approx(2.4554, abs=5e-5)
    assert analytic.mutual_percolation_er(k, k, hi * 1.00001) == pytest.approx(1.2564 / k, abs=0.002)
    # unequal degrees: the general fixed point also reproduces the paper's
    # symmetric constant when a = b, and is symmetric in (a, b)
    assert analytic.mutual_percolation_er(3.0, 5.0, 0.8) == pytest.approx(
        analytic.mutual_percolation_er(5.0, 3.0, 0.8), abs=1e-12)
    m = interdependent(100_000, k, seed=4)
    below = ensemble("PM-080", m, p=0.9 * pc, n=6, seed=1)
    above = ensemble("PM-080", m, p=1.1 * pc, n=6, seed=1)
    assert below.scalars["giant_fraction"].max() < 0.002
    assert above.scalars["giant_fraction"].min() > 1.2564 / k
