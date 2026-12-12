"""Verification of invasion percolation (PM-077) against Wilkinson and Willemsen (1983)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

from unde import analytic, simulate
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.models import get
from unde.run.config import InitSpec, StopSpec
from unde.substrates import erdos_renyi, lattice
from unde.substrates.static import StaticGraph


def _cylinder(side: int) -> tuple[StaticGraph, np.ndarray]:
    """The paper's two-dimensional geometry: a square lattice of ``side`` by ``2 side``
    sites, periodic across (the short direction), open along.  Returns the graph and
    the node numbers arranged as rows; the invader starts on row 0 and the defender
    leaves through the last row."""
    idx = np.arange(2 * side * side).reshape(2 * side, side)
    src = np.concatenate([idx.ravel(), idx[:-1].ravel()])
    dst = np.concatenate([np.roll(idx, -1, axis=1).ravel(), idx[1:].ravel()])
    return StaticGraph.from_edges(idx.size, src, dst), idx


def _reference(g: StaticGraph, r: np.ndarray, seeds: list[int], sink: list[int],
               trapping: bool) -> tuple[np.ndarray, set[int], int]:
    """The rule of Sec. 2 written out directly: at each step look at every defender
    site next to the invader and take the one with the smallest random number; with
    trapping, first find (with SciPy, over the whole graph) the defender sites no
    longer joined to a defender sink site and exclude them for good.
    Returns the order of invasion, the trapped sites and the breakthrough step."""
    n = g.n_nodes
    a = g.to_scipy()
    invaded = np.zeros(n, bool)
    invaded[seeds] = True
    trapped = np.zeros(n, bool)
    order = np.full(n, -1)
    order[seeds] = 0
    step = breakthrough = 0
    while True:
        if trapping:
            free = np.flatnonzero(~invaded & ~trapped)
            _k, label = connected_components(a[free][:, free], directed=False)
            exits = np.isin(free, sink)
            good = np.unique(label[exits])
            trapped[free[~np.isin(label, good)]] = True
        boundary = np.flatnonzero(~invaded & ~trapped & (a @ invaded.astype(float) > 0))
        if not boundary.size:
            return order, set(np.flatnonzero(trapped).tolist()), breakthrough
        x = int(boundary[np.argmin(r[boundary])])
        step += 1
        invaded[x] = True
        order[x] = step
        if x in sink and not breakthrough:
            breakthrough = step


@pytest.mark.parametrize("trapping", ["off", "on"])
def test_matches_reference_implementation(trapping: str) -> None:
    """Step for step the same order of invasion, the same trapped sites and the same
    breakthrough step as a direct, unoptimised statement of the paper's rule that uses
    the run's own random numbers.  Random graphs and a small open square lattice."""
    cases: list[tuple[StaticGraph, list[int], list[int]]] = [
        (erdos_renyi(160, 3.0, seed=2), [0, 1, 2], [150, 151, 152, 153]),
        (erdos_renyi(120, 2.2, seed=5), [7], [100]),
        (lattice([9, 8], periodic=False), list(range(8)), list(range(64, 72))),
        (lattice([7, 7], periodic=False), [24], [0, 6, 42, 48]),
    ]
    for g, seeds, sink in cases:
        for seed in range(10):
            common: dict[str, Any] = {"sink": sink, "trapping": trapping, "initial": seeds, "seed": seed}
            end = simulate("PM-077", g, stop_at="end", **common)
            order, trapped, breakthrough = _reference(g, end.node["random_number"], seeds, sink,
                                                      trapping == "on")
            assert np.array_equal(end.node["invasion_order"], order)
            assert set(np.flatnonzero(end.node["final_state"] == 2).tolist()) == trapped
            assert end.scalars["breakthrough_move"] == breakthrough
            assert end.scalars["n_trapped"] == len(trapped)
            assert end.scalars["n_invaded"] == np.count_nonzero(order >= 0)
            first = simulate("PM-077", g, **common)  # default: stop at breakthrough
            assert np.array_equal(first.node["random_number"], end.node["random_number"])
            if breakthrough:
                assert first.scalars["n_moves"] == breakthrough == first.scalars["breakthrough_move"]
                assert np.array_equal(first.node["invasion_order"] >= 0,
                                      (order >= 0) & (order <= breakthrough))
            else:  # the sink cannot be reached: the run ends when nothing can be taken
                assert first.scalars["breakthrough_move"] == 0
                assert np.array_equal(first.node["invasion_order"], order)
            if trapping == "off" and breakthrough:
                assert not trapped


def test_breakthrough_is_at_the_spanning_threshold() -> None:
    """Sec. 3: paint red the sites whose random numbers are at most p*, the smallest
    level at which the red sites join the two ends.  Without trapping, invasion
    percolation up to breakthrough 'takes place on a subset of points of the red
    cluster'; hence the largest number it accepts is exactly p*.  p* is found here by
    adding sites in order of their random numbers until the ends are joined."""
    g, idx = _cylinder(24)
    a = g.to_scipy()
    seeds, sink = idx[0].tolist(), idx[-1].tolist()
    levels = []
    for seed in range(8):
        run = simulate("PM-077", g, sink=sink, initial=seeds, seed=seed)
        r = run.node["random_number"]
        invaded = run.node["final_state"] == 1

        def red_cluster(level: float, r: np.ndarray = r) -> np.ndarray:
            red = r <= level
            red[seeds] = True
            nodes = np.flatnonzero(red)
            _k, label = connected_components(a[nodes][:, nodes], directed=False)
            return nodes[np.isin(label, label[np.isin(nodes, seeds)])]

        others = np.sort(np.delete(r, seeds))
        lo, hi = 0, others.size - 1  # smallest index whose level joins the ends
        while lo < hi:
            mid = (lo + hi) // 2
            if np.isin(sink, red_cluster(float(others[mid]))).any():
                hi = mid
            else:
                lo = mid + 1
        p_star = float(others[lo])
        assert run.scalars["largest_accepted"] == p_star
        assert np.isin(np.flatnonzero(invaded), red_cluster(p_star)).all()
        assert np.count_nonzero(invaded[sink]) == 1
        levels.append(p_star)
    # the paper: p* is about p_c on average (0.5923 for the square lattice, its Table 1);
    # on this small lattice (24 by 48) only rough agreement can be expected
    assert np.mean(levels) == pytest.approx(analytic.invasion_percolation_reported()["square"]["pc"], abs=0.05)


def test_bond_version_grows_the_minimum_spanning_tree() -> None:
    """Bond version without trapping: always taking the boundary edge with the smallest
    number is Prim's construction of the minimum spanning tree.  Run to the end from
    one node, the edges taken must be exactly the minimum spanning tree that SciPy
    computes from the same numbers (they are distinct, so the tree is unique), and the
    numbers accepted up to breakthrough must peak at the largest edge on the tree
    path from start to sink."""
    spec = get("PM-077")
    rule = spec.rule_for("bond")
    engine = engine_for("E10", rule)
    g = lattice([12, 11], periodic=True)
    sink = [77]
    params = spec.resolve_params({"sink": sink, "stop_at": "end"})
    compiled = engine.compile(spec, g, params, "bond")
    for seed in range(5):
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=[3]), seed)
        assert engine.advance(state, StopSpec()) == "absorbed"
        r, via = state.data["r"], state.data["via"]
        weights = sp.csr_array((r, g.indices, g.indptr), shape=(g.n_nodes, g.n_nodes))
        assert (abs(weights - weights.T) > 0).nnz == 0, "one number per undirected edge"
        tree = minimum_spanning_tree(weights).tocoo()
        want = {(min(i, j), max(i, j)) for i, j in zip(tree.row.tolist(), tree.col.tolist(), strict=True)}
        rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
        taken = [int(j) for j in via if j >= 0]
        got = {(min(int(rows[j]), int(g.indices[j])), max(int(rows[j]), int(g.indices[j]))) for j in taken}
        assert len(taken) == g.n_nodes - 1 and got == want
        assert r[taken].sum() == pytest.approx(tree.data.sum(), rel=1e-12)
        # the largest number accepted up to breakthrough: the bottleneck of the tree path 3 -> 77
        order = state.data["order"]
        before = [j for j in taken if order[g.indices[j]] <= order[77]]
        node, bottleneck = 77, 0.0
        while node != 3:
            bottleneck = max(bottleneck, float(r[via[node]]))
            node = int(rows[via[node]])
        assert max(r[before]) == bottleneck
        first = engine.initialise(engine.compile(spec, g, spec.resolve_params({"sink": sink}), "bond"),
                                  InitSpec(mode="nodes", nodes=[3]), seed)
        engine.advance(first, StopSpec())
        assert engine.scalars(first)["largest_accepted"] == bottleneck  # type: ignore[attr-defined]
        assert engine.scalars(first)["n_moves"] == order[77]  # type: ignore[attr-defined]


def _invader_fraction(side: int, runs: int, trapping: str, seed: int) -> tuple[float, float]:
    """Mean and standard error of the invader's share of the central ``side`` by ``side``
    region at breakthrough (the paper's S_I)."""
    spec = get("PM-077")
    engine = engine_for("E10", spec.rule)
    g, idx = _cylinder(side)
    compiled = engine.compile(spec, g, spec.resolve_params({"sink": idx[-1].tolist(), "trapping": trapping}))
    init = InitSpec(mode="nodes", nodes=idx[0].tolist())
    centre = idx[side // 2: side // 2 + side].ravel()
    shares = []
    for s in derive_seeds(seed, runs):
        state = engine.initialise(compiled, init, int(s))
        engine.advance(state, StopSpec())
        shares.append(float(np.mean(state.codes[centre] == 1)))
    return float(np.mean(shares)), float(np.std(shares, ddof=1) / math.sqrt(runs))


def _exponent(points: dict[int, tuple[float, float]]) -> tuple[float, float]:
    """Weighted least-squares slope of log S_I against log L, sign reversed, and its standard error."""
    sides = np.array(sorted(points), dtype=float)
    mean = np.array([points[int(s)][0] for s in sides])
    err = np.array([points[int(s)][1] for s in sides])
    design = np.vstack([np.log(sides), np.ones(sides.size)]).T
    w = (mean / err) ** 2
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    coef = cov @ (design.T @ (w * np.log(mean)))
    return -float(coef[0]), float(math.sqrt(cov[0, 0]))


def test_invader_fraction_exponent_without_trapping() -> None:
    """Eq. (2.1) and Table 2: on the square lattice, in the L by 2L geometry with
    periodic sides, the invader fraction over the central L by L region at breakthrough
    falls as L^-a with a = 0.12 (the paper: 'consistent with a universal value a ~ 0.11
    in two dimensions', errors 'of order 0.02').  L = 20, 40, 80 here; the paper used
    20 to 100.  Tolerance: the paper's 0.02 plus three standard errors of this fit."""
    points = {side: _invader_fraction(side, runs, "off", 7) for side, runs in ((20, 600), (40, 400), (80, 300))}
    a, se = _exponent(points)
    reported = analytic.invasion_percolation_reported()["square"]["a"]
    assert abs(a - reported) < 0.02 + 3 * se, (a, se)
    assert se < 0.02


def test_invader_fraction_exponent_with_trapping() -> None:
    """Eq. (2.9) and Table 2 ('Trapping 1'): with the trapping rule the invader fraction
    at breakthrough on the square lattice falls as L^-a' with a' = 0.18, a larger
    exponent than without trapping.  Same geometry, sizes and tolerance as above."""
    points = {side: _invader_fraction(side, runs, "on", 7) for side, runs in ((20, 500), (40, 400), (80, 200))}
    a, se = _exponent(points)
    reported = analytic.invasion_percolation_reported()["square"]
    assert abs(a - reported["a_trapping"]) < 0.02 + 3 * se, (a, se)
    assert se < 0.02
    # trapping lowers the invader's share at every size (same random numbers, seed for seed)
    for side in (20, 40):
        assert points[side][0] < _invader_fraction(side, 300, "off", 7)[0]
