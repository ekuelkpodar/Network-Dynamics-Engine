"""Verification of PM-168 Self-avoiding walk (self-avoiding-walk rule of
engine E1).

Source: Herrero, 'Self-avoiding walks on scale-free networks', Phys. Rev. E 71,
016103 (2005), read as arXiv:cond-mat/0412658v1.  Two growing walks (Sec. II):
the kinetic growth walk picks among the unvisited neighbours and stops when
there is none; the non-reversal walk picks among the neighbours other than the
previous node and stops when the node picked was visited.
"""

from __future__ import annotations

from fractions import Fraction
from math import sqrt

import igraph as ig
import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, ensemble, simulate
from unde.substrates import complete, path, ring, star
from unde.substrates.static import StaticGraph

# eight nodes, every one with at least two neighbours, with loops of several lengths
_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3), (5, 6), (6, 7), (7, 0), (1, 6), (4, 7)]


def _graph() -> StaticGraph:
    return StaticGraph.from_edges(8, [a for a, _ in _EDGES], [b for _, b in _EDGES])


def _exact_lengths(neighbours: list[list[int]], start: int, growth: str) -> dict[tuple[int, int], Fraction]:
    """Probability of every (length, final node) of a walk from ``start``, by
    following all its possible histories with exact fractions.  Written from
    the source's description alone; shares nothing with the engine."""
    out: dict[tuple[int, int], Fraction] = {}

    def add(key: tuple[int, int], weight: Fraction) -> None:
        out[key] = out.get(key, Fraction(0)) + weight

    def walk(node: int, previous: int, visited: frozenset[int], steps: int, weight: Fraction) -> None:
        if growth == "kinetic":
            options = [v for v in neighbours[node] if v not in visited]
            if not options:
                add((steps, node), weight)
                return
            for v in options:
                walk(v, node, visited | {v}, steps + 1, weight / len(options))
        else:
            options = [v for v in neighbours[node] if v != previous]
            for v in options:
                if v in visited:
                    add((steps, node), weight / len(options))
                else:
                    walk(v, node, visited | {v}, steps + 1, weight / len(options))

    walk(start, -1, frozenset({start}), 0, Fraction(1))
    return out


def _chi2(counts: dict[tuple[int, int], int], exact: dict[tuple[int, int], Fraction], n: int) -> tuple[float, int]:
    assert set(counts) <= set(exact), set(counts) - set(exact)
    chi2 = sum((counts.get(k, 0) - n * float(p)) ** 2 / (n * float(p)) for k, p in exact.items())
    return float(chi2), len(exact) - 1


@pytest.mark.parametrize("growth", ["kinetic", "non-reversal"])
def test_length_distribution_matches_exact_enumeration(growth: str) -> None:
    """Joint distribution of the walk's length and final node on a small
    network with loops, against the exact enumeration of all histories."""
    g = _graph()
    neighbours = [sorted(g.indices[g.indptr[u]:g.indptr[u + 1]].tolist()) for u in range(8)]
    variant = None if growth == "kinetic" else "non-reversal"
    n = 40_000
    for start in (0, 3, 6):
        exact = _exact_lengths(neighbours, start, growth)
        assert sum(exact.values()) == 1 and len(exact) > 5
        e = ensemble("PM-168", g, n=n, seed=10 + start, initial=[start], variant=variant)
        assert set(e.stop_reasons.tolist()) == {"absorbed"}
        counts: dict[tuple[int, int], int] = {}
        for length, final in zip(e.scalars["length"].tolist(), e.scalars["final_node"].tolist(), strict=True):
            counts[(length, final)] = counts.get((length, final), 0) + 1
        chi2, dof = _chi2(counts, exact, n)
        assert chi2 < dof + 5 * sqrt(2 * dof), (start, chi2, dof)
    # a random start: the mean length is the average of the exact means
    mean = float(sum(sum(k[0] * p for k, p in _exact_lengths(neighbours, s, growth).items())
                     for s in range(8)) / 8)
    e = ensemble("PM-168", g, n=n, seed=77, variant=variant)
    got = e.scalars["length"].astype(float)
    assert abs(got.mean() - mean) < 4 * got.std(ddof=1) / sqrt(n)
    starts = np.bincount(e.scalars["start_node"], minlength=8)
    assert float(((starts - n / 8) ** 2 / (n / 8)).sum()) < 7 + 5 * sqrt(14)


def test_exact_special_cases() -> None:
    """Networks on which the length is known in closed form."""
    n_runs = 300
    # complete network and ring: a kinetic growth walk visits every node
    for g in (complete(9), ring(12)):
        e = ensemble("PM-168", g, n=n_runs, seed=1)
        assert np.all(e.scalars["length"] == g.n_nodes - 1)
    # ring, non-reversal: the walker goes round and meets its start after N - 1 steps
    e = ensemble("PM-168", ring(12), n=n_runs, seed=2, variant="non-reversal")
    assert np.all(e.scalars["length"] == 11)
    # a line from node i: left or right with equal probability
    e = ensemble("PM-168", path(10), n=4000, seed=3, initial=[3])
    lengths = e.scalars["length"]
    assert set(lengths.tolist()) == {3, 6}
    assert abs((lengths == 3).mean() - 0.5) < 4 * 0.5 / sqrt(4000)
    # a star: one step from the hub, two from a leaf
    assert np.all(ensemble("PM-168", star(7), n=50, seed=4, initial=[0]).scalars["length"] == 1)
    assert np.all(ensemble("PM-168", star(7), n=50, seed=4, initial=[2]).scalars["length"] == 2)
    # complete network, non-reversal: after j >= 1 steps the walker picks among the N - 2 nodes
    # other than the previous one, j - 1 of which are visited
    n_nodes, n = 12, 60_000
    survive = [1.0, 1.0]
    for j in range(1, n_nodes):
        survive.append(survive[-1] * (1 - (j - 1) / (n_nodes - 2)))
    prob = -np.diff(np.asarray([*survive, 0.0]))          # P(length = j), j = 0, 1, ...
    e = ensemble("PM-168", complete(n_nodes), n=n, seed=5, variant="non-reversal")
    counts = np.bincount(e.scalars["length"], minlength=prob.size)
    keep = prob > 0
    assert np.all(counts[~keep] == 0)
    chi2 = float(((counts[keep] - n * prob[keep]) ** 2 / (n * prob[keep])).sum())
    dof = int(keep.sum()) - 1
    assert chi2 < dof + 5 * sqrt(2 * dof), chi2
    # the non-reversal walk has no node to pick at a node with a single neighbour
    with pytest.raises(ValueError, match="at least two"):
        simulate("PM-168", path(5), variant="non-reversal")


def _walked(visit_step: NDArray[np.float64]) -> NDArray[np.int64]:
    nodes = np.flatnonzero(~np.isnan(visit_step))
    return np.asarray(nodes[np.argsort(visit_step[nodes])], np.int64)


def test_walk_never_revisits_and_single_run_equals_ensemble_member() -> None:
    """The recorded walk moves along links, enters no node twice, ends for the
    stated reason, and a single run reproduces the same member of an ensemble."""
    g = _scale_free(400, 3.0, 3, seed=1)
    a = g.to_scipy().toarray()
    for variant in (None, "non-reversal"):
        e = ensemble("PM-168", g, n=12, seed=6, variant=variant)
        for r in range(12):
            res = simulate("PM-168", g, seed=6, realisation=r, variant=variant)
            walk = _walked(res.node["visit_step"])
            length = res.scalars["length"]
            assert res.stop_reason == "absorbed"
            assert length == e.scalars["length"][r] and res.scalars["final_node"] == e.scalars["final_node"][r]
            assert walk.size == length + 1 == np.unique(walk).size
            assert walk[0] == res.scalars["start_node"] and walk[-1] == res.scalars["final_node"]
            assert np.all(a[walk[:-1], walk[1:]] == 1)
            assert np.array_equal(np.sort(res.node["visit_step"][walk]), np.arange(length + 1))
            assert res.series["visited"][-1] == length and res.series["unvisited"][-1] == g.n_nodes - length - 1
            assert res.series["separation from start"][0] == 0
            assert np.all(np.abs(np.diff(res.series["separation from start"])) <= 1)
            if variant is None:  # blocked: every neighbour of the last node was visited
                last = walk[-1]
                assert np.all(np.isin(g.indices[g.indptr[last]:g.indptr[last + 1]], walk))
        # a step limit cuts the walk short and is reported as such
        cut = simulate("PM-168", g, seed=6, variant=variant, max_steps=3)
        assert cut.stop_reason == "step-limit" and cut.scalars["length"] == 3
        cut_many = ensemble("PM-168", g, n=5, seed=6, variant=variant, max_steps=3)
        assert set(cut_many.stop_reasons.tolist()) == {"step-limit"}


def _scale_free(n: int, gamma: float, k0: int, seed: int) -> StaticGraph:
    """A network as in the source's Sec. II: the number of nodes of each degree
    k >= k0 is fixed, N_k = N k^-gamma / sum_k k^-gamma rounded, and the ends of
    links are joined at random without double links or self-links, in a single
    component (Viger-Latapy sampling of connected simple graphs)."""
    ks = np.arange(k0, n)
    pk = ks.astype(float) ** -gamma
    degrees = np.repeat(ks, np.rint(n * pk / pk.sum()).astype(int))
    if degrees.sum() % 2:
        degrees[0] += 1
    import random

    random.seed(seed)  # igraph draws from Python's generator
    edges = np.asarray(ig.Graph.Degree_Sequence(degrees.tolist(), method="vl").get_edgelist())
    g = StaticGraph.from_edges(int(degrees.size), edges[:, 0], edges[:, 1])
    assert np.array_equal(np.sort(g.out_degree), np.sort(degrees))
    return g


def test_self_intersection_length_of_eqs_15_and_17() -> None:
    """Non-reversal walks on a scale-free network with gamma = 3, k0 = 3 (the
    source's Figs. 3 and 4): survival exp(-w n^2 / 2N) (Eq. 15), mean length
    sqrt(pi N / 2w) (Eq. 17) and relative spread 0.52 (text below Eq. 17).

    The formulas are first-order approximations in n / N; the source reports
    agreement within the errors of its simulations.  The 5 % allowed here is
    for the approximation; the sampling error of the mean is 0.4 %."""
    g = _scale_free(26_000, 3.0, 3, seed=1)
    n_walks = 20_000
    e = ensemble("PM-168", g, n=n_walks, seed=2, variant="non-reversal")
    lengths = e.scalars["length"].astype(float)
    w = analytic.saw_loop_parameter(g)
    k = g.out_degree.astype(float)
    assert np.isclose(w, ((k ** 2).mean() - 2 * k.mean()) / k.mean() ** 2)          # Eq. 13
    theory = analytic.self_intersection_length_mean(g)
    assert np.isclose(theory, sqrt(np.pi * g.n_nodes / (2 * w)))                    # Eq. 17
    assert abs(lengths.mean() / theory - 1) < 0.05, (lengths.mean(), theory)
    assert abs(lengths.std() / lengths.mean() - 0.52) < 0.02
    steps = np.array([50, 100, 200, 300])
    survive = np.array([(lengths >= n).mean() for n in steps])
    assert np.allclose(survive, analytic.self_intersection_survival(g, steps), atol=0.02), survive
    # the number of walks grows by <k^2>/<k> - 1 per step while loops play no part (Eq. 6)
    assert np.isclose(analytic.saw_connective_constant(g), (k ** 2).mean() / k.mean() - 1)


def test_attrition_length_of_eq_23() -> None:
    """Kinetic growth walks on scale-free networks with gamma = 3 (the source's
    Figs. 6 and 7): mean length (x0 / k0) Gamma(1 / k0) (Eq. 23), for k0 = 3 at
    two sizes and for k0 = 5; a larger smallest degree gives longer walks.

    Eq. 23 is an approximation (walks much shorter than N, blocking at nodes of
    the smallest degree only); the source's Fig. 7 shows agreement on a
    logarithmic scale and notes that simulations run above the formula for its
    largest k0.  The 5 % allowed here is for the approximation; the sampling
    error of the mean is below 1 %."""
    n_walks = 10_000
    means = {}
    for n, k0 in ((3_300, 3), (26_000, 3), (3_300, 5)):
        g = _scale_free(n, 3.0, k0, seed=3)
        e = ensemble("PM-168", g, n=n_walks, seed=4)
        lengths = e.scalars["length"].astype(float)
        assert set(e.stop_reasons.tolist()) == {"absorbed"}
        got_k0, x0 = analytic.attrition_length_scale(g)
        assert got_k0 == k0 == int(g.out_degree.min())
        kk = g.out_degree.astype(float)
        y = (kk == k0).mean() * k0 / kk.mean() * analytic.saw_loop_parameter(g) ** (k0 - 1)   # Eq. 20
        assert np.isclose(x0 ** k0, k0 * float(g.n_nodes) ** (k0 - 1) / y)
        theory = analytic.attrition_length_mean(g)
        assert abs(lengths.mean() / theory - 1) < 0.05, (n, k0, lengths.mean(), theory)
        means[n, k0] = lengths.mean()
        if (n, k0) == (26_000, 3):
            # survival to n steps: exp(-(n / x0)^k0), Eq. 21
            steps = np.array([500, 1000, 1500, 2000])
            survive = np.array([(lengths >= s).mean() for s in steps])
            assert np.allclose(survive, np.exp(-(steps / x0) ** k0), atol=0.03), survive
    assert means[26_000, 3] > 3 * means[3_300, 3] and means[3_300, 5] > 2 * means[3_300, 3]
