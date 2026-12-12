"""Verification of PM-321 Rotor-router walk (rotor-walk rule of engine E1).

Source: Priezzhev, Dhar, Dhar, Krishnamurthy, 'Eulerian walkers as a model of
self-organized criticality', Phys. Rev. Lett. 77, 5079 (1996), read as
arXiv:cond-mat/9611019v1.  A walker arriving at node j turns the arrow of j to
the next outgoing link (n_j -> n_j + 1 mod tau_j) and leaves along it.  On a
closed graph it ends in an Euler circuit of length sum_j tau_j; on a graph
with a sink the recurrent arrow configurations are the spanning trees, their
number is Det(Delta), the operators that add a walker commute and obey the
source's Eq. (3), and G = Delta^-1 (Eq. 4) gives the expected number of turns.
"""

from __future__ import annotations

from itertools import pairwise, product

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, ensemble, simulate
from unde.engines.e1_rotor import rotor_steps
from unde.substrates import erdos_renyi, lattice, ring
from unde.substrates.static import StaticGraph

# seven nodes: a triangle, a square and a pendant node
_EDGES = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 2), (5, 6)]


def _small() -> StaticGraph:
    return StaticGraph.from_edges(7, [a for a, _ in _EDGES], [b for _, b in _EDGES])


def _balanced_directed() -> StaticGraph:
    """A directed graph in which every node has as many incoming as outgoing
    links: two directed cycles through node 0 and one through nodes 1 and 3."""
    arcs = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0), (1, 3), (3, 1)]
    return StaticGraph.from_edges(5, [a for a, _ in arcs], [b for _, b in arcs], directed=True)


def _neighbours(g: StaticGraph) -> list[list[int]]:
    return [sorted(int(v) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]) for u in range(g.n_nodes)]


def _reference(nb: list[list[int]], arrow: list[int], start: int, steps: int) -> tuple[list[int], list[tuple[int, int]]]:
    """The walk as the source states it, in plain Python: (i) turn the arrow of
    the walker's node to the next link, (ii) move along it.  Returns the nodes
    visited (start included) and the link directions used.  ``arrow`` is
    changed in place.  Shares nothing with the engine."""
    path, used = [start], []
    u = start
    for _ in range(steps):
        arrow[u] = (arrow[u] + 1) % len(nb[u])
        v = nb[u][arrow[u]]
        used.append((u, v))
        path.append(v)
        u = v
    return path, used


@pytest.mark.parametrize("arrows", ["random", "first"])
def test_walk_matches_a_direct_implementation(arrows: str) -> None:
    for g, seed in ((_small(), 3), (erdos_renyi(60, 4.0, seed=8), 5), (_balanced_directed(), 2)):
        if not g.directed and int(g.out_degree.min()) == 0:
            continue
        try:
            run = simulate("PM-321", g, seed=seed, max_steps=150, arrows=arrows)
        except ValueError as exc:  # the random graph may be disconnected
            assert "connected" in str(exc)
            g = lattice([5, 4], periodic=False)
            run = simulate("PM-321", g, seed=seed, max_steps=150, arrows=arrows)
        nb = _neighbours(g)
        deg = np.array([len(x) for x in nb])
        # the arrows the run started from, recovered from where they ended
        start_arrows = (run.node["arrow"] - run.node["exits"]) % deg
        if arrows == "first":
            assert not start_arrows.any()
        path, used = _reference(nb, [int(a) for a in start_arrows], int(run.scalars["start_node"]),
                                int(run.scalars["steps"]))
        assert path[-1] == run.scalars["final_node"]
        assert np.array_equal(np.bincount([u for u, _ in used], minlength=g.n_nodes), run.node["exits"])
        first = np.full(g.n_nodes, np.nan)
        for step, node in enumerate(path):
            if np.isnan(first[node]):
                first[node] = step
        assert np.array_equal(first, run.node["visit_step"], equal_nan=True)
        assert run.scalars["visited_nodes"] == len(set(path))
        assert np.array_equal(run.node["arrow_points_to"],
                              [nb[u][int(run.node["arrow"][u])] for u in range(g.n_nodes)])


@pytest.mark.parametrize("which", ["small", "lattice", "torus", "random", "directed"])
def test_closed_graph_ends_in_an_euler_circuit(which: str) -> None:
    """'All the cycles ... are of the same length sum_j tau_j.  In each such
    cycle, all bonds are visited exactly once.'"""
    g = {"small": _small, "lattice": lambda: lattice([5, 4], periodic=False),
         "torus": lambda: lattice([4, 4], periodic=True),
         "random": lambda: StaticGraph.from_edges(
             12, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 3, 7, 2], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 5, 9, 11, 8]),
         "directed": _balanced_directed}[which]()
    nb = _neighbours(g)
    deg = np.array([len(x) for x in nb])
    m = int(deg.sum())
    assert analytic.rotor_circuit_length(g) == m
    for seed in range(6):
        run = simulate("PM-321", g, seed=seed)
        assert run.stop_reason == "absorbed" and run.scalars["on_circuit"] == 1
        before = int(run.scalars["steps_before_circuit"])
        assert run.scalars["steps"] == before + m
        arrow = [int(a) for a in (run.node["arrow"] - run.node["exits"]) % deg]
        start = int(run.scalars["start_node"])
        path, _ = _reference(nb, arrow, start, before)
        state = (path[-1], tuple(arrow))
        # from here on: every link direction exactly once, then the same state again
        _, circuit = _reference(nb, arrow, path[-1], m)
        assert len(set(circuit)) == m
        assert (circuit[-1][1], tuple(arrow)) == state
        _, again = _reference(nb, arrow, state[0], m)
        assert again == circuit
        if before > 0:
            # one step earlier the walk was not yet on the circuit
            arrow = [int(a) for a in (run.node["arrow"] - run.node["exits"]) % deg]
            path, _ = _reference(nb, arrow, start, before - 1)
            _, earlier = _reference(nb, arrow, path[-1], m)
            assert len(set(earlier)) < m
        # the last recorded value of the series is the circuit length
        assert run.series["moves since a link was last repeated"][-1] == m
    many = ensemble("PM-321", g, n=40, seed=1)
    assert np.all(many.scalars["on_circuit"] == 1)
    assert np.array_equal(many.scalars["steps"], many.scalars["steps_before_circuit"] + m)


# ------------------------------------------------------------- open graph
def _open_graph() -> tuple[StaticGraph, list[int], NDArray[np.bool_]]:
    g = _small()
    sink = [6]
    is_sink = np.zeros(g.n_nodes, np.bool_)
    is_sink[sink] = True
    return g, sink, is_sink


def _add(g: StaticGraph, is_sink: NDArray[np.bool_], config: tuple[int, ...], node: int) -> tuple[tuple[int, ...], NDArray[np.int64]]:
    """The source's operator a_i: add a walker at ``node`` and let it walk
    until it leaves at the sink.  Returns the new arrows and the exits per node."""
    arrow = np.array(config, np.int64)
    turns = np.zeros(g.n_nodes, np.int64)
    u, done = rotor_steps(node, 10**6, 0, g.indptr.astype(np.int64), g.indices.astype(np.int64), arrow,
                          is_sink, turns, np.zeros(0, np.int64), np.zeros(1, np.int64), 0)
    assert is_sink[u] and done == turns.sum()
    return tuple(int(a) for a in arrow), turns


def _is_tree(nb: list[list[int]], is_sink: NDArray[np.bool_], config: tuple[int, ...]) -> bool:
    """Whether following the arrows from every node leads to a sink."""
    for u in range(len(nb)):
        seen = set()
        while not is_sink[u]:
            if u in seen:
                return False
            seen.add(u)
            u = nb[u][config[u]]
    return True


def _configs(nb: list[list[int]], is_sink: NDArray[np.bool_]) -> list[tuple[int, ...]]:
    return list(product(*[range(1 if is_sink[u] else len(nb[u])) for u in range(len(nb))]))


def test_recurrent_configurations_are_the_spanning_trees() -> None:
    """'The number of recurrent configurations R = Det(Delta)'; they are 'in one
    to one correspondence with spanning trees', obtained 'by drawing the last
    exit directions at all points'."""
    g, sink, is_sink = _open_graph()
    nb = _neighbours(g)
    free = [u for u in range(g.n_nodes) if not is_sink[u]]
    everything = _configs(nb, is_sink)
    trees = {c for c in everything if _is_tree(nb, is_sink, c)}
    delta, keep = analytic.rotor_toppling_matrix(g, sink)
    assert list(keep) == free
    assert len(trees) == analytic.rotor_recurrent_count(g, sink) == round(np.linalg.det(delta)) > 1
    # every a_i maps the set of trees onto itself: a permutation
    for i in free:
        image = {_add(g, is_sink, c, i)[0] for c in trees}
        assert image == trees
    # from any configuration, once a walker has been added at every node the arrows form a tree,
    # and configurations that are not trees are never reached from a tree
    for c in everything:
        for i in free:
            c = _add(g, is_sink, c, i)[0]
        assert c in trees
    # the engine's own run ends in such a configuration after each walker
    run = simulate("PM-321", g, variant="open", sink=sink, seed=4, max_steps=3000)
    assert run.scalars["walkers_left"] == run.events["moves"].size > 20
    assert run.events["moves"].sum() == run.events["step"][-1] <= 3000


def test_addition_operators_commute_and_satisfy_eq_3() -> None:
    """Eq. (2): [a_i, a_j] = 0.  Eq. (3): prod_j a_j^(Delta_ij) = I, that is
    'tau_i particles added at i produce the same effect as 1 particle added at
    each nearest neighbor of i'."""
    g, _, is_sink = _open_graph()
    nb = _neighbours(g)
    free = [u for u in range(g.n_nodes) if not is_sink[u]]
    everything = _configs(nb, is_sink)
    for c in everything:  # commutation holds on every configuration, recurrent or not
        for i in free:
            for j in free:
                if i < j:
                    ij = _add(g, is_sink, _add(g, is_sink, c, i)[0], j)[0]
                    ji = _add(g, is_sink, _add(g, is_sink, c, j)[0], i)[0]
                    assert ij == ji
    trees = [c for c in everything if _is_tree(nb, is_sink, c)]
    for i in free:
        for c in trees:
            a = c
            for _ in range(len(nb[i])):
                a = _add(g, is_sink, a, i)[0]
            b = c
            for j in nb[i]:
                if not is_sink[j]:
                    b = _add(g, is_sink, b, j)[0]
            assert a == b


def test_mean_moves_match_the_inverse_of_delta() -> None:
    """Eq. (4): G = Delta^-1, where G_ij is the expected number of full
    rotations of the arrow at j when a walker is added at i; 'the expected
    number of steps leaving j is G_ij Delta_jj'.  The expectation is over the
    recurrent configurations, which are equally likely."""
    g, sink, is_sink = _open_graph()
    nb = _neighbours(g)
    free = [u for u in range(g.n_nodes) if not is_sink[u]]
    trees = [c for c in _configs(nb, is_sink) if _is_tree(nb, is_sink, c)]
    big_g = analytic.rotor_expected_rotations(g, sink)
    delta, _ = analytic.rotor_toppling_matrix(g, sink)
    moves = analytic.rotor_mean_moves(g, sink)
    for row, i in enumerate(free):
        exits = np.mean([_add(g, is_sink, c, i)[1] for c in trees], axis=0)
        assert np.allclose(exits[free], big_g[row] * np.diag(delta), rtol=0, atol=1e-10)
        assert exits.sum() == pytest.approx(moves[row], abs=1e-10)
    # a long run of the engine: walkers are added at nodes drawn with equal probability
    for graph, sinks in ((g, sink), (lattice([6, 6], periodic=False), [0, 5, 30, 35])):
        expected = float(analytic.rotor_mean_moves(graph, sinks).mean())
        runs = ensemble("PM-321", graph, n=24, seed=11, variant="open", sink=sinks, max_steps=100_000)
        per_run = runs.scalars["mean_moves_per_walker"]
        # each run's mean is over thousands of walkers; the runs are independent, so their
        # spread gives the standard error (the few walkers before the arrows form a tree
        # shift a run's mean by less than that)
        error = per_run.std(ddof=1) / np.sqrt(per_run.size)
        assert abs(per_run.mean() - expected) < 5 * error and error < 0.01 * expected


def test_visited_region_on_a_line_grows_as_the_square_root_of_time() -> None:
    """Eq. (1) and below: on a line with random arrows 'the average number of
    sites visited till time t, S(t), goes as t^(1/2)'."""
    g = ring(20_001)  # long enough that the walker never comes round
    sizes = []
    for steps in (10_000, 40_000, 160_000):
        runs = ensemble("PM-321", g, n=300, seed=5, max_steps=steps)
        visited = runs.scalars["visited_nodes"]
        assert visited.max() < 5000 and np.all(runs.scalars["on_circuit"] == 0)
        sizes.append((visited.mean(), visited.std(ddof=1) / np.sqrt(visited.size)))
    for (small, e_small), (large, e_large) in pairwise(sizes):
        # four times the time, twice the sites: exponent 1/2
        exponent = np.log(large / small) / np.log(4.0)
        error = (e_small / small + e_large / large) / np.log(4.0)
        assert abs(exponent - 0.5) < 5 * error + 0.005, (exponent, error)


def test_single_run_equals_ensemble_member() -> None:
    g = lattice([7, 6], periodic=True)
    for variant, extra in ((None, {}), ("open", {"sink": [0, 20]})):
        many = ensemble("PM-321", g, n=6, seed=9, variant=variant, max_steps=4000, **extra)
        for k in (0, 3, 5):
            one = simulate("PM-321", g, seed=9, realisation=k, variant=variant, max_steps=4000, **extra)
            for name in ("steps", "start_node", "final_node", "visited_nodes"):
                assert one.scalars[name] == many.scalars[name][k], (variant, name)
            if variant == "open":
                assert one.scalars["walkers_left"] == many.scalars["walkers_left"][k]
                assert one.scalars["mean_moves_per_walker"] == pytest.approx(
                    many.scalars["mean_moves_per_walker"][k])
            else:
                assert one.scalars["steps_before_circuit"] == many.scalars["steps_before_circuit"][k]
