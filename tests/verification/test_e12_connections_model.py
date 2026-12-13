"""The symmetric connections model (PM-271; Jackson and Wolinsky 1996, Sec. 3.1).

Checked against: utilities of stars, lines and circles worked by hand; the
source's Example 1 (the 'tetrahedron' of 16 players); and its Propositions 1,
2 and 3, by listing every network of up to six players with a separate
computation written here (distances from powers of the adjacency matrix, all
networks at once), which shares no code with the engine or with
:mod:`unde.analytic`.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import NDArray

import unde
import unde.analytic as an

SPEC = unde.models.get("PM-271")
DELTA = 0.9


def _graph(n: int, edges: list[tuple[int, int]]) -> unde.StaticGraph:
    return unde.StaticGraph.from_edges(n, [e[0] for e in edges], [e[1] for e in edges])


def _final_network(run: unde.RunResult, n: int) -> NDArray[np.bool_]:
    a = np.zeros((n, n), bool)
    a[run.events["link_from"], run.events["link_to"]] = True
    return a | a.T


# ------------------------------------------------ every network of n players, at once
def _all_networks(n: int) -> NDArray[np.bool_]:
    pairs = list(itertools.combinations(range(n), 2))
    codes = np.arange(2 ** len(pairs))
    a = np.zeros((codes.size, n, n), bool)
    for k, (i, j) in enumerate(pairs):
        a[:, i, j] = a[:, j, i] = (codes >> k) & 1 == 1
    return a


def _distances(a: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Shortest path lengths in every network (0: no path, or the node itself)."""
    n = a.shape[-1]
    dist = np.zeros(a.shape, np.int64)
    reached = np.broadcast_to(np.eye(n, dtype=bool), a.shape).copy()
    walk = reached.copy()
    for t in range(1, n):
        walk = np.matmul(walk.astype(np.int64), a.astype(np.int64)) > 0
        new = walk & ~reached
        dist[new] = t
        reached |= new
    return dist


def _utilities(a: NDArray[np.bool_], delta: float, cost: float, reach: int = 0) -> NDArray[np.float64]:
    dist = _distances(a)
    worth = np.where(dist > 0, delta ** dist.astype(float), 0.0)
    if reach:
        worth[dist > reach] = 0.0
    return np.asarray(worth.sum(axis=-1) - cost * a.sum(axis=-1))


def _stable(a: NDArray[np.bool_], delta: float, cost: float, reach: int = 0) -> NDArray[np.bool_]:
    """Sec. 2.3: no player gains by cutting one of its links, and no two players can add a link
    with one of them gaining and the other not losing."""
    n = a.shape[-1]
    u = _utilities(a, delta, cost, reach)
    ok = np.ones(a.shape[0], bool)
    for i, j in itertools.combinations(range(n), 2):
        b = a.copy()
        b[:, i, j] = b[:, j, i] = ~a[:, i, j]
        v = _utilities(b, delta, cost, reach)
        gi, gj = v[:, i] - u[:, i], v[:, j] - u[:, j]
        linked = a[:, i, j]
        defeated = np.where(linked, (gi > 0) | (gj > 0), ((gi > 0) & (gj >= 0)) | ((gj > 0) & (gi >= 0)))
        ok &= ~defeated
    return ok


def _shape(a: NDArray[np.bool_]) -> str:
    n = a.shape[0]
    degree = a.sum(axis=1)
    links = int(degree.sum()) // 2
    if links == 0:
        return "empty"
    if links == n * (n - 1) // 2:
        return "complete"
    return "star" if links == n - 1 and degree.max() == n - 1 else "other"


# costs in each of the source's ranges for delta = 0.9; none makes a gain exactly zero
CHEAP = 0.05           # below delta - delta^2 = 0.09
MIDDLE = (0.13, 0.5, 0.83)   # between delta - delta^2 and delta
ABOVE_DELTA = 1.07     # above delta


def test_utilities_of_star_line_and_circle_by_hand() -> None:
    d, c = DELTA, 0.37
    star = an.connections_utilities(unde.graphs.star(7), d, c)
    centre = int(np.argmax(unde.graphs.star(7).out_degree))
    assert star[centre] == pytest.approx(6 * (d - c))
    assert np.delete(star, centre) == pytest.approx(d - c + 5 * d**2)
    line = an.connections_utilities(unde.graphs.path(4), d, c)
    assert line == pytest.approx([d + d**2 + d**3 - c, 2 * d + d**2 - 2 * c, 2 * d + d**2 - 2 * c,
                                  d + d**2 + d**3 - c])
    assert an.connections_utilities(unde.graphs.ring(5), d, c) == pytest.approx(2 * d + 2 * d**2 - 2 * c)
    assert an.connections_utilities(unde.graphs.ring(6), d, c) == pytest.approx(2 * d + 2 * d**2 + d**3 - 2 * c)
    # two separate pairs: no path, no benefit
    assert an.connections_utilities(_graph(4, [(0, 1), (2, 3)]), d, c) == pytest.approx(d - c)
    # truncated at D = 2: the third neighbour on the circle of 6 no longer counts
    assert an.connections_utilities(unde.graphs.ring(6), d, c, reach=2) == pytest.approx(2 * d + 2 * d**2 - 2 * c)
    # the same through a run that changes nothing: a star is stable for delta - delta^2 < c < delta
    run = unde.simulate(SPEC, unde.graphs.star(7), {"delta": d, "cost": c}, seed=1)
    assert run.scalars["is_star"] == 1 and run.scalars["links_added"] + run.scalars["links_cut"] == 0
    assert run.node["utility"] == pytest.approx(star)
    assert run.scalars["total_value"] == pytest.approx(2 * 6 * (d - c) + 6 * 5 * d**2)
    # every pair is looked at once and nothing changes: 21 steps, then the run ends by itself
    assert run.stop_reason == "absorbed" and run.scalars["pairs_looked_at"] == 21
    # the separate computation of this file agrees on all networks of four players
    every = _all_networks(4)
    here = _utilities(every, d, c)
    for k in (0, 7, 22, 41, 63):
        assert here[k] == pytest.approx(an.connections_utilities(every[k], d, c))


def _tetrahedron() -> tuple[unde.StaticGraph, dict[tuple[int, int], tuple[int, int]]]:
    """Fig. 1: four corners, each of the six edges between them carrying two more players."""
    edges, inner, nxt = [], {}, 4
    for a, b in itertools.combinations(range(4), 2):
        inner[a, b] = (nxt, nxt + 1)
        edges += [(a, nxt), (nxt, nxt + 1), (nxt + 1, b)]
        nxt += 2
    return _graph(16, edges), inner


def test_tetrahedron_of_example_1() -> None:
    """'Here N = 16. A star would involve 15 links and a total value of 30 d + 210 d^2 - 30 c.  The
    tetrahedron has 18 links and a total value of 36 d + 48 d^2 + 60 d^3 + 72 d^4 + 24 d^5 - 36 c
    ... If c = 1 and d = 0.9, then (approximately) u_12 = 0.13 and u_26 = -0.17.'"""
    g, inner = _tetrahedron()
    d, c = 0.9, 1.0
    assert g.n_edges == 18 and sorted(g.out_degree.tolist()) == [2] * 12 + [3] * 4
    value = 36 * d + 48 * d**2 + 60 * d**3 + 72 * d**4 + 24 * d**5 - 36 * c
    assert an.connections_utilities(g, d, c).sum() == pytest.approx(value)
    star = an.connections_utilities(unde.graphs.star(16), d, c).sum()
    assert star == pytest.approx(30 * d + 210 * d**2 - 30 * c) and value < star
    assert an.connections_efficient_network(16, d, c) == ("star", pytest.approx(star))
    # u_12: what the corner gets from its link to a neighbour (it loses that by cutting it)
    u12 = d - d**8 + d**2 - d**7 + d**3 - d**6 + 2 * (d**4 - d**5) - c
    p, q = inner[0, 1]
    corner, neighbour = an.connections_link_gain(g, 0, p, d, c)
    assert -corner == pytest.approx(u12) and round(u12, 2) == 0.13
    assert -neighbour > u12                                      # 'u_21 > u_12'
    assert -an.connections_link_gain(g, p, q, d, c)[0] > u12     # 'u_23 > u_12'
    # u_26: the best that two players who are not corners can get from a new link
    u26 = d - d**5 + d**2 - d**4 + d**2 - d**5 + 2 * (d**3 - d**4) - c
    assert round(u26, 2) == -0.17
    linked = g.to_scipy().toarray() != 0
    between = [an.connections_link_gain(g, i, j, d, c) for i in range(4, 16) for j in range(i + 1, 16)
               if not linked[i, j]]
    assert max(min(pair) for pair in between) == pytest.approx(u26)
    assert max(max(pair) for pair in between) < 0
    # a corner gains less than u_26 from any new link ('u_14 < u_26')
    assert max(an.connections_link_gain(g, 0, j, d, c)[0] for j in range(1, 16) if not linked[0, j]) < u26
    # 'the tetrahedron is pairwise stable', and a run started on it changes nothing
    assert an.connections_defeating_changes(g, d, c) == []
    run = unde.simulate(SPEC, g, seed=2)  # the defaults are the example's d = 0.9 and c = 1
    assert run.scalars["links"] == 18 and run.scalars["links_added"] + run.scalars["links_cut"] == 0
    assert run.scalars["pairwise_stable"] == 1 and run.scalars["pairs_looked_at"] == 120
    assert run.scalars["total_value"] == pytest.approx(value)
    assert run.scalars["efficient_is_star"] == 1 and run.scalars["share_of_efficient_value"] == pytest.approx(value / star)


@pytest.mark.parametrize("n", [4, 5, 6])
def test_proposition_1_by_listing_every_network(n: int) -> None:
    """'The unique strongly efficient network in the symmetric connections model is (i) the
    complete graph if c < d - d^2, (ii) a star encompassing everyone if d - d^2 < c <
    d + ((N - 2) / 2) d^2, and (iii) no links if d + ((N - 2) / 2) d^2 < c.'"""
    every = _all_networks(n)
    top = DELTA + (n - 2) / 2 * DELTA**2
    cases = [(CHEAP, "complete"), *((c, "star") for c in MIDDLE), (ABOVE_DELTA, "star"),
             (top - 0.01, "star"), (top + 0.01, "empty")]
    for cost, shape in cases:
        value = _utilities(every, DELTA, cost).sum(axis=1)
        best = np.flatnonzero(value > value.max() - 1e-9)
        assert {_shape(every[k]) for k in best} == {shape}, cost
        assert best.size == {"complete": 1, "empty": 1, "star": n}[shape]  # a star around each player
        name, total = an.connections_efficient_network(n, DELTA, cost)
        assert name == shape and total == pytest.approx(value.max())


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_proposition_2_by_listing_every_network(n: int) -> None:
    every = _all_networks(n)
    degree = every.sum(axis=2)
    dist = _distances(every)
    # (i) 'a pairwise stable network has at most one (non-empty) component'
    for cost in (CHEAP, *MIDDLE, ABOVE_DELTA, 1.4):
        stable = _stable(every, DELTA, cost)
        assert stable.any()
        for k in np.flatnonzero(stable):
            joined = degree[k] > 0
            assert np.all(dist[k][np.ix_(joined, joined)][~np.eye(int(joined.sum()), dtype=bool)] > 0)
        # the function of the library and the separate computation here agree
        for k in np.flatnonzero(stable)[:6]:
            assert an.connections_defeating_changes(every[k], DELTA, cost) == []
        for k in np.flatnonzero(~stable)[:: max(1, every.shape[0] // 12)]:
            assert an.connections_defeating_changes(every[k], DELTA, cost)
    # (ii) 'for c < d - d^2, the unique pairwise stable network is the complete graph'
    stable = np.flatnonzero(_stable(every, DELTA, CHEAP))
    assert stable.size == 1 and _shape(every[stable[0]]) == "complete"
    # (iii) 'for d - d^2 < c < d, a star encompassing all players is pairwise stable, but not
    # necessarily the unique pairwise stable graph ... unique if N = 3 ... never if N = 4'
    for cost in MIDDLE:
        shapes = [_shape(every[k]) for k in np.flatnonzero(_stable(every, DELTA, cost))]
        assert shapes.count("star") == (n if n > 3 else 3)
        if n == 3:
            assert set(shapes) == {"star"}
        else:
            assert "other" in shapes
    # (iv) 'for d < c, any pairwise stable network which is non-empty is such that each player
    # has at least two links and thus is inefficient'
    # With d = 0.9 nothing with links is stable above c = d for six players or fewer; with
    # d = 0.5 and c = 0.53 the circle of five or six players is (a link there is worth
    # d + d^2 - d^3 - d^4 = 0.5625 on the circle of five), so the statement is not empty.
    for delta, cost in ((DELTA, ABOVE_DELTA), (DELTA, 1.4), (0.5, 0.53)):
        stable = np.flatnonzero(_stable(every, delta, cost))
        value = _utilities(every, delta, cost).sum(axis=1)
        assert np.all((degree[stable] == 0) | (degree[stable] >= 2))
        nonempty = stable[degree[stable].sum(axis=1) > 0]
        assert np.all(value[nonempty] < value.max() - 1e-9)
        if delta == 0.5 and n >= 5:
            assert nonempty.size > 0
            assert any(np.all(degree[k] == 2) and dist[k].max() == n // 2 for k in nonempty)  # the circle


def test_four_players_line_and_circle_of_proposition_2() -> None:
    """'If d - d^3 < c < d, then a line is also stable, and if c < d - d^3, then a circle is also
    stable.'  With d = 0.9: d - d^3 = 0.171."""
    line, circle = unde.graphs.path(4), unde.graphs.ring(4)
    edge = DELTA - DELTA**3
    for cost in (edge + 0.01, 0.5, DELTA - 0.01):
        assert an.connections_defeating_changes(line, DELTA, cost) == []
        assert an.connections_defeating_changes(circle, DELTA, cost)  # a player cuts a link
    for cost in (DELTA - DELTA**2 + 0.01, edge - 0.01):
        assert an.connections_defeating_changes(circle, DELTA, cost) == []
        assert an.connections_defeating_changes(line, DELTA, cost) == [(0, 3, "add")]  # the ends join
    # in runs: the line stays a line, the circle loses one link and becomes a line
    for graph, cut in ((line, 0), (circle, 1)):
        run = unde.simulate(SPEC, graph, {"cost": 0.5}, seed=1)
        assert run.scalars["links"] == 3 and run.scalars["links_cut"] == cut and run.scalars["links_added"] == 0
        assert sorted(run.node["links"].tolist()) == [1, 1, 2, 2]
    run = unde.simulate(SPEC, line, {"cost": 0.12}, seed=1)
    assert run.scalars["links"] == 4 and sorted(run.node["links"].tolist()) == [2, 2, 2, 2]


@pytest.mark.parametrize("order", ["sweep", "random"])
def test_runs_end_in_pairwise_stable_networks(order: str) -> None:
    """Whatever the starting network and the order in which pairs are looked at, a run that ends
    by itself ends in a network that no single change defeats, and every change on the way was
    one link added or cut."""
    rng = np.random.default_rng(5)
    ended = 0
    for trial, cost in enumerate((0.13, 0.5, 0.83, 1.0, 1.07, 0.5, 1.0, 0.3)):
        n = int(rng.integers(8, 15))
        start = unde.graphs.erdos_renyi(n, float(rng.uniform(1.0, 5.0)), seed=trial)  # mean degree 1 to 5
        run = unde.simulate(SPEC, start, {"cost": cost, "order": order}, seed=trial, max_steps=20_000)
        links = run.series["links"]
        assert links[0] == start.n_edges and np.all(np.abs(np.diff(links)) <= 1)
        assert int(np.sum(np.diff(links) > 0)) == run.scalars["links_added"]
        assert int(np.sum(np.diff(links) < 0)) == run.scalars["links_cut"]
        final = _final_network(run, n)
        assert final.sum() // 2 == run.scalars["links"]
        assert np.array_equal(final.sum(axis=1), run.node["links"])
        utilities = an.connections_utilities(final, DELTA, cost)
        assert run.node["utility"] == pytest.approx(utilities)
        assert run.series["total value"][-1] == pytest.approx(utilities.sum())
        if run.stop_reason == "absorbed":
            ended += 1
            assert run.scalars["pairwise_stable"] == 1
            assert an.connections_defeating_changes(final, DELTA, cost) == []
            assert bool(_stable(final[None], DELTA, cost)[0])
            if cost > DELTA:  # Proposition 2 (iv)
                assert np.all((run.node["links"] == 0) | (run.node["links"] >= 2))
            # Proposition 2 (i): one component at most
            joined = final.sum(axis=1) > 0
            if joined.any():
                counts = an.connections_distance_counts(final, int(np.flatnonzero(joined)[0]))
                assert counts.sum() == joined.sum() - 1
        else:
            assert run.stop_reason == "step-limit" and run.scalars["pairwise_stable"] == 0
    assert ended >= 6  # measured: all eight end by themselves in both orders


def test_cheap_links_always_give_the_complete_network() -> None:
    """Proposition 2 (ii): below d - d^2 the complete network is the only stable one, and any two
    players without a link both gain from one, so every run must end there."""
    for seed, (n, order) in enumerate(((5, "sweep"), (12, "random"), (20, "sweep"), (9, "random"))):
        start = unde.graphs.erdos_renyi(n, 2.0, seed=seed)
        run = unde.simulate(SPEC, start, {"cost": CHEAP, "order": order}, seed=seed, max_steps=50_000)
        assert run.stop_reason == "absorbed" and run.scalars["is_complete"] == 1
        assert run.scalars["links_cut"] == 0
        assert run.scalars["links_added"] == n * (n - 1) // 2 - start.n_edges
        assert run.scalars["efficient_is_complete"] == 1
        assert run.scalars["share_of_efficient_value"] == pytest.approx(1.0)


def test_truncated_model_and_proposition_3() -> None:
    """Proposition 3, bound D: (i) 't_ij <= 2 D - 1 for all i and j which belong to a pairwise
    stable component'; (ii) 'for D = 2 and d < c no member in a pairwise stable component is in a
    position to disconnect all the paths connecting any two other players'."""
    every = _all_networks(6)
    dist = _distances(every)
    longest = dist.max(axis=(1, 2))
    assert longest.max() == 5  # the line of six: the bound below is not empty
    for reach, cost in ((1, 0.5), (2, 0.5), (2, 0.13), (2, 0.83), (2, ABOVE_DELTA), (2, 1.3)):
        stable = _stable(every, DELTA, cost, reach)
        assert stable.any() and longest[stable].max() <= 2 * reach - 1
        if reach == 2 and cost > DELTA:
            for k in np.flatnonzero(stable):
                a = every[k]
                for i in np.flatnonzero(a.sum(axis=1) > 0):
                    rest = np.delete(np.delete(a, i, axis=0), i, axis=1)
                    before = np.delete(np.delete(dist[k], i, axis=0), i, axis=1) > 0
                    after = _distances(rest[None])[0] > 0
                    assert np.array_equal(before, after)  # removing i disconnects no one else
    # D = 1: only direct links count, so below c = d the complete network is the only stable one
    only = np.flatnonzero(_stable(every, DELTA, 0.5, 1))
    assert only.size == 1 and _shape(every[only[0]]) == "complete"
    # the propositions 'continue to hold for the truncated connections models': Proposition 2 (ii)
    only = np.flatnonzero(_stable(every, DELTA, CHEAP, 2))
    assert only.size == 1 and _shape(every[only[0]]) == "complete"
    # runs of the truncated model on larger networks end within the bound of (i)
    for seed, cost in enumerate((0.5, 0.83, 1.07)):
        start = unde.graphs.erdos_renyi(30, 2.5, seed=seed)
        run = unde.simulate(SPEC, start, {"cost": cost, "reach": 2}, seed=seed, max_steps=200_000)
        assert run.stop_reason == "absorbed"
        final = _final_network(run, 30)
        assert an.connections_defeating_changes(final, DELTA, cost, reach=2) == []
        assert run.node["utility"] == pytest.approx(an.connections_utilities(final, DELTA, cost, reach=2))
        for i in np.flatnonzero(final.sum(axis=1) > 0):
            counts = an.connections_distance_counts(final, int(i))
            assert not counts[3:].any()  # nobody further than 2 D - 1 = 3 links away
