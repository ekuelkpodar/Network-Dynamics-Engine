"""Verification of PM-115, the public goods game on networks, against Santos,
Santos and Pacheco, Nature 454, 213-216 (2008), its Methods and its
Supplementary Information.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates import StaticGraph, from_networkx, random_regular, star

MODES = ("per-individual", "per-game")


def _compiled(graph: Any, **params: Any) -> tuple[Any, Any]:
    spec = models.get("PM-115")
    engine: Any = engine_for(spec.engine, spec.rule)
    return engine, engine.compile(spec, graph, spec.resolve_params(params))


def _dense(graph: StaticGraph) -> NDArray[np.float64]:
    a = np.zeros((graph.n_nodes, graph.n_nodes))
    a[np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr)), graph.indices] = 1.0
    return a


def _double_star(n: int, m: int, k: int) -> tuple[StaticGraph, int, int, int]:
    """The generalised double star of the supplement (Fig. S6): two linked
    centres, the left with n - 2 leaves and the right with m - 2; every left
    leaf has k - 2 further links to nodes outside.  Returns the graph and the
    numbers of the left centre, the right centre and one left leaf."""
    g = nx.Graph()
    left, right = 0, 1
    g.add_edge(left, right)
    nxt = 2
    leaf = nxt
    for _ in range(n - 2):
        g.add_edge(left, nxt)
        mine = nxt
        nxt += 1
        for _ in range(k - 2):
            g.add_edge(mine, nxt)
            nxt += 1
    for _ in range(m - 2):
        g.add_edge(right, nxt)
        nxt += 1
    return from_networkx(g), left, right, leaf


def _small_graphs() -> list[StaticGraph]:
    out = [from_networkx(nx.barabasi_albert_graph(9, 2, seed=s)) for s in (1, 2)]
    out.append(from_networkx(nx.path_graph(5)))
    out.append(from_networkx(nx.cycle_graph(6)))
    out.append(star(6))
    out.append(from_networkx(nx.lollipop_graph(4, 3)))
    return out


# ---------------------------------------------------------------- payoffs
@pytest.mark.parametrize("mode", MODES)
def test_public_goods_payoffs_match_the_methods_equation(mode: str) -> None:
    # the engine's two sparse products against the source's formula written out group by group
    rng = np.random.default_rng(11)
    for graph in _small_graphs():
        for r in (0.7, 1.7, 4.2):
            engine, compiled = _compiled(graph, r=r, c=1.3, contribution=mode)
            for _ in range(6):
                s = rng.integers(0, 2, graph.n_nodes)
                want = analytic.public_goods_payoffs(_dense(graph), s, r, 1.3, mode)
                assert engine.payoffs(compiled, s) == pytest.approx(want, abs=1e-12)


def test_public_goods_fixed_cost_per_game_gives_the_methods_incomes() -> None:
    # Methods: in one group P_D = c r n_C / (k_x + 1) and P_C = P_D - c.  On a complete graph of g
    # nodes every node plays the same g games with the same members.
    g, r, c = 6, 3.5, 1.0
    graph = from_networkx(nx.complete_graph(g))
    engine, compiled = _compiled(graph, r=r, c=c, contribution="per-game")
    for n_c in range(g + 1):
        s = np.zeros(g, np.int8)
        s[:n_c] = 1
        p = engine.payoffs(compiled, s)
        p_d = c * r * n_c / g
        assert p[n_c:] == pytest.approx(g * p_d)
        assert p[:n_c] == pytest.approx(g * (p_d - c))


def test_public_goods_star_matches_the_supplement() -> None:
    # Supplementary Information: a lone cooperator on the centre of a star, fixed cost per individual
    for n in (3, 5, 10, 40):
        graph = star(n)
        s = np.zeros(n, np.int8)
        s[0] = 1
        for r in (1.3, 2.8, 6.0):
            engine, compiled = _compiled(graph, r=r)
            p = engine.payoffs(compiled, s)
            centre, leaf = analytic.public_goods_star_payoffs(n, r)
            assert p[0] == pytest.approx(centre, abs=1e-12)
            assert p[1:] == pytest.approx(leaf, abs=1e-12)
        # the centre earns more than a leaf exactly above r = 2 / (1 - 2 / n)
        critical = analytic.public_goods_star_threshold(n)
        assert critical == pytest.approx(2.0 / (1.0 - 2.0 / n))
        for r, above in ((critical * 1.001, True), (critical * 0.999, False)):
            engine, compiled = _compiled(graph, r=r)
            p = engine.payoffs(compiled, s)
            assert bool(p[0] > p[1]) is above


@pytest.mark.parametrize(("n", "m", "k"), [(6, 5, 2), (10, 20, 2), (20, 10, 2), (8, 12, 4), (12, 7, 5)])
def test_public_goods_double_star_thresholds_of_the_supplement(n: int, m: int, k: int) -> None:
    # Supplementary Information and Fig. 3a: the cooperating left centre overtakes the right centre
    # above α = k n / (n - 2) and its own leaves above β = k m n / (k + m (n - 3))
    graph, left, right, leaf = _double_star(n, m, k)
    degree = np.diff(graph.indptr)
    assert degree[left] == n - 1 and degree[right] == m - 1 and degree[leaf] == k - 1
    s = np.zeros(graph.n_nodes, np.int8)
    s[left] = 1
    alpha, beta = analytic.public_goods_double_star_thresholds(n, m, k)
    assert (alpha < beta) is (m > k)  # 'since α < β (whenever M > k)'
    if k == 2:
        assert alpha == pytest.approx(2 * n / (n - 2)) and beta == pytest.approx(2 * m * n / (2 + m * (n - 3)))
    for critical, other in ((alpha, right), (beta, leaf)):
        for r, above in ((critical * 1.001, True), (critical * 0.999, False)):
            engine, compiled = _compiled(graph, r=r)
            p = engine.payoffs(compiled, s)
            assert bool(p[left] > p[other]) is above
    # a generalised star is the double star without the right star's leaves (m = 2 is its centre alone)
    assert analytic.public_goods_star_threshold(n, k) == pytest.approx(alpha)


@pytest.mark.parametrize("mode", MODES)
def test_public_goods_wealth_when_everybody_cooperates(mode: str) -> None:
    # Fig. 4: on a regular graph all payoffs are equal whatever the contribution model
    r, c, k = 2.5, 1.0, 4
    graph = random_regular(60, k, seed=2)
    engine, compiled = _compiled(graph, r=r, c=c, contribution=mode)
    p = engine.payoffs(compiled, np.ones(60, np.int8))
    each = (r - 1.0) * c * (1.0 if mode == "per-individual" else k + 1.0)
    assert p == pytest.approx(each, abs=1e-12)
    # on any graph every unit paid comes back r-fold
    hetero = from_networkx(nx.barabasi_albert_graph(200, 2, seed=5))
    engine, compiled = _compiled(hetero, r=r, c=c, contribution=mode)
    p = engine.payoffs(compiled, np.ones(200, np.int8))
    total = analytic.public_goods_all_cooperator_wealth(_dense(hetero), r, c, mode)
    assert p.sum() == pytest.approx(total, rel=1e-12)
    paid = 200.0 if mode == "per-individual" else 200.0 + 2 * hetero.n_edges
    assert total == pytest.approx((r - 1.0) * c * paid)
    assert p.max() > 3.0 * p.mean()  # and wealth is unequal on the heterogeneous graph


# ---------------------------------------------------------- normalisation
@pytest.mark.parametrize("mode", MODES)
def test_public_goods_pair_normalisation_is_the_largest_possible_difference(mode: str) -> None:
    # the engine's closed form for every link against trying all 2^N assignments of strategies
    for graph in _small_graphs():
        a = _dense(graph)
        for r in (0.6, 1.7, 3.9):
            _, compiled = _compiled(graph, r=r, contribution=mode)
            data = compiled.data
            source = np.repeat(np.arange(graph.n_nodes), np.diff(data["indptr"]))
            for e in range(0, data["indices"].size, 3):
                x, y = int(source[e]), int(data["indices"][e])
                want = analytic.public_goods_pair_bound(a, x, y, r, 1.0, mode)
                assert data["pair_bound"][e] == pytest.approx(want, abs=1e-12)
            assert np.array_equal(data["bound"], data["pair_bound"])
            _, whole = _compiled(graph, r=r, contribution=mode, normalisation="population")
            assert np.all(whole.data["bound"] == data["pair_bound"].max())


# ------------------------------------------------------------ the update
@pytest.mark.parametrize(("mode", "norm"), [("per-individual", "pair"), ("per-game", "population")])
def test_public_goods_one_generation_matches_exact_probabilities(mode: str, norm: str) -> None:
    # Methods: x draws one of its k_x neighbours; if P_y > P_x it copies with probability
    # (P_y - P_x) / M.  Exact chance that each node changes in one synchronous generation, with
    # payoffs and M from the literal formulas, against the engine's frequencies.
    graph = from_networkx(nx.barabasi_albert_graph(9, 2, seed=2))
    a = _dense(graph)
    n, r = graph.n_nodes, 3.2
    start = [0, 2, 3, 7]
    s = np.zeros(n)
    s[start] = 1.0
    p = analytic.public_goods_payoffs(a, s, r, 1.0, mode)
    pairs = [(x, y) for x in range(n) for y in np.flatnonzero(a[x])]
    bound = {(x, y): analytic.public_goods_pair_bound(a, x, y, r, 1.0, mode) for x, y in pairs}
    if norm == "population":
        bound = dict.fromkeys(bound, max(bound.values()))
    change = np.zeros(n)
    for x, y in pairs:
        if s[y] != s[x] and p[y] > p[x]:
            change[x] += (p[y] - p[x]) / bound[x, y] / a[x].sum()
    assert np.count_nonzero(change) >= 3 and change.max() <= 1.0

    engine, compiled = _compiled(graph, r=r, contribution=mode, normalisation=norm)
    runs = 40_000
    flips = np.zeros(n)
    both = 0
    first, second = np.argsort(change)[-2:]
    for seed in range(runs):
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=start), seed)
        engine.advance(state, StopSpec(max_steps=1))
        changed = state.codes != s
        flips += changed
        both += int(changed[first] and changed[second])
    sigma = np.sqrt(change * (1.0 - change) / runs)
    assert np.all(np.abs(flips / runs - change) <= 4.5 * sigma + 1e-12)
    assert np.all(flips[change == 0.0] == 0)
    # all nodes update at once and independently
    joint = change[first] * change[second]
    assert abs(both / runs - joint) <= 4.5 * np.sqrt(joint * (1.0 - joint) / runs)


def test_public_goods_run_ends_when_nobody_can_gain_by_copying() -> None:
    graph = from_networkx(nx.barabasi_albert_graph(60, 2, seed=1))
    # everybody the same from the start: nothing to copy
    for count, who in ((60, "all_cooperate"),):
        res = simulate("PM-115", graph, seed=1, initial={"mode": "random", "count": count})
        assert res.stop_reason == "absorbed" and res.scalars[who] == 1 and res.scalars["generations"] == 0
    # with no return at all (r = 0) cooperators only pay: defection takes over
    res = simulate("PM-115", graph, seed=1, params={"r": 0.0}, initial={"mode": "random", "count": 30})
    assert res.stop_reason == "absorbed" and res.scalars["all_defect"] == 1
    assert res.scalars["total_payoff"] == 0.0
    # with a huge return per game cooperators always earn more than the defectors they meet
    res = simulate("PM-115", star(8), seed=1, params={"r": 50.0}, initial={"mode": "nodes", "nodes": [0]})
    assert res.stop_reason == "absorbed" and res.scalars["all_cooperate"] == 1


# ------------------------------------------------------ the central result
def _share(graph: StaticGraph, eta: float, mode: str, norm: str, seed: int, steps: int | None = None) -> float:
    z = float(np.diff(graph.indptr).mean())
    res = simulate("PM-115", graph, seed=seed, max_steps=steps,
                   params={"r": eta * (z + 1.0), "contribution": mode, "normalisation": norm},
                   initial={"mode": "random", "count": graph.n_nodes // 2})
    return float(res.scalars["average_cooperator_fraction"])


@pytest.mark.slow
@pytest.mark.parametrize("norm", ["pair", "population"])
def test_public_goods_diversity_promotes_cooperation(norm: str) -> None:
    # The central result (Fig. 2), 1000 nodes, z = 4, half cooperators at the start.  At
    # η = r / (z + 1) = 0.5 cooperators die out on the regular graph (a ring with two neighbours on
    # each side; the two contribution models are the same there), and at η = 0.45 on the
    # scale-free graph with a fixed cost per game; with a fixed cost per individual they take over
    # most of the scale-free graph at η = 0.5.  All three hold for both readings of M.  The last
    # case is run as in the source (10^5 generations, then the average over 2000): a run can stay
    # for tens of thousands of generations near one half before the cooperators take over.
    n, steps = 1000, 20_000
    regular = from_networkx(nx.circulant_graph(n, [1, 2]))
    for seed in range(3):
        scale_free = from_networkx(nx.barabasi_albert_graph(n, 2, seed=seed))
        assert _share(regular, 0.5, "per-game", norm, seed, steps) == 0.0
        assert _share(regular, 0.5, "per-individual", norm, seed, steps) == 0.0
        assert _share(scale_free, 0.45, "per-game", norm, seed, steps) == 0.0
        assert _share(scale_free, 0.5, "per-individual", norm, seed) > 0.85
        if norm == "pair":
            # Fig. 2b: at η = 0.3 the published share is still about 0.02
            assert _share(scale_free, 0.3, "per-individual", norm, seed, steps) == 0.0


def test_public_goods_regular_graph_does_not_depend_on_the_cost_model() -> None:
    # 'for regular graphs, the results do not depend on the cost paradigm' (Fig. S2): a fixed cost
    # per game multiplies all payoffs and every M by k + 1, so all copying probabilities are equal
    graph = from_networkx(nx.circulant_graph(400, [1, 2]))
    s = np.random.default_rng(3).integers(0, 2, 400)
    engine, one = _compiled(graph, r=4.5)
    _, game = _compiled(graph, r=4.5, contribution="per-game")
    assert game.data["pair_bound"] == pytest.approx(5.0 * one.data["pair_bound"], rel=1e-12)
    assert engine.payoffs(game, s) == pytest.approx(5.0 * engine.payoffs(one, s), abs=1e-9)
    # M of a pair depends on the groups the two nodes share: on this ring nearest and
    # second-nearest neighbours have different values, so 'pair' and 'population' differ even here
    assert len(np.unique(np.round(one.data["pair_bound"], 9))) == 2
    # on a graph whose links are all alike (a plain cycle) they are one and the same
    cycle = from_networkx(nx.cycle_graph(300))
    _, plain = _compiled(cycle, r=2.6)
    assert plain.data["pair_bound"] == pytest.approx(plain.data["pair_bound"][0], rel=1e-12)
