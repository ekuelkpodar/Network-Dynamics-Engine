"""Verification of three models:

* PM-102 the independent cascade with negative opinions, against Chen et al. (2010/2011);
* PM-305 the local public goods game, against Bramoullé and Kranton (2007);
* PM-273 tag-based cooperation, against Riolo, Cohen and Axelrod (2001).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import networkx as nx
import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, ensemble, models, simulate
from unde.engines import e1_cooperation as coop
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates import StaticGraph, complete, from_networkx, lattice, ring, star

Floats = NDArray[np.float64]


def _directed(n: int, edges: list[tuple[int, int]], weights: list[float] | None = None) -> StaticGraph:
    src, dst = [u for u, _ in edges], [v for _, v in edges]
    return StaticGraph.from_edges(n, src, dst, weights, directed=True)


def _final_states(model: str, graph: Any, params: dict[str, Any], start: list[int], runs: int,
                  first_seed: int = 0) -> NDArray[np.int8]:
    """Final node states of ``runs`` realisations (one row each), through the engine itself."""
    spec = models.get(model)
    engine: Any = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, graph, spec.resolve_params(params))
    init = InitSpec(mode="nodes", nodes=start)
    out = np.empty((runs, graph.n_nodes), np.int8)
    for r in range(runs):
        state = engine.initialise(compiled, init, first_seed + r)
        assert engine.advance(state, StopSpec()) == "absorbed"
        out[r] = state.codes
    return out


def _sigma_of_mean(values: Floats) -> float:
    return float(values.std(ddof=1) / math.sqrt(values.size))


# ================================================================= PM-102
POSITIVE, NEGATIVE = 1, 2


def test_signed_cascade_with_sure_edges_matches_lemma_2_1() -> None:
    """Source, Lemma 2.1: when every attempt succeeds, a node at distance d
    from the starting nodes ends positive with probability q^(d+1), whatever
    the number of shortest paths and whichever neighbour activates it.

    A 5 x 5 open grid (many shortest paths to most nodes), two starting
    nodes, q = 0.7, 6000 runs.  Every node must be activated, in the round
    equal to its distance; the share of runs in which it is positive is
    compared with q^(d+1) node by node (largest deviation in standard errors,
    25 nodes) and in total with the lemma's sum."""
    q, runs = 0.7, 6000
    g = lattice((5, 5), periodic=False)
    start = [0, 12]
    final = _final_states("PM-102", g, {"q": q, "edge_probabilities": "uniform", "p": 1.0}, start, runs)
    assert np.all(final != 0), "with sure edges on a connected graph every node is activated"
    dist = np.array([min(nx.shortest_path_length(nx.grid_2d_graph(5, 5), (s // 5, s % 5), (v // 5, v % 5))
                         for s in start) for v in range(25)], float)
    exact = q ** (dist + 1.0)
    share = (final == POSITIVE).mean(axis=0)
    z = (share - exact) / np.sqrt(exact * (1.0 - exact) / runs)
    assert np.abs(z).max() < 4.0, z  # 25 nodes: 4 standard errors has probability 0.002
    assert sorted(set(dist)) == [0.0, 1.0, 2.0, 3.0, 4.0]
    edges = [(u, int(v)) for u in range(25) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]]
    lemma = analytic.signed_cascade_sure_spread(25, edges, start, q)
    assert lemma["positive"] == pytest.approx(exact.sum()) and lemma["active"] == 25
    positives = (final == POSITIVE).sum(axis=1).astype(float)
    assert abs(positives.mean() - lemma["positive"]) < 4.0 * _sigma_of_mean(positives)
    # the round of activation is the distance
    r = simulate("PM-102", g, initial=start, seed=1, q=q, edge_probabilities="uniform", p=1.0)
    assert np.array_equal(r.node["activation_round"], dist)


def test_signed_cascade_matches_exact_enumeration() -> None:
    """Exact small case with uncertain edges.  The expected numbers of
    positive and of activated nodes are computed by enumerating all 2^9 sets
    of edges that carry and applying q^(distance + 1) in each (the source's
    Lemma 2.2); the engine's averages over 20000 runs must agree within 4
    standard errors.  The graph is directed, has two routes of different
    length to most nodes and unequal probabilities; a second case uses the
    1 / in-degree probabilities of the source's experiments."""
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (1, 4), (4, 5), (2, 5), (5, 0)]
    probs = [0.9, 0.5, 0.6, 0.8, 0.7, 0.3, 0.5, 0.4, 0.9]
    q, runs = 0.6, 20_000
    for params, used, graph in (
        ({"q": q, "edge_probabilities": "edge-weights"}, probs, _directed(6, edges, probs)),
        ({"q": q}, None, _directed(6, edges)),
    ):
        if used is None:
            indeg = np.bincount([v for _, v in edges], minlength=6)
            used = [1.0 / indeg[v] for _, v in edges]
        exact = analytic.signed_cascade_exact_spread(6, edges, used, [0], q)
        final = _final_states("PM-102", graph, params, [0], runs, first_seed=50)
        pos = (final == POSITIVE).sum(axis=1).astype(float)
        act = (final != 0).sum(axis=1).astype(float)
        assert abs(pos.mean() - exact["positive"]) < 4.0 * _sigma_of_mean(pos), (pos.mean(), exact)
        assert abs(act.mean() - exact["active"]) < 4.0 * _sigma_of_mean(act), (act.mean(), exact)
        # negativity dominates: fewer positives than colouring the same cascade afterwards with q
        assert exact["positive"] < q * exact["active"]


def test_signed_cascade_draws_the_activator_separately_for_each_target() -> None:
    """Source, Algorithm 1, line 9: the nodes that try to activate a target
    are ordered at random separately for every target.  Two starting nodes
    both point to the two other nodes with sure edges.  Exact: both targets
    end positive with probability q^4 + 2 q (1 - q) (q / 2)^2 (both starting
    nodes positive, or one of them and both targets pick it and stay
    positive).  A single order shared by the two targets would give
    q^4 + 2 q (1 - q) q^2 / 2 instead; at q = 0.5 that is 0.125 against
    0.09375, far outside the test's range."""
    q, runs = 0.5, 12_000
    g = _directed(4, [(0, 2), (0, 3), (1, 2), (1, 3)])
    final = _final_states("PM-102", g, {"q": q, "edge_probabilities": "uniform", "p": 1.0}, [0, 1], runs)
    both = float(np.mean((final[:, 2] == POSITIVE) & (final[:, 3] == POSITIVE)))
    exact = q ** 4 + 2 * q * (1 - q) * (q / 2) ** 2
    shared = q ** 4 + 2 * q * (1 - q) * q ** 2 / 2
    sigma = math.sqrt(exact * (1 - exact) / runs)
    assert abs(both - exact) < 4.0 * sigma, (both, exact)
    assert abs(shared - exact) > 10.0 * sigma
    # one target alone: positive with probability q^2, by Lemma 2.1
    one = float(np.mean(final[:, 2] == POSITIVE))
    assert abs(one - q * q) < 4.0 * math.sqrt(q * q * (1 - q * q) / runs)


def test_signed_cascade_with_perfect_quality_is_the_independent_cascade() -> None:
    """Source, Sec. 2: 'if q = 1, nodes can only be positively activated, and
    IC-N is reduced to the original independent cascade'.  With q = 1 no node
    is negative, and the mean cascade size on a ring of 8 with one extra
    chord agrees with the exact enumeration over the edges and with the
    catalogue's independent cascade (PM-015) on the same graph."""
    h = nx.cycle_graph(8)
    h.add_edge(0, 4)
    g = from_networkx(h)
    p, runs = 0.4, 20_000
    final = _final_states("PM-102", g, {"q": 1.0, "edge_probabilities": "uniform", "p": p}, [0], runs)
    assert not np.any(final == NEGATIVE)
    size = (final == POSITIVE).sum(axis=1).astype(float)
    both_ways = [(u, v) for u, v in h.edges()] + [(v, u) for u, v in h.edges()]
    exact = analytic.signed_cascade_exact_spread(8, both_ways, [p] * len(both_ways), [0], 1.0)
    assert exact["positive"] == pytest.approx(exact["active"])
    assert abs(size.mean() - exact["active"]) < 4.0 * _sigma_of_mean(size)
    plain = ensemble("PM-015", g, {"p": p}, n=runs, initial=[0], seed=7).scalars["cascade_size"].astype(float)
    assert abs(size.mean() - plain.mean()) < 4.0 * math.hypot(_sigma_of_mean(size), _sigma_of_mean(plain))


# ================================================================= PM-305
def _small_graphs() -> dict[str, nx.Graph]:
    return {
        "complete 4": nx.complete_graph(4), "star 4": nx.star_graph(3), "circle 4": nx.cycle_graph(4),
        "circle 6": nx.cycle_graph(6), "path 5": nx.path_graph(5),
        "two stars joined": nx.Graph([(0, 1), (0, 2), (0, 3), (4, 5), (4, 6), (4, 7), (0, 4)]),
        "random 8": nx.gnp_random_graph(8, 0.35, seed=4),
    }


def _order(h: nx.Graph, chosen: set[int]) -> int:
    """0 if ``chosen`` is not independent; else the fewest members of ``chosen`` next to a node outside it
    (a large number if every node is chosen).  Independent of the repository's code."""
    if any(h.has_edge(u, v) for u, v in itertools.combinations(chosen, 2)):
        return 0
    rest = [v for v in h if v not in chosen]
    return min((sum(1 for u in h[v] if u in chosen) for v in rest), default=10 ** 6)


def _run_from(h: nx.Graph, chosen: set[int], **params: float) -> Any:
    return simulate("PM-305", from_networkx(h), initial=sorted(chosen), seed=0, params=params)


def test_public_good_specialised_fixed_points_are_the_maximal_independent_sets() -> None:
    """Source, Theorem 1: a specialised profile is a Nash equilibrium if and
    only if its specialists form a maximal independent set; Proposition 2:
    with substitutability δ, if and only if they form a maximal independent
    set of order s, the smallest integer >= 1/δ.

    For seven small graphs and every non-empty set of nodes (649 profiles),
    the run started from that specialised profile is left unchanged by the
    first step exactly when the set passes the graph test, for δ = 1 (order
    1), δ = 0.5 (order 2) and δ = 0.4 (order 3).  The graph test is written
    here with networkx, independently of the engine."""
    checked = 0
    for delta, order in ((1.0, 1), (0.5, 2), (0.4, 3)):
        assert analytic.public_good_specialist_order(delta) == order
        for name, h in _small_graphs().items():
            n = h.number_of_nodes()
            found = 0
            for size in range(1, n + 1):
                for chosen in map(set, itertools.combinations(range(n), size)):
                    r = _run_from(h, chosen, delta=delta)
                    fixed = r.scalars["equilibrium"] == 1 and r.scalars["steps"] == 0
                    expected = _order(h, chosen) >= order
                    assert fixed == expected, (name, delta, chosen)
                    assert expected == analytic.public_good_specialists_form_equilibrium(
                        n, list(h.edges()), chosen, order)
                    levels = [1.0 if i in chosen else 0.0 for i in range(n)]
                    assert expected == analytic.public_good_is_equilibrium(n, list(h.edges()), levels, 1.0, delta)
                    found += expected
                    checked += 1
            if delta == 1.0:
                # the source: 'for every g there exists a maximal independent set'
                assert found >= 1, name
                assert found == sum(1 for _ in nx.find_cliques(nx.complement(h))), name
    assert checked == 3 * (3 * 15 + 63 + 31 + 2 * 255)


def test_public_good_stability_follows_theorem_2() -> None:
    """Source, Theorem 2: an equilibrium is stable if and only if it is
    specialised and every non-specialist is linked to at least two
    specialists.  Its proof takes disturbances smaller than e*/n^2 and shows
    that two best-reply steps return such a profile exactly.

    For every maximal independent set of seven small graphs, runs are started
    from the specialised equilibrium disturbed by ε = 0.99 e*/n^2 (20 seeds).
    Order 2 or more: every run is back at the equilibrium after at most 2
    steps (1 when the disturbance leaves every non-specialist at 0), and
    reports it as stable.  Order 1: the theorem asserts that some
    disturbance does not return, not that none does (one that only raises the
    specialists' levels is undone in one step); here at least one of the 20
    random disturbances must fail to return for every such equilibrium, and
    over all of them most do."""
    stable = unstable = lost = 0
    for name, h in _small_graphs().items():
        n = h.number_of_nodes()
        g = from_networkx(h)
        for clique in nx.find_cliques(nx.complement(h)):  # the maximal independent sets of h
            chosen = set(clique)
            order = _order(h, chosen)
            assert order >= 1
            profile = np.array([1.0 if i in chosen else 0.0 for i in range(n)])
            calm = _run_from(h, chosen)
            assert calm.scalars["equilibrium"] == 1 and calm.scalars["stable"] == int(order >= 2)
            returned = 0
            for seed in range(20):
                r = simulate("PM-305", g, initial=sorted(chosen), seed=seed, epsilon=0.99 / n ** 2)
                back = bool(np.array_equal(r.node["contribution"], profile))
                if order >= 2:
                    assert back and 1 <= r.scalars["steps"] <= 2 and r.scalars["stable"] == 1, (name, chosen, seed)
                    assert r.stop_reason == "absorbed" and r.scalars["period"] == 1
                returned += back
            if order >= 2:
                stable += 1
            else:
                assert returned < 20, (name, chosen)
                unstable += 1
                lost += 20 - returned
    assert stable >= 5 and unstable >= 5
    assert lost > 0.5 * 20 * unstable


def test_public_good_examples_of_the_source() -> None:
    """The source's Examples 1 to 3 and 5 (Figs. 1 and 2), with e* = 1.

    Complete graph of four: any split of e* is an equilibrium (equal shares
    of 1/4; one specialist).  Star of four: exactly two equilibria among
    specialised profiles, the centre or the three peripheral agents; only
    the second is stable (Example 3).  Circle of four: the distributed
    profile 1/3 each is an equilibrium, as are two opposite specialists.
    Circle of n: the sum of k_i e_i is n e* for alternate specialists and
    2 n e*/3 for the distributed equilibrium (Example 5).  A distributed
    equilibrium is not stable: disturbed, the best-reply sequence does not
    come back to it (Theorem 2, first part of the proof)."""
    k4, s4, c4 = (from_networkx(h) for h in (nx.complete_graph(4), nx.star_graph(3), nx.cycle_graph(4)))
    adjacency = {name: g.to_scipy().astype(float) for name, g in (("k4", k4), ("s4", s4), ("c4", c4))}
    for split in ([0.25] * 4, [1.0, 0.0, 0.0, 0.0], [0.1, 0.2, 0.3, 0.4]):
        e = np.array(split)
        assert np.allclose(coop.best_reply(adjacency["k4"], e, 1.0), e, atol=1e-15)
        assert analytic.public_good_is_equilibrium(4, list(nx.complete_graph(4).edges()), split)
    assert not analytic.public_good_is_equilibrium(4, list(nx.complete_graph(4).edges()), [0.5, 0.5, 0.5, 0.0])

    centre = simulate("PM-305", s4, initial=[0], seed=0)
    rim = simulate("PM-305", s4, initial=[1, 2, 3], seed=0)
    assert centre.scalars["equilibrium"] == 1 and centre.scalars["stable"] == 0
    assert rim.scalars["equilibrium"] == 1 and rim.scalars["stable"] == 1
    assert centre.scalars["neighbour_weighted_contribution"] == 3.0
    assert rim.scalars["neighbour_weighted_contribution"] == 3.0
    for chosen in ([1], [1, 2], [0, 1]):
        assert simulate("PM-305", s4, initial=chosen, seed=0).scalars["steps"] > 0

    third = np.full(4, 1.0 / 3.0)
    assert np.allclose(coop.best_reply(adjacency["c4"], third, 1.0), third, atol=1e-15)
    opposite = simulate("PM-305", c4, initial=[0, 2], seed=0)
    assert opposite.scalars["equilibrium"] == 1 and opposite.scalars["stable"] == 1

    n = 12
    alternate = simulate("PM-305", ring(n), initial=list(range(0, n, 2)), seed=0)
    assert alternate.scalars["equilibrium"] == 1
    assert alternate.scalars["neighbour_weighted_contribution"] == pytest.approx(n)
    ring_adj = ring(n).to_scipy().astype(float)
    shared = np.full(n, 1.0 / 3.0)
    assert np.allclose(coop.best_reply(ring_adj, shared, 1.0), shared, atol=1e-15)
    assert float(np.asarray(ring_adj.sum(axis=1)).ravel() @ shared) == pytest.approx(2 * n / 3)

    # the distributed equilibrium of the circle of four is not stable
    rng = np.random.default_rng(1)
    for _ in range(10):
        e = np.maximum(third + rng.uniform(-1e-3, 1e-3, 4), 0.0)
        for _ in range(200):
            e = coop.best_reply(adjacency["c4"], e, 1.0)
        assert np.abs(e - third).max() > 0.1

    # every node at the full level is not an equilibrium on a connected graph: the sequence alternates
    everyone = simulate("PM-305", complete(5), initial=list(range(5)), seed=0)
    assert everyone.stop_reason == "absorbed" and everyone.scalars["period"] == 2
    assert everyone.scalars["equilibrium"] == 0 and everyone.scalars["steps"] == 2


def test_public_good_double_best_reply_is_monotone() -> None:
    """Source, Lemma A1: if e <= e' in every entry then f(f(e)) <= f(f(e')),
    while one application reverses the order.  Checked for the engine's
    best-reply function on random graphs and random ordered pairs of
    profiles, for δ = 1 and δ = 0.6.  Also the formula itself, on the star,
    against a calculation by hand."""
    rng = np.random.default_rng(5)
    for trial in range(200):
        g = from_networkx(nx.gnp_random_graph(12, 0.3, seed=trial))
        a = g.to_scipy().astype(float)
        delta = 1.0 if trial % 2 else 0.6
        low = rng.uniform(0.0, 1.0, 12)
        high = low + rng.uniform(0.0, 0.5, 12) * (rng.random(12) < 0.5)
        f_low, f_high = (coop.best_reply(a, e, 1.0, delta) for e in (low, high))
        assert np.all(f_low >= f_high)
        ff_low, ff_high = (coop.best_reply(a, e, 1.0, delta) for e in (f_low, f_high))
        assert np.all(ff_low <= ff_high)
    a = star(4).to_scipy().astype(float)
    centre = int(np.argmax(np.asarray(a.sum(axis=1)).ravel()))
    e = np.full(4, 0.2)
    reply = coop.best_reply(a, e, 1.0)
    assert reply[centre] == pytest.approx(1.0 - 0.6)
    assert np.allclose(np.delete(reply, centre), 1.0 - 0.2)
    assert np.allclose(coop.best_reply(a, e, 1.0, 0.5)[centre], 1.0 - 0.3)
    assert np.all(coop.best_reply(a, np.full(4, 2.0), 1.0) == 0.0)


# ================================================================= PM-273
def test_tag_donation_rate_matches_table_1() -> None:
    """Source, Table 1 (c = 0.1, b = 1, 100 agents, 30,000 generations, 30
    runs): donation rate 73.6% and average tolerance 0.019 with three
    pairings; 2.1% and 0.009 with one.

    Three runs of the full length with three pairings: run-to-run standard
    deviation of the rate measured as 0.4 points, so the mean of three is
    within 1 point of 73.6 (4 standard errors); the tolerance within 0.003
    of 0.019 (measured standard deviation 0.0007).  Two runs with one
    pairing: 2.1% within 0.3 points (measured standard deviation 0.02
    points), tolerance within 0.002 of 0.009."""
    three = [simulate("PM-273", seed=s).scalars for s in (11, 12, 13)]
    assert all(o["generations"] == 30_000 for o in three)
    assert abs(100 * np.mean([o["donation_rate"] for o in three]) - 73.6) < 1.0
    assert abs(np.mean([o["mean_tolerance"] for o in three]) - 0.019) < 0.003
    one = [simulate("PM-273", seed=s, P=1).scalars for s in (11, 12)]
    assert abs(100 * np.mean([o["donation_rate"] for o in one]) - 2.1) < 0.3
    assert abs(np.mean([o["mean_tolerance"] for o in one]) - 0.009) < 0.002


def test_tag_donation_collapses_with_cost_as_in_table_2() -> None:
    """Source, Table 2 (three pairings): the donation rate stays at 73.5% up
    to a cost of 0.3 and is 2.2% at a cost of 0.6 ('Beyond a cost of 0.4, the
    donation rate rapidly collapses').  Two runs of the full length each:
    73.5% within 1.5 points at c = 0.3 and 2.2% within 0.5 points at
    c = 0.6 (measured run-to-run standard deviations 0.4 and 0.05 points)."""
    for cost, published, margin in ((0.3, 73.5, 1.5), (0.6, 2.2, 0.5)):
        rate = np.mean([simulate("PM-273", seed=s, c=cost).scalars["donation_rate"] for s in (21, 22)])
        assert abs(100 * rate - published) < margin, (cost, rate)


def test_tag_first_generation_matches_exact_values() -> None:
    """Exact small cases, by own calculation.

    (1) With tags and tolerances uniform on [0, 1], an agent donates to a
    random other with probability 2/3 (the source: 'the initial average
    donation rate is about 67%'): the donation rate of the first generation,
    averaged over 400 populations of 100, within 4 standard errors, and the
    population's exact share of donating pairs at the start likewise.

    (2) Two agents, one pairing, no mutation.  With d the distance of the
    tags, agent A donates if d <= T_A.  Both donate with probability 1/2
    (equal scores, both keep their traits), neither with 1/6, exactly one
    with 1/3; in the last case the donor scores -c, the other +b, and the
    donor adopts the other's traits, so the two agents end identical, with
    the smaller of the two tolerances.  3000 populations."""
    first, share = [], []
    for seed in range(400):
        r = simulate("PM-273", seed=seed, max_steps=1)
        first.append(r.scalars["donation_rate"])
        share.append(r.series["donation rate"][0])
    for values in (np.array(first), np.array(share)):
        assert abs(values.mean() - 2.0 / 3.0) < 4.0 * _sigma_of_mean(values)
    assert analytic.tag_uniform_donation_rate() == pytest.approx(2.0 / 3.0)
    # the share of donating pairs is the exact count over ordered pairs
    r = simulate("PM-273", seed=3, max_steps=1, N=40, p_tag=0.0, p_tol=0.0)
    tag, tol = r.events["agent_tag"], r.events["agent_tolerance"]
    count = sum(abs(tag[i] - tag[j]) <= tol[i] for i in range(40) for j in range(40) if i != j)
    assert r.series["donation rate"][-1] == pytest.approx(count / (40 * 39))

    runs = 3000
    same = rates = 0.0
    for seed in range(runs):
        r = simulate("PM-273", seed=seed, max_steps=1, N=2, P=1, p_tag=0.0, p_tol=0.0)
        tag, tol = r.events["agent_tag"], r.events["agent_tolerance"]
        rate = r.scalars["donation_rate"]
        assert rate in (0.0, 0.5, 1.0)
        identical = tag[0] == tag[1]
        assert identical == (rate == 0.5), "exactly one donor: the donor copies the other"
        if identical:
            assert tol[0] == tol[1]
            # the survivor did not donate at the distance at which the other did: it is the less tolerant
            assert r.series["average tolerance"][-1] < r.series["average tolerance"][0]
        same += identical
        rates += rate
    assert abs(same / runs - 1.0 / 3.0) < 4.0 * math.sqrt(2.0 / 9.0 / runs)
    # mean rate = P(both) + P(one)/2 = 1/2 + 1/6 = 2/3; variance of the rate is 1/2 + 1/12 - 4/9
    assert abs(rates / runs - 2.0 / 3.0) < 4.0 * math.sqrt((0.5 + 1.0 / 12.0 - 4.0 / 9.0) / runs)
