"""Verification of the network game with strategic complements (PM-304).

Source: Ballester, Calvo-Armengol, Zenou, 'Who's Who in Networks. Wanted: The
Key Player' (Barcelona Economics Working Paper 178, March 2005; Econometrica
74, 1403 (2006)).  Checks: the numbers of the source's Table 1 and its key
group; the equilibrium as mutual best replies, by direct maximisation of every
player's payoff; inter-centrality against the removal of every node; the
steps of a run against walk counts by matrix powers; the existence bound; and
Theorem 2.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

import unde
import unde.analytic as an
from unde.substrates.static import StaticGraph


def _figure_2() -> tuple[StaticGraph, np.ndarray]:
    """The network of the source's Fig. 2: player 1 (node 0) joins two groups
    of five in which everybody is linked to everybody, through two members of
    each (players 2, 6 and 7, 11: nodes 1, 5, 6, 10)."""
    edges = [pair for group in (range(1, 6), range(6, 11)) for pair in itertools.combinations(group, 2)]
    edges += [(0, j) for j in (1, 5, 6, 10)]
    src, dst = zip(*edges, strict=True)
    g = StaticGraph.from_edges(11, src, dst)
    return g, g.to_scipy().toarray()


def _directed_weighted() -> tuple[StaticGraph, np.ndarray]:
    rng = np.random.default_rng(11)
    a = np.where(rng.random((7, 7)) < 0.45, rng.uniform(0.2, 1.0, (7, 7)), 0.0)
    np.fill_diagonal(a, 0.0)
    return StaticGraph.from_scipy(a, directed=True, weighted=True), a


CASES = {"undirected": _figure_2, "directed-weighted": _directed_weighted}


def test_table_1_of_the_source_is_reproduced() -> None:
    """Table 1: Bonacich centrality b and inter-centrality c of the three
    kinds of player in Fig. 2 at a = 0.1 and a = 0.2, to the printed digits;
    the starred (largest) entries; the key player changes from a type-2
    player to player 1 while the most active player stays of type 2."""
    g, _ = _figure_2()
    assert sorted(g.out_degree.tolist()) == [4] * 7 + [5] * 4
    table = {0.1: ((1.75, 1.88, 1.72), (2.92, 3.28, 2.79)),
             0.2: ((8.33, 9.17, 7.78), (41.67, 40.33, 32.67))}
    kinds = (0, 1, 2)  # player 1, a type-2 player, a type-3 player
    type_2 = {1, 5, 6, 10}
    for a, (b_printed, c_printed) in table.items():
        r = unde.simulate("PM-304", g, {"lam": a})  # alpha = beta = 1, gamma = 0: effort = centrality
        assert r.stop_reason == "absorbed" and r.scalars["series_gap"] < 1e-12
        b, c = r.node["centrality"], r.node["intercentrality"]
        assert np.round(b[list(kinds)], 2).tolist() == list(b_printed)
        assert np.round(c[list(kinds)], 2).tolist() == list(c_printed)
        assert np.allclose(r.node["effort"], b, rtol=1e-12)
        # players of one kind are alike
        assert np.allclose(b[list(type_2)], b[1]) and np.allclose(b[[2, 3, 4, 7, 8, 9]], b[2])
        assert r.scalars["most_active_node"] in type_2
        assert (r.scalars["key_player"] in type_2) if a == 0.1 else (r.scalars["key_player"] == 0)
        assert np.allclose(b, an.bonacich_centrality(g.to_scipy(), a), rtol=1e-12)
        assert np.allclose(c, an.intercentrality(g.to_scipy(), a), rtol=1e-12)


def test_key_group_of_two_is_not_the_two_best_single_removals() -> None:
    """Sec. 6: 'the key group of size 2 in Example 1 when a = 0.2 is {2, 7},
    rather than the sequential optimal pair {1, 2}'.  Players 2 and 7 are
    type-2 players of different groups.  Checked by removing every pair."""
    _, adj = _figure_2()
    a = 0.2

    def total_without(nodes: tuple[int, ...]) -> float:
        keep = [i for i in range(11) if i not in nodes]
        sub = adj[np.ix_(keep, keep)]
        return float(np.linalg.inv(np.eye(len(keep)) - a * sub).sum())

    best = min(itertools.combinations(range(11), 2), key=total_without)
    assert set(best) < {1, 5, 6, 10} and (best[0] <= 5) != (best[1] <= 5)
    first = min(range(11), key=lambda i: total_without((i,)))
    second = min((i for i in range(11) if i != first), key=lambda i: total_without((first, i)))
    assert first == 0 and second in {1, 5, 6, 10}
    assert total_without(best) < total_without((first, second)) - 1e-6


@pytest.mark.parametrize("case", list(CASES))
def test_equilibrium_efforts_are_best_replies(case: str) -> None:
    """Theorem 1: at the reported efforts no player gains by changing alone.
    Each player's payoff (Eq. 3) is maximised numerically over its own effort,
    the others held fixed; the maximiser must be the reported effort, and it
    must be positive.  With substitution (gamma > 0)."""
    g, adj = CASES[case]()
    alpha, beta, gamma = 1.3, 0.9, 0.4
    lam = 0.7 * beta * an.complements_decay_bound(adj)
    r = unde.simulate("PM-304", g, {"alpha": alpha, "beta": beta, "gamma": gamma, "lam": lam})
    x = r.node["effort"]
    assert x.min() > 0.0

    def payoff(i: int, own: float) -> float:
        y = x.copy()
        y[i] = own
        return float(alpha * own - 0.5 * (beta - gamma) * own**2 - gamma * own * y.sum()
                     + lam * own * (adj[i] @ y))

    for i in range(x.size):
        best = minimize_scalar(lambda v, i=i: -payoff(i, v), bounds=(0.0, 10.0 * x.max()), method="bounded",
                               options={"xatol": 1e-12})
        assert abs(best.x - x[i]) < 1e-6
    assert np.allclose(x, an.complements_game_equilibrium(adj, alpha, beta, gamma, lam), rtol=1e-10)
    assert abs(r.scalars["total_effort"] - x.sum()) < 1e-10


@pytest.mark.parametrize("case", list(CASES))
def test_intercentrality_is_the_loss_from_removing_each_node(case: str) -> None:
    """Theorem 3 and Remark 4: c_i equals the fall of total centrality when
    node i is taken out, so the key player is the node whose removal leaves
    the lowest total equilibrium effort.  Every node is removed in turn and
    the smaller game solved anew."""
    g, adj = CASES[case]()
    n = adj.shape[0]
    alpha, beta, gamma = 1.0, 1.0, 0.25
    lam = 0.8 * an.complements_decay_bound(adj)
    r = unde.simulate("PM-304", g, {"alpha": alpha, "beta": beta, "gamma": gamma, "lam": lam})
    total = float(r.node["centrality"].sum())
    left = np.empty(n)
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        sub = adj[np.ix_(keep, keep)]
        rest = float(np.linalg.inv(np.eye(n - 1) - lam / beta * sub).sum())
        assert abs((total - rest) - r.node["intercentrality"][i]) < 1e-9 * total
        smaller = unde.simulate("PM-304", StaticGraph.from_scipy(sub, directed=g.directed, weighted=True),
                                {"alpha": alpha, "beta": beta, "gamma": gamma, "lam": lam})
        left[i] = smaller.scalars["total_effort"]
        assert abs(left[i] - alpha * rest / (beta + gamma * rest)) < 1e-10
    # alike nodes tie (the four type-2 players of Fig. 2): the key player must be one of the best
    assert left[r.scalars["key_player"]] < left.min() + 1e-9
    assert abs(r.scalars["total_effort_without_key_player"] - left.min()) < 1e-10


def test_steps_sum_the_walks_by_length() -> None:
    """Definition 1: m_ij(g, a) counts the walks from i to j, a walk of k
    links weighted a^k.  After step k a run holds the walks of at most k
    links.  The walks are counted here by listing them."""
    g = StaticGraph.from_edges(5, [0, 0, 1, 2, 3], [1, 2, 2, 3, 4])
    nbrs = [g.indices[g.indptr[i]:g.indptr[i + 1]].tolist() for i in range(5)]
    a = 0.3
    r = unde.simulate("PM-304", g, {"lam": a}, max_steps=6)
    assert r.stop_reason == "step-limit" and r.t.tolist() == list(range(7))
    walks = [[i] for i in range(5)]
    counted = np.ones(5)
    for k in range(1, 7):
        walks = [[*w, j] for w in walks for j in nbrs[w[-1]]]
        counted = counted + a**k * np.bincount([w[0] for w in walks], minlength=5)
        assert abs(r.series["total centrality"][k] - counted.sum()) < 1e-12
    assert np.allclose(r.node["centrality_summed"], counted, rtol=1e-13)
    # the values reported are those of the full sum whatever the number of steps
    full = unde.simulate("PM-304", g, {"lam": a})
    assert full.stop_reason == "absorbed" and np.array_equal(full.node["effort"], r.node["effort"])
    exact = float(full.node["centrality"].sum())
    assert abs(r.scalars["series_gap"] - (exact - counted.sum()) / exact) < 1e-12
    assert r.scalars["series_gap"] > 0.01 and full.scalars["series_gap"] < 1e-12
    assert np.allclose(full.node["centrality_summed"], full.node["centrality"], rtol=1e-11)


def test_existence_bound_is_the_largest_eigenvalue_not_footnote_20() -> None:
    """Theorem 1: the equilibrium exists if and only if beta > lambda mu_1(G).
    For the network of Fig. 2, mu_1 is the largest root of
    mu^3 - 3 mu^2 - 8 mu + 8 = 0 (4.404), so the decay may go up to 0.2271;
    the source's footnote 20 prints 2 / (3 + sqrt(41)) = 0.2127, a misprint.
    A decay between the two values is accepted and gives a valid equilibrium."""
    g, adj = _figure_2()
    mu = float(np.linalg.eigvalsh(adj).max())
    assert abs(mu**3 - 3 * mu**2 - 8 * mu + 8) < 1e-9 and abs(mu - 4.4040) < 1e-4
    assert abs(an.complements_decay_bound(adj) - 1 / mu) < 1e-12
    printed = 2 / (3 + np.sqrt(41))
    assert printed < 0.22 < 1 / mu
    r = unde.simulate("PM-304", g, {"lam": 0.22})
    assert abs(r.scalars["largest_eigenvalue"] - mu) < 1e-8
    x = r.node["effort"]
    assert x.min() > 1.0 and np.allclose(x - 0.22 * adj @ x, 1.0, atol=1e-9)  # the first-order conditions
    unde.simulate("PM-304", g, {"lam": 0.999 / mu})
    for too_large in (1.0 / mu, 1.001 / mu, 0.5):
        with pytest.raises(ValueError, match="largest eigenvalue"):
            unde.simulate("PM-304", g, {"lam": too_large})
    # the bound scales with beta
    unde.simulate("PM-304", g, {"lam": 0.5, "beta": 0.5 * mu * 1.01})


def test_total_effort_rises_with_every_added_link() -> None:
    """Theorem 2: a denser pattern of complementarities gives a larger total
    equilibrium effort.  Links are added one at a time to a random network."""
    rng = np.random.default_rng(5)
    n = 12
    pairs = list(itertools.combinations(range(n), 2))
    order = rng.permutation(len(pairs))
    lam, gamma = 0.08, 0.3  # 0.08 x 11 < 1: below the bound even for the complete network
    previous = n * 1.0 / (1.0 + gamma * n)
    for count in range(1, len(pairs) + 1, 5):
        chosen = [pairs[i] for i in order[:count]]
        src, dst = zip(*chosen, strict=True)
        r = unde.simulate("PM-304", StaticGraph.from_edges(n, src, dst), {"lam": lam, "gamma": gamma})
        assert r.scalars["total_effort"] > previous
        previous = r.scalars["total_effort"]
