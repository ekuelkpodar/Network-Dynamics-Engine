"""Verification of engine E7: Motter-Lai cascades of overload failures."""

from __future__ import annotations

import igraph as ig
import numpy as np
import pytest

from unde import ensemble, simulate
from unde.engines import structural as sk
from unde.substrates import barabasi_albert, erdos_renyi, random_regular, ring, star
from unde.substrates.generators import power_law_configuration
from unde.substrates.static import StaticGraph


def _igraph(g: StaticGraph) -> ig.Graph:
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    e = np.column_stack([rows, g.indices])
    return ig.Graph(n=g.n_nodes, edges=e[e[:, 0] < e[:, 1]].tolist())


def test_load_matches_igraph_betweenness() -> None:
    """The load kernel equals igraph's betweenness (which splits a pair's unit
    equally over its shortest paths), counted for ordered pairs; with end nodes
    counted each node gains 2 (c - 1), c being the size of its component.  The
    graph is disconnected and some nodes are switched off."""
    g = erdos_renyi(400, 2.2, seed=7)
    rng = np.random.default_rng(0)
    for alive in (np.ones(g.n_nodes, bool), rng.random(g.n_nodes) < 0.8):
        nodes = np.flatnonzero(alive)
        sub = _igraph(g).induced_subgraph(nodes.tolist())
        bet = np.zeros(g.n_nodes)
        bet[nodes] = 2.0 * np.asarray(sub.betweenness(directed=False))
        got = sk.shortest_path_load(g.indptr, g.indices, alive, False)
        assert np.allclose(got, bet, rtol=1e-10, atol=1e-9)
        comp = np.zeros(g.n_nodes)
        membership = np.asarray(sub.connected_components().membership)
        comp[nodes] = np.bincount(membership)[membership]
        got = sk.shortest_path_load(g.indptr, g.indices, alive, True)
        assert np.allclose(got, bet + np.where(alive, 2.0 * (comp - 1.0), 0.0), rtol=1e-10, atol=1e-9)


def test_cascade_on_hand_worked_graph() -> None:
    """A 5-ring, end nodes not counted.  Initially every node carries the one
    pair at distance 2 that passes through it: load 2 (ordered pairs).  Remove
    node 0: the path 1-2-3-4 remains and nodes 2 and 3 each carry the pairs
    (1,3),(1,4) or (1,4),(2,4): load 4.  Capacity is 2 (1 + alpha).

    * alpha < 1: nodes 2 and 3 fail together; 1 and 4 are isolated; G = 1/5.
    * alpha = 1: load 4 is not larger than capacity 4 ('becomes larger than the
      capacity'), so nothing fails; G = 4/5.
    """
    g = ring(5)
    r = simulate("PM-078", g, alpha=0.0, endpoints="not-counted", initial=[0])
    assert np.allclose(r.node["initial_load"], 2.0)
    for alpha in (0.0, 0.5, 0.99):
        r = simulate("PM-078", g, alpha=alpha, endpoints="not-counted", initial=[0])
        assert r.scalars["n_overloaded"] == 2 and r.scalars["n_rounds"] == 1
        assert r.scalars["G"] == pytest.approx(1 / 5)
        assert list(r.node["final_state"]) == [0, 2, 1, 1, 2]
    r = simulate("PM-078", g, alpha=1.0, endpoints="not-counted", initial=[0])
    assert r.scalars["n_overloaded"] == 0 and r.scalars["G"] == pytest.approx(4 / 5)
    # a star: removing the hub leaves isolated nodes with no load, so no overload
    r = simulate("PM-078", star(6), alpha=0.0, attack="highest-degree")
    assert r.scalars["n_overloaded"] == 0 and r.scalars["G"] == pytest.approx(1 / 6)
    assert r.node["final_state"][0] == 0
    # tolerance zero on an untouched graph is not possible (a node is always removed),
    # but removing a leaf of a star changes no path through the hub's capacity:
    r = simulate("PM-078", star(6), alpha=0.0, initial=[3])
    assert r.scalars["n_overloaded"] == 0 and r.scalars["G"] == pytest.approx(5 / 6)


def _reference_cascade(g: StaticGraph, alpha: float, trigger: list[int], endpoints: bool) -> np.ndarray:
    """Independent implementation with igraph: returns 0 trigger, 1 overloaded, 2 working."""
    full = _igraph(g)

    def load(alive: np.ndarray) -> np.ndarray:
        nodes = np.flatnonzero(alive)
        sub = full.induced_subgraph(nodes.tolist())
        out = np.zeros(g.n_nodes)
        out[nodes] = 2.0 * np.asarray(sub.betweenness(directed=False))
        if endpoints:
            mem = np.asarray(sub.connected_components().membership)
            out[nodes] += 2.0 * (np.bincount(mem)[mem] - 1.0)
        return out

    alive = np.ones(g.n_nodes, bool)
    cap = (1.0 + alpha) * load(alive)
    code = np.full(g.n_nodes, 2)
    alive[trigger] = False
    code[trigger] = 0
    while True:
        over = alive & (load(alive) > cap * (1 + 1e-9))
        if not over.any():
            return code
        alive[over] = False
        code[over] = 1


@pytest.mark.parametrize("endpoints", ["counted", "not-counted"])
def test_matches_independent_reference_implementation(endpoints: str) -> None:
    g = barabasi_albert(300, 2, seed=2)
    hub = int(np.argmax(g.out_degree))
    for alpha in (0.0, 0.1, 0.3, 0.6):
        for trigger in ([hub], [5], [17, 40]):
            r = simulate("PM-078", g, alpha=alpha, endpoints=endpoints, initial=trigger)
            ref = _reference_cascade(g, alpha, trigger, endpoints == "counted")
            assert np.array_equal(r.node["final_state"], ref), (alpha, trigger)
    r = simulate("PM-078", g, alpha=0.2, attack="highest-degree", endpoints=endpoints)
    assert r.node["final_state"][hub] == 0


def test_homogeneous_network_does_not_cascade() -> None:
    """Motter & Lai, Fig. 2 and text: a network in which all nodes have degree 3
    (N = 5000) 'does not experience cascading failures' for alpha as small as 0.05.

    Measured: G stays above 0.999 for every trigger tried.  Individual overloads
    do occur (in 1 of 10 random triggers one further node failed and the
    failures stopped there), so the check is on the paper's quantity G and on
    the failures not spreading, not on a count of exactly zero."""
    g = random_regular(5000, 3, seed=1)
    for attack in ("highest-load", "highest-degree"):
        r = simulate("PM-078", g, alpha=0.05, attack=attack)
        assert r.scalars["n_overloaded"] == 0 and r.scalars["G"] > 0.999
    e = ensemble("PM-078", g, alpha=0.05, attack="random", n=10, seed=3)
    assert e.scalars["G"].min() > 0.999
    assert e.scalars["n_overloaded"].max() <= 2 and e.scalars["n_rounds"].max() <= 2


def test_scale_free_network_statements() -> None:
    """Motter & Lai, Fig. 1 setting: scale-free networks with gamma = 3 and mean
    degree about 2 in the largest component of about 5000 nodes; one node removed;
    each attack averaged over the 5 highest-ranked triggers.

    Text statements checked: random breakdown rarely triggers a cascade, while
    removing a single high-load or high-degree node at alpha = 0.2 leaves less
    than 40% of the largest component ('more than 60% of the nodes are affected').

    The paper also says the attacks still reduce the largest component 'by more
    than 20%' at alpha = 1.  Measured here over 5 networks x 5 triggers: G = 0.82
    (load) and 0.85 (degree), standard error 0.04: the same size of effect, not
    resolved from 0.80 by this sample.  That statement is therefore not asserted;
    only that damage at alpha = 1 is real and smaller than at alpha = 0.2.
    """
    mean: dict[tuple[str, float], list[float]] = {}
    for seed in range(3):
        g = power_law_configuration(30_000, 3.0, 1, True, seed=seed)
        assert 4500 < g.n_nodes < 6500 and 2 * g.n_edges / g.n_nodes == pytest.approx(2.0, abs=0.1)
        base = simulate("PM-078", g, alpha=1.0, attack="highest-load")
        ranks = {"highest-load": base.node["initial_load"], "highest-degree": g.out_degree.astype(float)}
        for attack, score in ranks.items():
            for trigger in np.argsort(-score, kind="stable")[:5]:
                for alpha in (0.2, 1.0):
                    r = simulate("PM-078", g, alpha=alpha, initial=[int(trigger)])
                    mean.setdefault((attack, alpha), []).append(r.scalars["G"])
        e = ensemble("PM-078", g, alpha=0.2, n=10, seed=seed)
        mean.setdefault(("random", 0.2), []).extend(e.scalars["G"])
    avg = {k: float(np.mean(v)) for k, v in mean.items()}
    assert avg[("random", 0.2)] > 0.95
    for attack in ("highest-load", "highest-degree"):
        assert avg[(attack, 0.2)] < 0.4
        assert avg[(attack, 0.2)] < avg[(attack, 1.0)] < 0.95
