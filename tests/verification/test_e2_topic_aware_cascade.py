"""Topic-aware cascade (PM-103): Barbieri, Bonchi, Manco, Knowl. Inf. Syst. 37,
555-584 (2013), Sec. 3: the Topic-aware Independent Cascade model and, as a
variant, the Topic-aware Linear Threshold model.

The source prints no number that can be recomputed without its data, so the
checks are exact small cases: enumeration of all live-link patterns with the
link values of Eq. (1), items of a single topic, and identity with the
topic-blind models (the source's Observation 1).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from unde import analytic
from unde.run.runner import ensemble, simulate
from unde.substrates.generators import erdos_renyi
from unde.substrates.multilayer import multilayer
from unde.substrates.static import StaticGraph

# a directed graph with a cycle, a fork and a node (5) reachable by two routes
EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 1), (1, 4), (3, 4), (4, 5), (2, 5)]
N = 6
# topic-wise probabilities p^z_(v,u) of every link, for three topics (0 = link absent in the topic)
TOPIC_P = np.array([
    [0.9, 0.2, 0.0], [0.1, 0.8, 0.3], [0.5, 0.5, 0.5], [0.7, 0.0, 0.6], [0.2, 0.4, 0.9],
    [0.0, 0.6, 0.1], [0.3, 0.3, 0.0], [0.8, 0.1, 0.7], [0.4, 0.9, 0.2]])
MIX = np.array([0.5, 0.3, 0.2])


def _layers() -> object:
    src, dst = (np.array(x) for x in zip(*EDGES, strict=True))
    layers = []
    for z in range(3):
        keep = TOPIC_P[:, z] > 0
        layers.append(StaticGraph.from_edges(N, src[keep], dst[keep], TOPIC_P[keep, z], directed=True))
    return multilayer(layers, names=("topic 1", "topic 2", "topic 3"))


def _exact_cascade(probs: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Activation probability of every node and distribution of the cascade
    size for the independent cascade with the given link probabilities: all
    patterns of live links are enumerated."""
    p_node, p_size = np.zeros(N), np.zeros(N + 1)
    for live in itertools.product((0, 1), repeat=len(EDGES)):
        weight = float(np.prod(np.where(live, probs, 1.0 - probs)))
        seen, stack = {seed}, [seed]
        while stack:
            v = stack.pop()
            for (a, b), on in zip(EDGES, live, strict=True):
                if on and a == v and b not in seen:
                    seen.add(b)
                    stack.append(b)
        p_node[list(seen)] += weight
        p_size[len(seen)] += weight
    return p_node, p_size


def test_matches_exact_enumeration_with_the_link_values_of_eq_1() -> None:
    # Eq. (1): for item i the probability of link (v, u) is sum_z γ_i^z p^z_(v,u)
    probs = analytic.topic_link_strength(MIX, TOPIC_P)
    assert probs[0] == pytest.approx(0.5 * 0.9 + 0.3 * 0.2)
    p_node, p_size = _exact_cascade(probs, 0)
    runs = 40_000
    out = ensemble("PM-103", _layers(), {"topic_mix": MIX, "strength": [1.0, 1.0, 1.0]}, n=runs,
                   initial=[0], seed=3, keep_node_times=True)
    freq = (~np.isnan(out.node["first_activation_time"])).mean(axis=0)
    for v in range(1, N):
        assert abs(freq[v] - p_node[v]) < 4.0 * math.sqrt(p_node[v] * (1 - p_node[v]) / runs)
    observed = np.bincount(out.scalars["cascade_size"], minlength=N + 1)[1:]
    assert stats.chisquare(observed, runs * p_size[1:]).pvalue > 1e-3
    # the strength of a topic scales the probabilities of that topic's layer
    scaled = analytic.topic_link_strength(MIX, TOPIC_P * np.array([1.0, 0.5, 0.25]))
    p_node, p_size = _exact_cascade(scaled, 0)
    out = ensemble("PM-103", _layers(), {"topic_mix": MIX, "strength": [1.0, 0.5, 0.25]}, n=runs,
                   initial=[0], seed=4)
    observed = np.bincount(out.scalars["cascade_size"], minlength=N + 1)[1:]
    assert stats.chisquare(observed, runs * p_size[1:]).pvalue > 1e-3
    # a different item on the same network: the cascade-size distribution of the first item is rejected
    other = ensemble("PM-103", _layers(), {"topic_mix": [0.0, 0.1, 0.9], "strength": [1.0, 0.5, 0.25]},
                     n=runs, initial=[0], seed=4)
    observed = np.bincount(other.scalars["cascade_size"], minlength=N + 1)[1:]
    assert stats.chisquare(observed, runs * p_size[1:]).pvalue < 1e-6


def test_item_of_one_topic_spreads_on_that_topics_links_only() -> None:
    # layers whose links are certain: an item wholly about one topic reaches exactly the nodes
    # that can be reached along that topic's links
    a = StaticGraph.from_edges(5, [0, 1], [1, 2], directed=True)  # 0 -> 1 -> 2
    b = StaticGraph.from_edges(5, [0, 3], [3, 4], directed=True)  # 0 -> 3 -> 4
    net = multilayer([a, b])
    first = simulate("PM-103", net, {"topic_mix": [1.0, 0.0], "strength": [1.0, 1.0]}, initial=[0], seed=1)
    assert np.flatnonzero(~np.isnan(first.node["first_activation_time"])).tolist() == [0, 1, 2]
    second = simulate("PM-103", net, {"topic_mix": [0.0, 1.0], "strength": [1.0, 1.0]}, initial=[0], seed=1)
    assert np.flatnonzero(~np.isnan(second.node["first_activation_time"])).tolist() == [0, 3, 4]
    assert second.node["first_activation_time"][[0, 3, 4]].tolist() == [0.0, 1.0, 2.0]
    # a topic of strength 0 carries nothing
    none = simulate("PM-103", net, {"topic_mix": [1.0, 0.0], "strength": [0.0, 1.0]}, initial=[0], seed=1)
    assert none.scalars["cascade_size"] == 1
    # an item half about each topic: every link has probability 1/2, so the two branches are
    # independent chains: P(size = 1) = 1/4, P(size = 5) = 1/16
    out = ensemble("PM-103", net, {"topic_mix": [0.5, 0.5], "strength": [1.0, 1.0]}, n=20_000,
                   initial=[0], seed=2)
    size = out.scalars["cascade_size"]
    for k, p in ((1, 0.25), (5, 1.0 / 16.0)):
        assert abs((size == k).mean() - p) < 4.0 * math.sqrt(p * (1 - p) / size.size)


def test_same_runs_as_the_topic_blind_cascade_with_mixed_probabilities() -> None:
    # Observation 1: 'just let p_(v,u) := sum_z γ_i^z p^z_(v,u) to reduce from TIC to IC'.  The
    # same seed must give the same realisations as the independent cascade (PM-015).
    graph = erdos_renyi(400, 6.0, seed=1)
    mix, strength = [0.5, 0.3, 0.2], [0.2, 0.1, 0.05]
    p = float(analytic.topic_link_strength(mix, strength))
    assert p == pytest.approx(0.14)
    topical = ensemble("PM-103", graph, {"topic_mix": mix, "strength": strength}, n=200, initial=3, seed=9)
    blind = ensemble("PM-015", graph, {"p": p}, n=200, initial=3, seed=9)
    # the uniform probability and the per-link weights are compared with the same random numbers
    assert np.array_equal(topical.scalars["cascade_size"], blind.scalars["cascade_size"])
    assert np.array_equal(topical.scalars["duration"], blind.scalars["duration"])
    # with layers: the same as the independent cascade on the graph weighted by Eq. (1)
    src, dst = (np.array(x) for x in zip(*EDGES, strict=True))
    weighted = StaticGraph.from_edges(N, src, dst, analytic.topic_link_strength(MIX, TOPIC_P), directed=True)
    one = ensemble("PM-103", _layers(), {"topic_mix": MIX, "strength": [1.0, 1.0, 1.0]}, n=500,
                   initial=[0], seed=5)
    two = ensemble("PM-015", weighted, {"edge_probabilities": "edge-weights"}, n=500, initial=[0], seed=5)
    assert np.array_equal(one.scalars["cascade_size"], two.scalars["cascade_size"])


def test_linear_threshold_variant_matches_the_exact_distribution() -> None:
    # Eq. (2): node u becomes active when sum_z γ_z sum over active in-neighbours of p^z_(v,u)
    # reaches its threshold, uniform on [0, 1].  Chain 0 -> 1 -> 2 plus 0 -> 2:
    #   P(1 active) = w01;  P(2 active) = P(θ_2 <= w02) + P(1 active) P(w02 < θ_2 <= w02 + w12)
    edges = [(0, 1), (1, 2), (0, 2)]
    topic_w = np.array([[0.8, 0.2], [0.1, 0.5], [0.6, 0.2]])  # weights into node 2 sum to 0.7 per topic
    mix = np.array([0.25, 0.75])
    w01, w12, w02 = analytic.topic_link_strength(mix, topic_w)
    src, dst = (np.array(x) for x in zip(*edges, strict=True))
    net = multilayer([StaticGraph.from_edges(3, src, dst, topic_w[:, z], directed=True) for z in range(2)])
    runs = 40_000
    out = ensemble("PM-103", net, {"topic_mix": mix, "strength": [1.0, 1.0]}, n=runs, initial=[0],
                   seed=6, variant="linear-threshold", keep_node_times=True)
    freq = (~np.isnan(out.node["first_activation_time"])).mean(axis=0)
    exact = [1.0, w01, w02 + w01 * w12]
    for v in (1, 2):
        assert abs(freq[v] - exact[v]) < 4.0 * math.sqrt(exact[v] * (1 - exact[v]) / runs)
    # node 2 is reached in round 1 directly from node 0, or in round 2 once node 1 is active
    late = (out.node["first_activation_time"][:, 2] == 2.0).mean()
    assert abs(late - w01 * w12) < 4.0 * math.sqrt(w01 * w12 * (1 - w01 * w12) / runs)


def test_conditions_of_the_source_are_enforced() -> None:
    graph = erdos_renyi(50, 4.0, seed=1)
    with pytest.raises(ValueError, match="sum to 1"):
        simulate("PM-103", graph, {"topic_mix": [0.5, 0.3, 0.3]}, initial=1)
    with pytest.raises(ValueError, match="one value per topic"):
        simulate("PM-103", graph, {"topic_mix": [0.5, 0.5]}, initial=1)
    with pytest.raises(ValueError, match="must lie in"):
        simulate("PM-103", graph, {"strength": [1.5, 0.1, 0.1]}, initial=1)
    with pytest.raises(ValueError, match="layers"):
        simulate("PM-103", _layers(), {"topic_mix": [0.5, 0.5], "strength": [1.0, 1.0]}, initial=[0])
    # linear threshold: 'the sum of incoming weights in each node and for each topic is no more than 1'
    with pytest.raises(ValueError, match="sum to more than 1"):
        simulate("PM-103", _layers(), {"topic_mix": MIX, "strength": [1.0, 1.0, 1.0]}, initial=[0],
                 variant="linear-threshold")
    ok = simulate("PM-103", _layers(), {"topic_mix": MIX, "strength": [0.5, 0.5, 0.5]}, initial=[0],
                  variant="linear-threshold", seed=1)
    assert ok.stop_reason == "absorbed" and 1 <= ok.scalars["cascade_size"] <= N
