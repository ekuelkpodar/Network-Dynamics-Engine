"""Verification of backpressure scheduling (PM-157) against Tassiulas and
Ephremides (1992): the three stages of the policy by hand, the chosen link
set against every matching, one queue against its exact Markov chain, and
the edge of the stability region (Theorems 3.2 and 4.1) on a two-hop line.

The source has no simulations and prints no numbers, so nothing published
could be compared.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.stats import poisson

import unde
from unde.engines.e9_backpressure import choose_links, link_weights, switched_on
from unde.substrates.static import StaticGraph


def _graph(edges: list[tuple[int, int]], n: int, directed: bool = False) -> StaticGraph:
    return StaticGraph.from_edges(n, [e[0] for e in edges], [e[1] for e in edges], directed=directed)


def test_weights_classes_and_switching_by_hand() -> None:
    # a line 0 - 1 - 2 - 3 with links in both directions; class 0 is bound for node 3, class 1 for node 0
    tail = np.array([0, 1, 1, 2, 2, 3])
    head = np.array([1, 0, 2, 1, 3, 2])
    destinations = np.array([3, 0])
    out_links = np.array([1, 2, 2, 1])
    queues = np.array([[5, 0],     # node 0 (the destination of class 1 holds none of it)
                       [2, 4],
                       [6, 1],
                       [0, 3]])    # node 3 (the destination of class 0)
    weights, classes = link_weights(queues, tail, head, destinations)
    # Stage 1, D_ij = X[q, j] - X[h, j], or X[q, j] if h is the destination of class j:
    #  0->1: class 0: 5 - 2 = 3;  class 1: 0 - 4 = -4          -> 3, class 0
    #  1->0: class 0: 2 - 5 = -3; class 1: head is its destination, 4  -> 4, class 1
    #  1->2: class 0: 2 - 6 = -4; class 1: 4 - 1 = 3           -> 3, class 1
    #  2->1: class 0: 6 - 2 = 4;  class 1: 1 - 4 = -3          -> 4, class 0
    #  2->3: class 0: head is its destination, 6; class 1: 1 - 3 = -2  -> 6, class 0
    #  3->2: class 0: 0 - 6 = -6; class 1: 3 - 1 = 2           -> 2, class 1
    assert weights.tolist() == [3, 4, 3, 4, 6, 2]
    assert classes.tolist() == [0, 1, 1, 0, 0, 1]
    # Stage 2 with matchings: {1->0, 2->3} weighs 4 + 6 = 10; no other pair of node-disjoint links
    # weighs as much (0->1 with 2->3: 9; a middle link alone: at most 4)
    chosen = choose_links(weights, tail, head, "matching")
    assert chosen.tolist() == [False, True, False, False, True, False]
    # Stage 3: on only if the queue served is longer than the number of links leaving its node:
    # 1->0 serves class 1 at node 1: 4 > 2; 2->3 serves class 0 at node 2: 6 > 2
    assert switched_on(queues, tail, classes, chosen, out_links).tolist() == chosen.tolist()
    short = queues.copy()
    short[1, 1] = 2    # weight of 1->0 is now 2, of 1->2 is 1; the matching {0->1, 2->3} weighs 9
    weights, classes = link_weights(short, tail, head, destinations)
    assert weights.tolist() == [3, 2, 1, 4, 6, 2]
    chosen = choose_links(weights, tail, head, "matching")
    assert chosen.tolist() == [True, False, False, False, True, False]
    # without a constraint every link of positive weight is chosen
    weights, classes = link_weights(queues, tail, head, destinations)
    everything = choose_links(weights, tail, head, "none")
    assert everything.all()
    # 3->2 serves class 1 at node 3, which holds 3 > 1 packets; 0->1 serves class 0 at node 0: 5 > 1
    assert switched_on(queues, tail, classes, everything, out_links).all()
    few = np.array([[1, 0], [2, 2], [2, 1], [0, 1]])
    weights, classes = link_weights(few, tail, head, destinations)
    on = switched_on(few, tail, classes, choose_links(weights, tail, head, "none"), out_links)
    assert not on.any()    # no queue is longer than the number of links leaving its node


def _matchings(pairs: list[tuple[int, int]]) -> list[tuple[int, ...]]:
    """All sets of pairs (by index) in which no node occurs twice."""
    out: list[tuple[int, ...]] = []
    for size in range(len(pairs) + 1):
        for subset in itertools.combinations(range(len(pairs)), size):
            nodes = [v for i in subset for v in pairs[i]]
            if len(nodes) == len(set(nodes)):
                out.append(subset)
    return out


def test_chosen_links_are_a_heaviest_matching() -> None:
    """Stage 2 against a search over every matching, on random small networks
    with random queues (undirected, so every link has two directions)."""
    rng = np.random.default_rng(11)
    for trial in range(60):
        n = int(rng.integers(3, 8))
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.5]
        if not pairs:
            continue
        tail = np.array([p[0] for p in pairs] + [p[1] for p in pairs])
        head = np.array([p[1] for p in pairs] + [p[0] for p in pairs])
        n_classes = int(rng.integers(1, 4))
        destinations = rng.choice(n, size=n_classes, replace=False)
        queues = rng.integers(0, 9, size=(n, n_classes))
        queues[destinations, np.arange(n_classes)] = 0
        weights, _ = link_weights(queues, tail, head, destinations)
        chosen = choose_links(weights, tail, head, "matching")
        # it is a matching and contains no link of weight 0 or less
        used = np.concatenate([tail[chosen], head[chosen]])
        assert used.size == np.unique(used).size, trial
        assert np.all(weights[chosen] > 0), trial
        # per pair of nodes the heavier direction, never negative
        pair_weight = [max(0, int(weights[i]), int(weights[i + len(pairs)])) for i in range(len(pairs))]
        best = max(sum(pair_weight[i] for i in subset) for subset in _matchings(pairs))
        assert int(weights[chosen].sum()) == best, trial


def _stationary_mean(arrival: float, service: float, size: int = 400) -> float:
    """Mean of the chain X' = X - B 1[X > 1] + A, with B Bernoulli(service)
    and A Poisson(arrival), from its transition matrix cut at ``size``."""
    a = poisson.pmf(np.arange(size), arrival)
    p = np.zeros((size, size))
    for x in range(size):
        room = size - x
        if x > 1:
            p[x, x:] += (1.0 - service) * a[:room]
            p[x, x - 1:] += service * a[:room + 1]
        else:
            p[x, x:] += a[:room]
        p[x, -1] += 1.0 - p[x].sum()
    w, v = np.linalg.eig(p.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    pi = pi / pi.sum()
    assert pi[-1] < 1e-12    # the cut is harmless
    return float(pi @ np.arange(size))


def test_single_queue_matches_its_exact_markov_chain() -> None:
    """One link 0 -> 1 into the destination: the queue at node 0 is served
    (with probability m) exactly when it holds more than one packet, the
    number of links leaving node 0 (Stage 3 of the policy).  Its long-run mean
    is that of a Markov chain solved here from its transition matrix."""
    g = _graph([(0, 1)], 2, directed=True)
    arrival, service = 0.3, 0.6
    slots = 400_000
    run = unde.simulate("PM-157", g, {"arrival_rate": arrival, "service_probability": service,
                                      "destinations": [1], "sources": [0], "constraint": "matching"},
                        seed=5, max_time=slots)
    x = run.series["packets in the network"][slots // 10:]
    batches = x[: x.size // 40 * 40].reshape(40, -1).mean(axis=1)
    mean, se = float(batches.mean()), float(batches.std(ddof=1) / math.sqrt(40))
    exact = _stationary_mean(arrival, service)
    assert 1.0 < exact < 5.0
    assert abs(mean - exact) < 5.0 * se, (mean, exact, se)
    assert se < 0.02 * exact    # the comparison has teeth
    # without arrivals nothing ever happens
    quiet = unde.simulate("PM-157", g, {"arrival_rate": 0.0, "destinations": [1], "sources": [0]},
                          seed=1, max_time=3)
    assert quiet.scalars["packets_arrived"] == 0 and quiet.scalars["mean_links_on"] == 0.0


# constraint, service probability, capacity of the line 0 - 1 - 2 for packets from 0 to 2.
# 'matching': the two hops share node 1, so one of them works per slot and a packet needs two
# successful slots: m / 2.  'none': both hops work in every slot: m.
LINES = [("matching", 1.0, 0.5), ("matching", 0.5, 0.25), ("none", 1.0, 1.0), ("none", 0.5, 0.5)]


@pytest.mark.parametrize(("constraint", "service", "capacity"), LINES)
def test_two_hop_line_is_stable_exactly_below_its_capacity(constraint: str, service: float,
                                                           capacity: float) -> None:
    """Theorem 3.2: the policy keeps the queues bounded for every arrival rate
    that some schedule could carry.  Theorem 4.1: above that, the number of
    packets grows without bound.  On the line the largest rate that can be
    carried is known exactly (see ``LINES``)."""
    g = _graph([(0, 1), (1, 2)], 3)
    slots = 20_000
    base = {"service_probability": service, "destinations": [2], "sources": [0], "constraint": constraint}
    below = unde.ensemble("PM-157", g, {**base, "arrival_rate": 0.8 * capacity}, n=4, seed=2, max_time=slots)
    above = unde.ensemble("PM-157", g, {**base, "arrival_rate": 1.2 * capacity}, n=4, seed=2, max_time=slots)
    # below: what arrives is delivered; the content of the network does not grow with time.
    # (If it grew at only a tenth of the excess rate tested below, 40 to 400 packets would
    # wait at the end; the bound is set per case from that.)
    assert np.all(below.scalars["packets_in_network"] < 0.02 * capacity * slots), below.scalars
    assert np.all(np.abs(below.scalars["late_growth_per_slot"]) < 0.005)
    # above: the network cannot deliver more than `capacity` per slot, so at least the excess
    # 0.2 x capacity per slot piles up, apart from the noise of the Poisson arrivals and of the
    # service (standard deviation at most sqrt(1.2 x capacity x slots) + sqrt(slots / 4))
    excess = 0.2 * capacity * slots
    noise = math.sqrt(1.2 * capacity * slots) + math.sqrt(slots / 4.0)
    waiting = above.scalars["packets_in_network"]
    assert np.all(waiting > excess - 5.0 * noise), (waiting, excess, noise)
    # (more than the excess may pile up: under 'matching' the second hop gets the larger weight
    # only while node 1 holds at least half of what node 0 holds, so node 1 fills up as well)
    assert np.all(above.scalars["late_growth_per_slot"] > 0.1 * capacity)


def test_packets_are_conserved_and_delivered_with_several_destinations() -> None:
    g = unde.graphs.random_regular(30, 3, seed=4)
    for constraint in ("matching", "none"):
        run = unde.simulate("PM-157", g, {"arrival_rate": 0.004, "destinations": [0, 7, 19],
                                          "constraint": constraint}, seed=8, max_time=6000)
        s = run.scalars
        assert s["packets_arrived"] == s["packets_delivered"] + s["packets_in_network"]
        assert s["n_destinations"] == 3 and s["n_links"] == 90
        # the queues summed over the nodes are the packets in the network
        assert int(run.node["queue"].sum()) == s["packets_in_network"]
        # 29 sources x 3 classes x 0.004 = 0.348 packets per slot arrive; they are delivered at
        # that rate (Poisson noise: sqrt(0.348 x 6000) = 46 packets), the rest waits in the network
        assert abs(s["packets_arrived"] - 0.348 * 6000) < 5 * 46
        assert s["packets_delivered"] > 0.7 * s["packets_arrived"]
        assert abs(s["late_growth_per_slot"]) < 0.02
        # the recorded series agrees with the final counts
        assert run.series["packets delivered so far"][-1] == s["packets_delivered"]
        assert run.series["packets in the network"][-1] == s["packets_in_network"]
        # with matchings no node is in two links at once: at most 15 links are on
        if constraint == "matching":
            assert run.series["links switched on in the slot"].max() <= 15


def test_refusals() -> None:
    line = _graph([(0, 1), (1, 2)], 3)
    one_way = _graph([(0, 1), (1, 2)], 3, directed=True)
    with pytest.raises(ValueError, match="only the nodes 0 to 2"):
        unde.simulate("PM-157", line, {"destinations": [3]}, seed=1, max_time=5)
    with pytest.raises(ValueError, match="different node numbers"):
        unde.simulate("PM-157", line, {"destinations": [1, 1]}, seed=1, max_time=5)
    with pytest.raises(ValueError, match="greater than 0 and at most 1"):
        unde.simulate("PM-157", line, {"service_probability": 0.0}, seed=1, max_time=5)
    # on the one-way line packets created at node 2 could never reach node 0
    with pytest.raises(ValueError, match="cannot be reached"):
        unde.simulate("PM-157", one_way, {"destinations": [0]}, seed=1, max_time=5)
    # towards node 2 it works, and packets created at the destination itself do not exist
    run = unde.simulate("PM-157", one_way, {"destinations": [2], "arrival_rate": 0.2}, seed=1, max_time=500)
    assert run.scalars["packets_delivered"] > 0
    big = unde.graphs.random_regular(402, 3, seed=1)
    with pytest.raises(ValueError, match="at most 400 nodes"):
        unde.simulate("PM-157", big, {}, seed=1, max_time=5)
    assert unde.simulate("PM-157", big, {"constraint": "none"}, seed=1, max_time=5).scalars["slots"] == 5
