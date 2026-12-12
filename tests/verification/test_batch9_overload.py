"""Verification of three models:

* PM-124 explosive percolation, against Achlioptas, D'Souza, Spencer (2009);
* PM-189 overload breakdown in a growing network, against Holme and Kim (2002);
* PM-156 congestion-aware routing, against Echenique, Gómez-Gardeñes, Moreno (2005).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from scipy import stats

from unde import analytic, ensemble, simulate
from unde.substrates import barabasi_albert
from unde.substrates.static import StaticGraph


# ---------------------------------------------------------------- PM-124
def _keeps_first(rule: str, first: tuple[int, int], second: tuple[int, int]) -> bool:
    """Whether the first of two candidate links is kept; each candidate is given
    by the sizes of the clusters at its two ends."""
    if rule == "random":
        return True
    if rule == "bohman-frieze":
        return first == (1, 1)
    def value(c: tuple[int, int]) -> int:
        return c[0] * c[1] if "product" in rule else c[0] + c[1]
    if rule.startswith("max"):
        return value(first) >= value(second)
    return value(first) <= value(second)


def _exact_largest_cluster(n: int, links: int, rule: str) -> dict[int, Fraction]:
    """Distribution of the largest cluster after ``links`` links on ``n`` nodes,
    by following every pair of candidate links through the chain of partitions.
    A partition is a tuple that gives every node the label of its cluster."""
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    weight = Fraction(1, len(pairs) ** 2)
    dist: dict[tuple[int, ...], Fraction] = {tuple(range(n)): Fraction(1)}
    for _ in range(links):
        new: dict[tuple[int, ...], Fraction] = defaultdict(Fraction)
        for part, prob in dist.items():
            size = Counter(part)
            for (a1, b1), (a2, b2) in itertools.product(pairs, repeat=2):
                first = (size[part[a1]], size[part[b1]])
                second = (size[part[a2]], size[part[b2]])
                a, b = (a1, b1) if _keeps_first(rule, first, second) else (a2, b2)
                low, high = sorted((part[a], part[b]))
                new[tuple(low if x == high else x for x in part)] += prob * weight
        dist = new
    out: dict[int, Fraction] = defaultdict(Fraction)
    for part, prob in dist.items():
        out[max(Counter(part).values())] += prob
    return dict(out)


@pytest.mark.parametrize("rule", ["product", "sum", "bohman-frieze", "random", "max-product", "max-sum"])
def test_choice_process_matches_exact_enumeration(rule: str) -> None:
    """Five nodes, four links: the exact distribution of the largest cluster (every
    pair of candidate links followed through all partitions of the nodes) against
    20 000 simulated runs, by a chi-square test."""
    n, links = 5, 4
    exact = _exact_largest_cluster(n, links, rule)
    assert sum(exact.values()) == 1
    e = ensemble("PM-124", n=20_000, seed=17, nodes=n, selection=rule, max_time=links / n)
    assert set(e.scalars["links_added"]) == {links}
    seen = Counter(int(c) for c in e.scalars["largest_cluster"])
    assert set(seen) <= set(exact)
    values = sorted(exact)
    observed = np.array([seen[v] for v in values], float)
    expected = np.array([float(exact[v]) for v in values]) * observed.sum()
    # outcomes expected fewer than 5 times are left out of the chi-square test (which then
    # compares the runs that fell on the other outcomes); such an outcome occurring more
    # than 20 times would have a probability below 1e-6
    keep = expected > 5
    assert keep.sum() >= 2
    assert np.all(observed[~keep] <= 20)
    scale = observed[keep].sum() / expected[keep].sum()
    assert stats.chisquare(observed[keep], expected[keep] * scale).pvalue > 1e-3


def test_choice_rules_differ_as_the_report_says() -> None:
    """Fig. 1B of the report: candidate e1 joins clusters of 2 and 7 nodes, e2 joins
    two clusters of 4 nodes.  The product rule keeps e1 (14 < 16), the sum rule
    keeps e2 (9 > 8), and Bohman-Frieze keeps e2 (e1 does not join two single nodes)."""
    from unde.engines.e10_choice import SELECTIONS, choose

    a, b = np.array([2, 4]), np.array([7, 4])
    kept = {name: int(choose(code, a, b)) for code, name in enumerate(SELECTIONS)}
    assert kept == {"random": 0, "product": 0, "sum": 1, "max-product": 1, "max-sum": 0,
                    "bohman-frieze": 1}


def test_random_links_follow_the_erdos_renyi_curve() -> None:
    """Links added at random: the share of nodes in the largest cluster after r n
    links is the solution of S = 1 - exp(-2 r S) (0.5828 at r = 0.75, 0.7968 at
    r = 1); the report quotes its form 4r - 2 just above r = 1/2.  20 runs with
    200 000 nodes; tolerance four standard errors plus 10/n for the finite size."""
    n = 200_000
    assert analytic.random_links_largest_share(0.4) == 0.0
    assert analytic.random_links_largest_share(math.log(2.0)) == pytest.approx(0.5, abs=1e-9)
    assert analytic.random_links_largest_share(0.51) == pytest.approx(4 * 0.51 - 2, rel=0.05)
    for r in (0.75, 1.0):
        e = ensemble("PM-124", n=20, seed=5, nodes=n, selection="random", max_time=r)
        share = e.scalars["largest_share"]
        sem = share.std(ddof=1) / math.sqrt(share.size)
        assert abs(share.mean() - analytic.random_links_largest_share(r)) < 4 * sem + 10 / n


def test_product_rule_window_and_threshold_of_the_report() -> None:
    """The report's numbers for the product rule, with its own ensemble size (50
    runs): the number of links Δ between a largest cluster below n^(1/2) and one
    above n/2 is below 2 n^(2/3) and is not proportional to n, and t1/n is 0.888
    (printed to three digits; the mean of 50 runs has a standard error of 0.0001)."""
    reported = analytic.explosive_percolation_reported()
    mean_window = {}
    for n in (64_000, 512_000):
        e = ensemble("PM-124", n=50, seed=3, nodes=n, max_time=1.0)
        window = e.scalars["window"]
        assert np.all(np.isfinite(window))
        mean_window[n] = float(window.mean())
        assert window.mean() < reported["window_bound"] * n ** reported["window_exponent"]
        if n == 512_000:
            t1 = e.scalars["t1_per_node"]
            assert t1.std(ddof=1) / math.sqrt(t1.size) < 2e-4
            assert t1.mean() == pytest.approx(reported["threshold"], abs=1e-3)
            assert np.all(e.scalars["t0_per_node"] < t1)
    # eight times the nodes: Δ grows by 8^(2/3) = 4 if it scales as n^(2/3), by 8 if it is extensive
    growth = mean_window[512_000] / mean_window[64_000]
    assert 3.4 < growth < 4.2


def test_random_links_window_of_the_report() -> None:
    """The report: 'Δ > 0.193 n in ER'.  The largest cluster passes n/2 at r = ln 2
    (from S = 1 - exp(-2 r S)), and passes n^(1/2) just below r = 1/2, more closely
    the larger n is; so Δ/n lies above ln 2 - 1/2 = 0.193 and falls towards it."""
    reported = analytic.explosive_percolation_reported()["random_window_per_node"]
    assert math.log(2.0) - 0.5 == pytest.approx(reported, abs=5e-4)
    per_node = {}
    for n in (64_000, 512_000):
        e = ensemble("PM-124", n=50, seed=9, nodes=n, selection="random", max_time=1.0)
        w = e.scalars["window_per_node"]
        per_node[n] = float(w.mean())
        t1 = e.scalars["t1_per_node"]
        assert abs(t1.mean() - math.log(2.0)) < 4 * t1.std(ddof=1) / math.sqrt(t1.size) + 10 / n
        assert np.all(e.scalars["t0_per_node"] < 0.5)
    assert reported < per_node[512_000] < per_node[64_000] < 0.26


# ---------------------------------------------------------------- PM-189
def _csr(g: nx.Graph) -> tuple[np.ndarray, np.ndarray]:
    n = g.number_of_nodes()
    indptr = np.zeros(n + 1, np.int64)
    indices = []
    for v in range(n):
        nb = sorted(g.neighbors(v))
        indices.extend(nb)
        indptr[v + 1] = indptr[v] + len(nb)
    return indptr, np.asarray(indices, np.int64)


def test_load_is_betweenness_over_ordered_pairs() -> None:
    """The load kernel against networkx on random graphs (connected or not), and
    against three statements of the source: a new node linked to m otherwise
    unconnected nodes carries m (m - 1) (Sec. III, 'When C_B^max = m(m - 1), a new
    vertex becomes overloaded when it attaches its last edge'); the middle of a
    chain of s nodes carries about s^2 / 2 (exactly (s - 1)^2 / 2 for odd s); and
    Eq. (8): in a connected graph the loads add up to N (N - 1)(l - 1), l the mean
    distance."""
    from unde.engines.e7_growth import load_and_distances

    rng = np.random.default_rng(4)
    for n, p in ((30, 0.04), (30, 0.1), (60, 0.08), (12, 0.5)):
        g = nx.gnp_random_graph(n, p, seed=int(rng.integers(1 << 30)))
        load, inverse, largest = load_and_distances(*_csr(g))
        expected = nx.betweenness_centrality(g, normalized=False)  # counts each pair once
        assert np.allclose(load, [2.0 * expected[v] for v in range(n)], atol=1e-9)
        lengths = dict(nx.all_pairs_shortest_path_length(g))
        assert inverse == pytest.approx(sum(1.0 / d for v in lengths for d in lengths[v].values() if d))
        assert largest == max(len(c) for c in nx.connected_components(g))
    m = 12
    load, _, largest = load_and_distances(*_csr(nx.star_graph(m)))
    assert load[0] == m * (m - 1) and np.all(load[1:] == 0) and largest == m + 1
    s = 41
    load, _, _ = load_and_distances(*_csr(nx.path_graph(s)))
    assert load.max() == load[s // 2] == (s - 1) ** 2 / 2
    g = nx.connected_watts_strogatz_graph(50, 4, 0.2, seed=3)
    load, _, _ = load_and_distances(*_csr(g))
    assert load.sum() == pytest.approx(50 * 49 * (nx.average_shortest_path_length(g) - 1.0))


def test_attachment_follows_eq_1() -> None:
    """Eq. (1): a new node links to u with probability (k_u + 1) / sum_w (k_w + 1);
    here over the nodes it is not yet linked to (no multiple links).  A fixed
    graph with degrees 3, 1, 1, 1, 0, 0 and the new node already linked to one
    node of degree 1; 60 000 draws, chi-square.  With random attachment the same
    nodes are equally likely."""
    from unde.engines.e7_growth import attach
    from unde.engines.rng import seed_state

    eu = np.array([0, 0, 0, 6], np.int64)
    ev = np.array([1, 2, 3, 3], np.int64)
    degree = np.array([3, 1, 1, 2, 0, 0, 1], np.int64)
    rng = seed_state(np.uint64(12))
    for preferential, weights in ((True, {0: 4, 1: 2, 2: 2, 4: 1, 5: 1}), (False, dict.fromkeys((0, 1, 2, 4, 5), 1))):
        draws = Counter(int(attach(7, eu, ev, 4, degree, 6, preferential, rng)) for _ in range(60_000))
        assert set(draws) == set(weights)
        total = sum(weights.values())
        expected = [60_000 * weights[u] / total for u in sorted(weights)]
        assert stats.chisquare([draws[u] for u in sorted(weights)], expected).pvalue > 1e-3
    # nothing left to link to
    assert attach(2, np.array([0], np.int64), np.array([1], np.int64), 1, np.array([1, 1], np.int64), 1,
                  True, rng) == -1


def test_growth_without_overload_and_an_exact_breakdown_cycle() -> None:
    """Two cases worked out by hand.  (1) With a load limit that is never reached the
    network grows as in the source's Sec. II: one link per time step, L(t) = t, a
    new node every m steps, every new node with exactly m links.  (2) m0 = m = 3
    and a limit of 5: the first new node must link to all three initial nodes; with
    two links it carries a load of 2, with three a load of 3 x 2 = 6 > 5, so it loses
    its links at the third step; every later node finds only unlinked nodes and
    repeats this.  The numbers of links are 1, 2, 0, 1, 2, 0, ... and the largest
    component is 2, 3, 1, ..."""
    r = simulate("PM-189", max_time=200, seed=1, initial_nodes=8, links_per_node=4, max_load=1e12)
    t = r.t
    assert np.array_equal(r.series["links"], t) and r.scalars["n_nodes"] == 8 + 200 // 4
    assert r.scalars["n_nodes_broken"] == 0 and np.isnan(r.scalars["first_breakdown_time"])
    assert np.all(r.node["degree"][8:] >= 4) and r.node["degree"].sum() == 2 * 200

    r = simulate("PM-189", max_time=30, seed=3, initial_nodes=3, links_per_node=3, max_load=5.0)
    assert r.series["links"][1:].tolist() == [1, 2, 0] * 10
    assert r.series["largest connected component"][1:].tolist() == [2, 3, 1] * 10
    assert r.series["nodes broken in this step"][1:].tolist() == [0, 0, 1] * 10
    assert r.scalars["n_nodes_broken"] == 10 and r.scalars["first_breakdown_time"] == 3.0
    assert r.scalars["mean_time_between_breakdowns"] == 3.0
    # the limit of the intrinsic case grows with the network: c (m0 + t/m) with c = 1.2 passes 6
    # at t = 6, so the first node still breaks (limit 4.8 at t = 3) and the second (7.2) does not
    r = simulate("PM-189", max_time=6, seed=3, initial_nodes=3, links_per_node=3, max_load=0.0,
                 max_load_per_node=1.2)
    assert r.series["links"][1:].tolist() == [1, 2, 0, 1, 2, 3]


@pytest.mark.parametrize(("attachment", "largest", "links", "first_breakdown"),
                         [("preferential", 159, 1133, 840), ("random", 207, 2030, None)],
                         ids=["preferential", "random"])
def test_fig_1_maxima_and_times_lie_within_the_spread_of_runs(
        attachment: str, largest: int, links: int, first_breakdown: int | None) -> None:
    """Figs. 1 and 3 of the source show one 'typical run' each (C_B^max = 700,
    m0/2 = m = 12) and print the largest values reached: S_max = 159 and
    L_max = 1133 with preferential attachment (first overload at t ≈ 840), S_max =
    207 and L_max = 2030 with random attachment.  Eight runs of 3000 links here:
    each printed value must lie within two standard deviations of the runs (where
    a single run of the same process lies 19 times in 20), and every run must have
    broken up by the end, as in both figures."""
    e = ensemble("PM-189", n=8, seed=21, max_time=3000, attachment=attachment)

    def consistent(name: str, printed: float) -> bool:
        x = e.scalars[name].astype(float)
        return bool(abs(printed - x.mean()) < 2.0 * x.std(ddof=1))

    assert consistent("largest_component_max", largest)
    assert consistent("links_max", links)
    if first_breakdown is not None:
        assert consistent("first_breakdown_time", first_breakdown)
    # the network has broken up by the end: the largest component is far below its maximum
    assert np.all(e.scalars["largest_component"] < 0.5 * e.scalars["largest_component_max"])


def _forms_giant_component(m: int, seed: int) -> bool:
    """Eq. (10) of the source for one run of the ICA case with c_B^max = 5 and
    m0 = 2m: S > N/2 at every time with 3 m0 <= N(t) <= 6 m0, N(t) = m0 + t/m."""
    m0 = 2 * m
    r = simulate("PM-189", seed=seed, max_time=5 * m0 * m, initial_nodes=m0, links_per_node=m,
                 max_load=0.0, max_load_per_node=5.0)
    t = r.t
    n_t = m0 + t / m
    inside = (n_t >= 3 * m0) & (n_t <= 6 * m0)
    return bool(np.all(r.series["largest connected component"][inside] > n_t[inside] / 2.0))


@pytest.mark.parametrize(("m", "printed"), [(6, 0.90), (8, 0.94)], ids=["m=6", "m=8"])
def test_giant_component_share_of_fig_9(m: int, printed: float) -> None:
    """Fig. 9 of the source: the share of runs of the ICA case (c_B^max = 5, m0 = 2m,
    preferential attachment) that form a giant component by the criterion of
    Eq. (10), read off the figure as 0.90 for m = 6 and 0.94 for m = 8.  100 runs
    each; the count must be compatible with the printed share (two-sided binomial
    test at the 1 % level; the reading of the figure is good to about 0.02)."""
    runs = 100
    formed = sum(_forms_giant_component(m, seed) for seed in range(runs))
    assert stats.binomtest(formed, runs, printed).pvalue > 0.01


# ---------------------------------------------------------------- PM-156
def _graph(g: nx.Graph) -> StaticGraph:
    edges = np.asarray(list(g.edges()), np.int64)
    return StaticGraph.from_edges(g.number_of_nodes(), edges[:, 0], edges[:, 1], directed=False)


def test_next_hop_minimises_eq_1() -> None:
    """Eq. (1): the packet goes to the neighbour i with the smallest
    h d_i + (1 - h) c_i.  The kernel against a direct evaluation on random graphs
    with random queues, and against the source's remark that a neighbour i with
    c_i - c_min > 2h / (1 - h) is never chosen."""
    from unde.engines.e9_routing import hop_distances, next_hop
    from unde.engines.rng import seed_state

    rng = np.random.default_rng(8)
    state = seed_state(np.uint64(5))
    for h in (1.0, 0.85, 0.5, 0.0):
        g = nx.connected_watts_strogatz_graph(40, 6, 0.3, seed=int(rng.integers(1 << 30)))
        sg = _graph(g)
        indptr, indices = np.asarray(sg.indptr, np.int64), np.asarray(sg.indices, np.int64)
        dist = hop_distances(indptr, indices)
        lengths = dict(nx.all_pairs_shortest_path_length(g))
        assert all(dist[u, v] == lengths[u][v] for u in g for v in g)
        for _ in range(400):
            queues = rng.integers(0, 30, size=40)
            node, dest = (int(x) for x in rng.choice(40, size=2, replace=False))
            value = {i: h * lengths[i][dest] + (1.0 - h) * queues[i] for i in g.neighbors(node)}
            chosen = int(next_hop(indptr, indices, dist, queues, node, dest, h, state))
            assert value[chosen] == pytest.approx(min(value.values()), abs=1e-9)
            if h < 1.0:
                least = min(queues[i] for i in g.neighbors(node))
                assert queues[chosen] - least <= 2.0 * h / (1.0 - h) + 1e-9
    # equal neighbours are equally likely: a square, opposite corners
    sg = _graph(nx.cycle_graph(4))
    indptr, indices = np.asarray(sg.indptr, np.int64), np.asarray(sg.indices, np.int64)
    dist = hop_distances(indptr, indices)
    picks = Counter(int(next_hop(indptr, indices, dist, np.zeros(4, np.int64), 0, 2, 1.0, state))
                    for _ in range(20_000))
    assert set(picks) == {1, 3}
    assert stats.binomtest(picks[1], 20_000, 0.5).pvalue > 1e-3


def _sending_shares_by_enumeration(g: nx.Graph) -> np.ndarray:
    """Share of the packets each node sends when a packet moves to a uniformly
    chosen neighbour that is one hop closer: every route of every ordered pair is
    followed with its probability."""
    n = g.number_of_nodes()
    lengths = dict(nx.all_pairs_shortest_path_length(g))
    load = np.zeros(n)

    def walk(node: int, dest: int, prob: float) -> None:
        if node == dest:
            return
        load[node] += prob
        closer = [i for i in g.neighbors(node) if lengths[i][dest] == lengths[node][dest] - 1]
        for i in closer:
            walk(i, dest, prob / len(closer))

    for s in range(n):
        for d in range(n):
            if s != d:
                walk(s, d, 1.0)
    return load / (n * (n - 1))


def test_sending_shares_and_threshold_for_distance_only_routing() -> None:
    """With h = 1 a node's queue grows without bound once it must send more than one
    packet per step.  The share of all packets a node sends is computed exactly and
    checked against a route-by-route enumeration on small graphs; on a star with n
    leaves the hub sends n / (n + 1) of all packets, so congestion starts at
    p = (n + 1) / n."""
    for g in (nx.cycle_graph(7), nx.grid_2d_graph(3, 4), nx.barabasi_albert_graph(25, 2, seed=1),
              nx.connected_watts_strogatz_graph(20, 4, 0.3, seed=2)):
        g = nx.convert_node_labels_to_integers(g)
        assert np.allclose(analytic.routing_sending_shares(_graph(g)), _sending_shares_by_enumeration(g))
    star = _graph(nx.star_graph(9))
    shares = analytic.routing_sending_shares(star)
    assert shares[0] == pytest.approx(9 / 10) and np.allclose(shares[1:], 1 / 10)
    assert analytic.routing_distance_only_threshold(star) == pytest.approx(10 / 9)


@pytest.mark.parametrize("h", [1.0, 0.85])
def test_star_has_an_exact_order_parameter(h: float) -> None:
    """A star with 9 leaves, worked out by hand: every packet between two leaves and
    every packet created at the hub must be sent by the hub, a share 9/10 of all
    packets, and the hub sends one per step.  For p >= 2 packets pile up at the hub
    at the rate 9p/10 - 1 per step, so the order parameter of Eq. (2) is 9/10 - 1/p.
    This needs the leaves to stay nearly empty: a leaf receives p/10 new packets per
    step and sends one, so for p <= 4 a leaf queue of 12 has a probability below
    1e-4 per step, and with h = 0.85 the hub then sends each packet straight to its
    destination (a detour needs a queue difference above 2h/(1 - h) = 11.3).
    Tolerance: four standard errors of the measured slope; the number of packets the
    hub must send in T steps is a sum of T p independent draws with probability 9/10."""
    star = _graph(nx.star_graph(9))
    steps = 20_000
    for p in (2, 3, 4):
        r = simulate("PM-156", star, max_time=steps, seed=7, rate=p, awareness=h)
        s = r.scalars
        assert s["packets_created"] == p * steps
        assert s["packets_created"] == s["packets_delivered"] + s["packets_in_network"]
        assert analytic.routing_distance_only_order_parameter(star, p) == pytest.approx(0.9 - 1.0 / p)
        window = steps - steps // 2
        sem = math.sqrt(window * p * 0.9 * 0.1) / (window * p)
        assert abs(s["order_parameter"] - (0.9 - 1.0 / p)) < 4 * sem
        assert r.series["packets in the network"][-1] == s["packets_in_network"]
    # below the threshold 10/9 nothing piles up
    r = simulate("PM-156", star, max_time=steps, seed=7, rate=1, awareness=h)
    assert r.scalars["packets_in_network"] < 100 and abs(r.scalars["order_parameter"]) < 0.01


def test_congestion_sets_in_at_the_computed_threshold() -> None:
    """Routing by distance alone (h = 1) on a scale-free network of 400 nodes: below
    the threshold 1 / (largest sending share) the number of packets stays bounded
    and packets take, on average, at least as many steps as their source and
    destination are apart and not many more; above it the order parameter is
    (largest share) - 1/p while only the busiest node is congested.  Tolerance:
    four standard errors, as for the star."""
    g = barabasi_albert(400, 2, seed=5)
    shares = np.sort(analytic.routing_sending_shares(g))
    threshold = analytic.routing_distance_only_threshold(g)
    assert threshold == pytest.approx(1.0 / shares[-1]) and threshold > 2.0
    below = math.floor(threshold) - (1 if threshold == math.floor(threshold) else 0)
    steps = 20_000
    r = simulate("PM-156", g, max_time=steps, seed=1, rate=below, awareness=1.0)
    assert abs(r.scalars["order_parameter"]) < 0.01
    nxg = nx.Graph(list(zip(*np.nonzero(g.to_scipy().toarray()), strict=True)))
    mean_distance = nx.average_shortest_path_length(nxg)
    assert mean_distance <= r.scalars["mean_delivery_time"]
    above = math.floor(threshold) + 1
    assert above * shares[-2] < 1.0, "only the busiest node is congested at this rate"
    r = simulate("PM-156", g, max_time=steps, seed=1, rate=above, awareness=1.0)
    expected = analytic.routing_distance_only_order_parameter(g, above)
    assert expected == pytest.approx(shares[-1] - 1.0 / above)
    window = steps - steps // 2
    sem = math.sqrt(window * above * shares[-1] * (1.0 - shares[-1])) / (window * above)
    assert abs(r.scalars["order_parameter"] - expected) < 4 * sem
    assert r.scalars["longest_queue"] > 0.9 * r.scalars["packets_in_network"]
