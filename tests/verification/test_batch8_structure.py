"""Verification of three structural models of engine E10:

* PM-193 Cont–Bouchaud herding, against Cont and Bouchaud (2000);
* PM-277 limited path percolation, against López, Parshani, Cohen, Carmi, Havlin (2007);
* PM-162 food-web co-extinction, against Dunne, Williams, Martinez (2002).
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict

import networkx as nx
import numpy as np
import pytest
from scipy import stats

from unde import analytic, ensemble, simulate
from unde.engines.e10_clusters import cluster_sizes, random_pairs
from unde.substrates import barabasi_albert, directed_random, erdos_renyi, path, ring
from unde.substrates.static import StaticGraph


# ---------------------------------------------------------------- PM-193
def _exact_demand_distribution(n: int, p: float, a: float) -> dict[int, float]:
    """Distribution of the excess demand of one period, by listing every graph
    on ``n`` agents and every decision of its clusters."""
    pairs = list(itertools.combinations(range(n), 2))
    out: dict[int, float] = defaultdict(float)
    for kept in itertools.product((False, True), repeat=len(pairs)):
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(pair for pair, k in zip(pairs, kept, strict=True) if k)
        weight = math.prod(p if k else 1.0 - p for k in kept)
        sizes = [len(c) for c in nx.connected_components(g)]
        for choice in itertools.product((1, -1, 0), repeat=len(sizes)):
            prob = weight * math.prod(a if c else 1.0 - 2.0 * a for c in choice)
            out[sum(s * c for s, c in zip(sizes, choice, strict=True))] += prob
    return dict(out)


def test_herding_matches_exact_enumeration() -> None:
    """Four agents, link probability c/N = 0.3, a = N_order/(2N) = 0.25: the exact
    distribution of the excess demand (all 64 graphs, all cluster decisions)
    against 20 000 simulated periods, by a chi-square test."""
    exact = _exact_demand_distribution(4, 0.3, 0.25)
    assert sum(exact.values()) == pytest.approx(1.0)
    e = ensemble("PM-193", n=20_000, max_time=1, seed=11, agents=4, coordination=1.2, orders=2.0)
    seen = Counter(int(d) for d in e.scalars["excess_demand"])
    assert set(seen) <= set(exact)
    values = sorted(exact)
    observed = np.array([seen[v] for v in values], float)
    expected = np.array([exact[v] for v in values]) * observed.sum()
    assert expected.min() > 5
    assert stats.chisquare(observed, expected).pvalue > 1e-3
    # the price moves by the excess demand divided by the market depth
    r = simulate("PM-193", max_time=6, seed=2, agents=50, coordination=0.8, orders=20.0, market_depth=4.0)
    assert np.allclose(np.diff(r.series["price"]), r.series["excess demand"][1:] / 4.0)
    assert r.scalars["largest_move"] == pytest.approx(np.abs(r.series["excess demand"]).max() / 4.0)


def test_herding_cluster_statistics_of_the_appendices() -> None:
    """Appendix 3: the number of clusters is N (1 - c/2) + O(1) with variance N c / 2.
    Appendix 2: the cluster of a random agent has a size s with generating function
    exp(z + c (Phi - 1)), hence E[s] = 1/(1 - c) and E[s^3] = (1 + 2c)/(1 - c)^5.
    Tolerances are four standard errors (plus 2/N for the O(1) term)."""
    n, c = 20_000, 0.5
    e = ensemble("PM-193", n=4000, max_time=1, seed=3, agents=n, coordination=c, orders=20.0)
    nc = e.scalars["n_clusters"].astype(float)
    sem = nc.std(ddof=1) / math.sqrt(nc.size)
    assert abs(nc.mean() / n - (1.0 - c / 2.0)) < 4 * sem / n + 2.0 / n
    # the variance of a sample of size R has relative standard error sqrt(2 / R) (near-normal counts)
    assert nc.var(ddof=1) / n == pytest.approx(c / 2.0, rel=4 * math.sqrt(2.0 / nc.size))

    # c = 0.9 with a million agents: the third moment is carried by clusters of several hundred
    n, c = 1_000_000, 0.9
    rng = np.random.default_rng(5)
    first, third = [], []
    for _ in range(40):
        s = cluster_sizes(n, *random_pairs(n, c / n, rng)).astype(float)
        assert s.sum() == n
        first.append((s ** 2).sum() / n)
        third.append((s ** 4).sum() / n)
    theory = analytic.herding_moments(c, 1000.0)
    for values, want in ((first, theory["mean_cluster_of_an_agent"]), (third, (1 + 2 * c) / (1 - c) ** 5)):
        sem = np.std(values, ddof=1) / math.sqrt(len(values))
        assert abs(np.mean(values) - want) < 4 * sem, (np.mean(values), want, sem)
    # Eq. (15) with A(c) = 1/(1 - c/2) of Appendix 2: kurtosis 2.8 at c = 0.9, N_order = 1000
    assert theory["excess_kurtosis"] == pytest.approx(2.8)
    assert np.mean(third) / np.mean(first) ** 2 / 1000.0 == pytest.approx(2.8, rel=0.5)


@pytest.mark.slow
def test_herding_variance_and_kurtosis_of_eqs_13_and_15() -> None:
    """Eq. (13): var(D) = N_order (1 - c/2) mu_2(X) = N_order / (1 - c); Eq. (15):
    excess kurtosis (2c + 1) / (N_order (1 - c)^3).  c = 0.5, N_order = 20, N = 20 000
    (a = 0.0005, so the terms of relative order a that the source drops are below
    1 %), 40 000 periods.  Standard errors from 20 batches; tolerance four of them
    plus 1 %."""
    c, orders = 0.5, 20.0
    e = ensemble("PM-193", n=40_000, max_time=1, seed=1, agents=20_000, coordination=c, orders=orders)
    d = e.scalars["excess_demand"].astype(float)
    assert abs(d.mean()) < 4 * d.std() / math.sqrt(d.size)   # symmetric: no drift
    theory = analytic.herding_moments(c, orders)
    batches = np.array_split(d, 20)
    var = np.array([b.var() for b in batches])
    kur = np.array([stats.kurtosis(b) for b in batches])
    for values, want in ((var, theory["variance"]), (kur, theory["excess_kurtosis"])):
        sem = values.std(ddof=1) / math.sqrt(values.size)
        assert abs(values.mean() - want) < 4 * sem + 0.01 * want, (values.mean(), want, sem)
    assert theory["variance"] == pytest.approx(40.0) and theory["excess_kurtosis"] == pytest.approx(0.8)


# ---------------------------------------------------------------- PM-277
def _limited_size(g: nx.Graph, kept: nx.Graph, a: float, origins: int) -> float:
    """S_a written out with networkx: from every node of the largest cluster of
    ``kept`` (the one with the lowest-numbered node if several are largest), the
    number of nodes whose distance in ``kept`` is at most a times that in ``g``."""
    clusters = sorted(nx.connected_components(kept), key=lambda c: (-len(c), min(c)))
    assert len(clusters[0]) <= origins
    counts = []
    for i in clusters[0]:
        before = nx.single_source_shortest_path_length(g, i)
        after = nx.single_source_shortest_path_length(kept, i)
        counts.append(sum(1 for j, d in after.items() if d <= a * before[j] + 1e-9))
    return float(np.mean(counts))


@pytest.mark.parametrize("a", [1.0, 1.5, 2.0])
def test_limited_path_matches_exact_enumeration(a: float) -> None:
    """A ring of six nodes with two chords (8 links), p = 0.6: the exact mean of S_a
    over all 256 ways of keeping links, computed with networkx, against 6000 runs.
    Tolerance: four standard errors."""
    edges = [(i, (i + 1) % 6) for i in range(6)] + [(0, 3), (1, 4)]
    g = nx.Graph(edges)
    p, exact = 0.6, 0.0
    for kept in itertools.product((False, True), repeat=len(edges)):
        h = nx.Graph()
        h.add_nodes_from(range(6))
        h.add_edges_from(e for e, k in zip(edges, kept, strict=True) if k)
        exact += math.prod(p if k else 1 - p for k in kept) * _limited_size(g, h, a, 100)
    graph = StaticGraph.from_edges(6, [u for u, _ in edges], [v for _, v in edges])
    e = ensemble("PM-277", graph, n=6000, seed=4, occupation=p, length_factor=a)
    s = e.scalars["limited_size"]
    assert abs(s.mean() - exact) < 4 * s.std(ddof=1) / math.sqrt(s.size), (s.mean(), exact)


def test_limited_path_exact_special_cases() -> None:
    """Cases with a known answer.  On a tree every surviving path is the original
    one, so S_a is the size of the largest cluster for every a.  With nothing
    removed every node of a connected network is reached.  With a very large a the
    limit is void and S_a is the largest cluster.  On a ring with a = 1 a node
    still reaches exactly those nodes of its arc that lie on the shorter way round."""
    for tree in (barabasi_albert(400, 1, seed=1), path(60)):
        for seed in range(5):
            s = simulate("PM-277", tree, seed=seed, occupation=0.9, length_factor=1.0).scalars
            assert s["limited_size"] == s["giant_size"] and s["n_origins"] == min(100, s["giant_size"])
    g = erdos_renyi(500, 6.0, seed=2)
    whole = simulate("PM-277", g, occupation=1.0).scalars
    assert whole["limited_size"] == whole["giant_size"] and whole["n_bonds"] == g.n_edges
    for seed in range(5):
        s = simulate("PM-277", g, seed=seed, occupation=0.5, length_factor=1e6).scalars
        assert s["limited_size"] == s["giant_size"]
        tight = simulate("PM-277", g, seed=seed, occupation=0.5, length_factor=1.0).scalars
        assert tight["giant_size"] == s["giant_size"] and 1 <= tight["limited_size"] < s["giant_size"]
    # ring of 9 with one link removed is a path of 9; from each end 5 nodes keep their distance,
    # from the middle all 9: sum over the nine origins of the nodes within 4 steps along the path
    n = 9
    want = np.mean([sum(1 for j in range(n) if abs(i - j) <= n // 2) for i in range(n)])
    hits = 0
    for seed in range(200):
        r = simulate("PM-277", ring(n), seed=seed, occupation=0.85, length_factor=1.0)
        if r.scalars["n_bonds"] == n - 1:
            hits += 1
            assert r.scalars["limited_size"] == pytest.approx(want)
    assert hits > 20


def test_limited_path_threshold_formula_and_printed_example() -> None:
    """Eqs. (2) and (5) and the paper's closing example: for an Erdős–Rényi network
    of mean degree 3 and a = 1.5, removing q = 0.31 of the links breaks the network
    down, against q = 0.67 without a length limit."""
    assert 1.0 - analytic.limited_path_threshold(3.0, 1.5) == pytest.approx(0.31, abs=0.005)
    assert 1.0 - analytic.limited_path_threshold(3.0, 1e9) == pytest.approx(0.67, abs=0.005)
    assert analytic.limited_path_threshold(3.0, 1.0) == 1.0
    # delta = 1 exactly on the transition line, below 1 under it
    p = analytic.limited_path_threshold(3.0, 1.5)
    assert analytic.limited_path_exponent(3.0, p, 1.5) == pytest.approx(1.0)
    assert analytic.limited_path_exponent(3.0, 0.7, 1.0) == pytest.approx(0.675, abs=0.001)


def _sizes(p: float, a: float, sizes: list[int], runs: int) -> np.ndarray:
    return np.array([[simulate("PM-277", erdos_renyi(n, 3.0, seed=100 + s), seed=s, occupation=p,
                               length_factor=a).scalars["limited_size"] for s in range(runs)]
                     for n in sizes])


@pytest.mark.slow
@pytest.mark.parametrize("p", [0.7, 0.5])
def test_limited_path_exponent_of_eq_1(p: float) -> None:
    """Eq. (1) and Fig. 2(a): S_a ~ N^delta with delta = a (1 - |log p| / log<k>) on
    Erdős–Rényi networks of mean degree 3, here for a = 1 (delta = 0.675 at p = 0.7,
    the figure's case, and 0.369 at p = 0.5).  N = 1600 to 102 400, 12 networks per
    size, M = 100 origins as in the paper.  The slope's standard error comes from
    resampling the networks; tolerance four standard errors."""
    sizes = [1600, 6400, 25_600, 102_400]
    v = _sizes(p, 1.0, sizes, 12)
    x = np.log(sizes)
    slope = np.polyfit(x, np.log(v.mean(axis=1)), 1)[0]
    rng = np.random.default_rng(0)
    boot = [np.polyfit(x, np.log(v[:, rng.integers(12, size=12)].mean(axis=1)), 1)[0] for _ in range(400)]
    want = analytic.limited_path_exponent(3.0, p, 1.0)
    assert abs(slope - want) < 4 * np.std(boot), (slope, want, np.std(boot))


@pytest.mark.slow
def test_limited_path_two_phases() -> None:
    """Fig. 1(a): for a = 1.5 and mean degree 3 the transition is at p = 0.693.  Above
    it (p = 0.85) the share of nodes reached does not shrink when the network grows
    64-fold; below it (p = 0.55, still above ordinary percolation at 1/3) it shrinks
    to less than half.  (The theory's factor below the line is 64^(delta - 1) = 0.27.)"""
    sizes = [1600, 102_400]
    above = _sizes(0.85, 1.5, sizes, 8).mean(axis=1) / np.array(sizes)
    below = _sizes(0.55, 1.5, sizes, 8).mean(axis=1) / np.array(sizes)
    assert above[1] > 0.95 * above[0] and above[1] > 0.5
    assert below[1] < 0.5 * below[0]


# ---------------------------------------------------------------- PM-162
def _web(n: int, eaten_by: list[tuple[int, int]]) -> StaticGraph:
    """A food web from (resource, consumer) pairs."""
    return StaticGraph.from_edges(n, [u for u, _ in eaten_by], [v for _, v in eaten_by], directed=True)


def test_food_web_examples_described_in_the_paper() -> None:
    """Two examples from the Results.  Grassland web, least connected species first:
    a grass whose single herbivore also feeds on another grass goes without
    secondary extinctions; a grass with a specialist herbivore that has a specialist
    parasitoid, both attacked by a third wasp, takes all three with it.  Scotch Broom
    web: the single basal species is among the most connected, and when it is
    removed the whole web disappears; robustness is then at its minimum, 1/S."""
    # 0 grass A, 1 grass D, 2 another grass, 3 herbivore of A and grass 2, 4 specialist herbivore
    # of D, 5 its parasitoid, 6 wasp on 4 and 5, 7 feeds on grass 2 and on herbivore 3
    web = _web(8, [(0, 3), (2, 3), (1, 4), (4, 5), (4, 6), (5, 6), (2, 7), (3, 7)])
    seen = set()
    for seed in range(20):
        r = simulate("PM-162", web, order="least-connected", max_steps=2, seed=seed)
        at = r.node["lost_at"]
        assert sorted(np.flatnonzero(r.node["final_state"] == 1)) == [0, 1]   # the two one-link grasses
        assert sorted(np.flatnonzero(r.node["final_state"] == 2)) == [4, 5, 6]
        assert at[4] == at[5] == at[6] == at[1] and r.scalars["n_secondary"] == 3
        assert list(r.series["secondary loss"]) in ([0, 0, 3], [0, 3, 3])
        seen.add(int(at[0]))
    assert seen == {1, 2}   # ties are broken at random: either grass can go first

    # one plant, 9 herbivores on it, 5 predators each on two herbivores
    links = [(0, h) for h in range(1, 10)] + [(h, 10 + k) for k in range(5) for h in (1 + k, 2 + k)]
    broom = _web(15, links)
    r = simulate("PM-162", broom, order="most-connected")
    assert r.scalars["n_removed"] == 1 and r.scalars["n_secondary"] == 14
    assert r.scalars["robustness"] == pytest.approx(1 / 15)
    # with the basal species protected the run ends when only it is left
    r = simulate("PM-162", broom, order="most-connected-basal-protected")
    assert list(np.flatnonzero(r.node["final_state"] == 0)) == [0]
    assert r.scalars["n_removed"] + r.scalars["n_secondary"] == 14


def _replay(graph: StaticGraph, order: str, final: np.ndarray, lost_at: np.ndarray) -> None:
    """Check a finished run against the paper's procedure written with sets: every
    removed species met the criterion in the web left at that moment, and the
    secondary extinctions of every step are exactly the species left without prey."""
    n = graph.n_nodes
    prey = {v: set() for v in range(n)}
    eaters = {u: set() for u in range(n)}
    for u in range(n):
        for v in graph.indices[graph.indptr[u]:graph.indptr[u + 1]]:
            prey[int(v)].add(u)
            eaters[u].add(int(v))
    basal = {v for v in range(n) if not prey[v]}
    present = set(range(n))
    removed = sorted(np.flatnonzero(final == 1), key=lambda u: lost_at[u])
    assert [int(lost_at[u]) for u in removed] == list(range(1, len(removed) + 1))
    for step, u in enumerate(removed, start=1):
        u = int(u)
        assert u in present
        links = {x: len(prey[x] & present) + len(eaters[x] & present) for x in present}
        allowed = present - basal if order == "most-connected-basal-protected" else present
        assert u in allowed
        if order.startswith("most"):
            assert links[u] == max(links[x] for x in allowed)
        elif order == "least-connected":
            assert links[u] == min(links[x] for x in allowed)
        present.discard(u)
        gone: set[int] = set()
        while True:
            starving = {x for x in present if x not in basal and not prey[x] & present}
            if not starving:
                break
            gone |= starving
            present -= starving
        assert gone == {int(x) for x in np.flatnonzero((final == 2) & (lost_at == step))}
    allowed = present - basal if order == "most-connected-basal-protected" else present
    assert not allowed and present == {int(x) for x in np.flatnonzero(final == 0)}


@pytest.mark.parametrize("order", ["most-connected", "random", "most-connected-basal-protected",
                                   "least-connected"])
def test_food_web_matches_the_procedure_written_with_sets(order: str) -> None:
    """Random directed webs (60 species, about 3 links per species, both acyclic and
    with cycles): each run is replayed step by step by a separate routine.  Also the
    paper's bounds on robustness: at least 1/S, at most the loss level (0.50),
    rounded up to a whole species."""
    rng = np.random.default_rng(7)
    for seed in range(6):
        g = directed_random(60, 3.0, seed=seed)
        if seed % 2:   # make it acyclic: keep arrows from lower to higher number, plus basal species
            src = np.repeat(np.arange(60), np.diff(g.indptr))
            keep = src < g.indices
            g = StaticGraph.from_edges(60, src[keep], g.indices[keep], directed=True)
        r = simulate("PM-162", g, order=order, seed=int(rng.integers(1000)))
        _replay(g, order, r.node["final_state"], r.node["lost_at"])
        s = r.scalars
        assert s["n_removed"] + s["n_secondary"] + np.count_nonzero(r.node["final_state"] == 0) == 60
        if not math.isnan(s["robustness"]):
            assert 1 / 60 <= s["robustness"] <= 0.5


def test_food_web_random_removal_matches_exact_enumeration() -> None:
    """Random removal on a six-species web: removing present species uniformly at
    random is a uniformly random order of all species in which those already
    extinct are skipped.  The exact means of robustness and of the number of
    secondary extinctions over all 720 orders, against 6000 runs (four standard
    errors)."""
    links = [(0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5)]
    prey: dict[int, set[int]] = {v: set() for v in range(6)}
    for u, v in links:
        prey[v].add(u)
    robust, second = [], []
    for order in itertools.permutations(range(6)):
        present, removed, lost, at_level = set(range(6)), 0, 0, 0
        for u in order:
            if u not in present:
                continue
            present.discard(u)
            removed += 1
            while True:
                starving = {x for x in present if prey[x] and not prey[x] & present}
                if not starving:
                    break
                present -= starving
                lost += len(starving)
            if not at_level and removed + lost >= 3:
                at_level = removed
        robust.append(at_level / 6)
        second.append(lost)
    e = ensemble("PM-162", _web(6, links), n=6000, seed=9, order="random")
    for got, want in ((e.scalars["robustness"], np.mean(robust)), (e.scalars["n_secondary"], np.mean(second))):
        assert abs(got.mean() - want) < 4 * got.std(ddof=1) / math.sqrt(got.size), (got.mean(), want)


def test_food_web_fits_printed_with_fig_2() -> None:
    """The logarithmic fits of the Fig. 2 caption, as stored: at the mean connectance
    of the 16 webs (0.11) they give 0.29, 0.36 and 0.42."""
    assert analytic.food_web_robustness_fit(0.11) == pytest.approx(0.162 * math.log(0.11) + 0.651)
    assert analytic.food_web_robustness_fit(0.11, "most-connected-basal-protected") == pytest.approx(0.364, abs=1e-3)
    assert analytic.food_web_robustness_fit(0.11, "random") == pytest.approx(0.423, abs=1e-3)
    with pytest.raises(ValueError, match="fits"):
        analytic.food_web_robustness_fit(0.11, "least-connected")
