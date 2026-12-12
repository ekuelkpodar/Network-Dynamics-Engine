"""Verification of the Problems modules (``unde.problems``).

* influence maximization: Kempe, Kleinberg, Tardos, KDD 2003;
* acquaintance immunization: Cohen, Havlin, ben-Avraham, PRL 91, 247901 (2003);
* rumor centrality: Shah & Zaman, IEEE Trans. Inf. Theory 57, 5163 (2011).

All statistical tests use fixed seeds and are deterministic.  ``Z`` standard
errors is the tolerance for sample means (see ``conftest.py``).
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest
from conftest import Z
from scipy.stats import betabinom

import unde
from unde import analytic, problems
from unde.substrates.static import StaticGraph

# ---------------------------------------------------------------------------
# Influence maximization
# ---------------------------------------------------------------------------

# a directed graph on 9 nodes with 14 edges: two loosely joined clusters, a
# cycle, and nodes reachable by several routes
IM_N = 9
IM_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 6), (6, 4), (5, 7),
            (7, 8), (8, 5), (1, 7), (6, 2)]
IM_PROB = np.array([0.55, 0.35, 0.6, 0.45, 0.3, 0.25, 0.65, 0.5, 0.4, 0.7, 0.35, 0.3, 0.2, 0.45])
# influence weights for Linear Threshold: into every node they sum to at most 1
IM_WEIGHT = np.array([0.6, 0.3, 0.25, 0.7, 0.4, 0.35, 0.5, 0.8, 0.3, 0.45, 0.9, 0.25, 0.35, 0.3])


def _im_graph(weights: np.ndarray) -> StaticGraph:
    src, dst = zip(*IM_EDGES, strict=True)
    return StaticGraph.from_edges(IM_N, src, dst, weights, directed=True)


def _reach_masks(live: list[tuple[int, int]]) -> list[int]:
    """Bit mask of the nodes reachable from each node along the given edges."""
    out: list[list[int]] = [[] for _ in range(IM_N)]
    for a, b in live:
        out[a].append(b)
    masks = []
    for s in range(IM_N):
        seen = 1 << s
        stack = [s]
        while stack:
            for w in out[stack.pop()]:
                if not seen >> w & 1:
                    seen |= 1 << w
                    stack.append(w)
        masks.append(seen)
    return masks


def _live_edge_patterns(model: str) -> tuple[np.ndarray, np.ndarray]:
    """Every live-edge graph of the model with its exact probability.

    Independent Cascade: each edge live independently (Kempe et al., Claim 2.3).
    Linear Threshold: each node keeps at most one in-edge, edge (u, v) with
    probability b(u, v) (Claim 2.6).  Returns (probabilities, reach masks).
    """
    probs, masks = [], []
    if model == "ic":
        for pattern in itertools.product([0, 1], repeat=len(IM_EDGES)):
            pr = float(np.prod(np.where(pattern, IM_PROB, 1 - IM_PROB)))
            probs.append(pr)
            masks.append(_reach_masks([e for e, on in zip(IM_EDGES, pattern, strict=True) if on]))
    else:
        choices = []
        for v in range(IM_N):
            into = [i for i, (_a, b) in enumerate(IM_EDGES) if b == v]
            none = 1.0 - sum(IM_WEIGHT[i] for i in into)
            assert none >= -1e-12
            choices.append([(i, float(IM_WEIGHT[i])) for i in into] + [(-1, none)])
        for combo in itertools.product(*choices):
            probs.append(math.prod(pr for _i, pr in combo))
            masks.append(_reach_masks([IM_EDGES[i] for i, _pr in combo if i >= 0]))
    p = np.asarray(probs)
    assert abs(p.sum() - 1.0) < 1e-12
    return p, np.asarray(masks, np.int64)


def _exact_spread(probs: np.ndarray, masks: np.ndarray, seeds: tuple[int, ...]) -> float:
    union = np.bitwise_or.reduce(masks[:, list(seeds)], axis=1)
    return float(np.sum(probs * np.bitwise_count(union)))


def _im_setup(model: str) -> tuple[str, StaticGraph, dict[str, str]]:
    if model == "ic":
        return "Independent Cascade", _im_graph(IM_PROB), {"edge_probabilities": "edge-weights"}
    return "Linear Threshold", _im_graph(IM_WEIGHT), {"weights": "edge-weight"}


@pytest.mark.parametrize("model", ["ic", "lt"])
def test_spread_estimate_matches_exact_enumeration(model: str) -> None:
    """The sampled spread of a seed set equals the exact expected spread,
    obtained by enumerating every live-edge graph (2^14 for IC, 2592 for LT)
    with its probability, to within Z standard errors of the estimate.  All 9
    single seeds and 6 larger sets are checked on one sample of 40000."""
    name, g, params = _im_setup(model)
    probs, masks = _live_edge_patterns(model)
    sample = problems.SpreadSample(name, g, params, n_realisations=40_000, seed=11)
    sets = [(v,) for v in range(IM_N)] + [(0, 5), (2, 7), (1, 4, 8), (3, 6), (0, 4, 7), (8, 2)]
    for seeds in sets:
        est = sample.spread(seeds)
        exact = _exact_spread(probs, masks, seeds)
        assert abs(est.mean - exact) < Z * est.standard_error, (seeds, est, exact)
        assert 0 < est.standard_error < 0.02


@pytest.mark.parametrize("model", ["ic", "lt"])
def test_greedy_against_exhaustive_search(model: str) -> None:
    """Greedy selection against exhaustive search over all 84 three-node sets
    of a 9-node graph, with the exact expected spread of every set.

    1. On the sample itself the objective is monotone and submodular, so
       Theorem 2.1 of Kempe et al. holds without any sampling caveat: the
       greedy set's in-sample spread is at least (1 - 1/e) of the best
       in-sample spread of any three nodes (5000 realisations).
    2. With the exact spread (20000 realisations for the selection): the
       exact spread of the chosen set is at least (1 - 1/e) of the exact
       optimum (Sec. 2).  The measured ratios are 0.985 (IC, where greedy is
       not optimal: the best set is {0, 4, 8}) and 1.0 (LT).
    3. Every pick is the exact best next node up to sampling error: the exact
       spread after the pick is within Z paired standard errors (of the
       difference between the two candidate sets on the selection sample) of
       the exact spread after the best possible pick.  Exact equality with
       greedy on the exact spread cannot be demanded: for IC the third pick
       is a near-tie (exact spreads 6.1020 and 6.0936) that 20000
       realisations do not resolve.
    """
    name, g, params = _im_setup(model)
    probs, masks = _live_edge_patterns(model)
    k = 3
    bound = 1.0 - 1.0 / math.e
    all_sets = list(itertools.combinations(range(IM_N), k))

    small = problems.influence_maximization(name, g, k, params, n_realisations=5000, seed=3)
    sample = problems.SpreadSample(name, g, params, n_realisations=5000, seed=3)
    in_sample = {s: sample.spread(s).mean for s in all_sets}
    mine = in_sample[tuple(sorted(small.seeds))]
    assert mine == pytest.approx(small.selection_spread, rel=1e-12)
    assert mine >= bound * max(in_sample.values())

    res = problems.influence_maximization(name, g, k, params, n_realisations=20_000, seed=3)
    exact = {s: _exact_spread(probs, masks, s) for s in all_sets}
    ratio = exact[tuple(sorted(res.seeds))] / max(exact.values())
    assert bound <= ratio <= 1.0, ratio

    sample = problems.SpreadSample(name, g, params, n_realisations=20_000, seed=3)
    for i, v in enumerate(res.seeds):
        prefix = res.seeds[:i]
        options = {u: _exact_spread(probs, masks, (*prefix, u)) for u in range(IM_N)
                   if u not in prefix}
        best = max(options, key=lambda u: options[u])
        if best != v:
            diff = (sample.sizes((*prefix, best)) - sample.sizes((*prefix, v))).astype(float)
            se = float(diff.std(ddof=1) / math.sqrt(diff.size))
            assert options[best] - options[v] < Z * se, (i, v, best, options, se)
    # the independent-sample estimate reported with the result agrees with the exact value
    final = res.spread[-1]
    assert abs(final.mean - exact[tuple(sorted(res.seeds))]) < Z * final.standard_error


def test_spread_sample_agrees_with_library_models() -> None:
    """The live-edge sample and the library's round-by-round engine (E2) are two
    implementations of the same models: their mean cascade sizes for the same
    seed set agree within Z combined standard errors (5000 runs each, on a
    2000-node Barabasi-Albert graph, uniform p = 0.05 and inverse-in-degree
    weights)."""
    g = unde.graphs.barabasi_albert(2000, 3, seed=4)
    seeds = [0, 5, 17, 300, 1500]
    for name, params in [("Independent Cascade", {"p": 0.05}), ("Linear Threshold", {})]:
        est = problems.SpreadSample(name, g, params, n_realisations=5000, seed=1).spread(seeds)
        ens = unde.ensemble(name, g, params, n=5000, initial=seeds, seed=2)
        size = ens.scalars["cascade_size"]
        se = math.hypot(est.standard_error, size.std(ddof=1) / math.sqrt(size.size))
        assert abs(est.mean - size.mean()) < Z * se, (name, est, size.mean(), se)


def test_lazy_evaluation_returns_the_plain_greedy_seeds() -> None:
    """Lazy re-evaluation of marginal gains (not part of Kempe et al.) is used
    only as a speed-up: on every case below it returns exactly the seeds and
    marginal gains of the plain algorithm, which re-evaluates every candidate
    in every round.  The cases include graphs full of exact ties (a ring, a
    complete graph, a star) where only the tie rule decides."""
    cases = [
        ("Independent Cascade", unde.graphs.barabasi_albert(400, 2, seed=1), {"p": 0.1}, 12),
        ("Independent Cascade", unde.graphs.erdos_renyi(500, 3.0, seed=2), {"p": 0.3}, 10),
        ("Linear Threshold", unde.graphs.barabasi_albert(400, 2, seed=3), {}, 12),
        ("Linear Threshold", unde.graphs.watts_strogatz(300, 4, 0.1, seed=4), {}, 10),
        ("Independent Cascade", unde.graphs.ring(60), {"p": 0.5}, 8),
        ("Independent Cascade", unde.graphs.complete(12), {"p": 0.05}, 12),
        ("Linear Threshold", unde.graphs.star(30), {}, 5),
        ("Independent Cascade", unde.graphs.ring(40), {"p": 1.0}, 3),
    ]
    saved = 0
    for i, (name, g, params, k) in enumerate(cases):
        n_real = 50 if i % 2 else 400
        lazy = problems.influence_maximization(name, g, k, params, n_realisations=n_real, seed=i)
        plain = problems.influence_maximization(name, g, k, params, n_realisations=n_real,
                                                seed=i, lazy=False)
        assert lazy.seeds == plain.seeds, (name, g, n_real)
        assert lazy.marginal_gains == plain.marginal_gains
        assert lazy.spread == plain.spread
        assert len(set(lazy.seeds)) == k
        # marginal gains never increase from one pick to the next (submodularity)
        assert all(a >= b for a, b in itertools.pairwise(lazy.marginal_gains))
        assert lazy.n_gain_evaluations <= plain.n_gain_evaluations
        saved += plain.n_gain_evaluations - lazy.n_gain_evaluations
    assert saved > 0


def test_influence_result_is_reproducible() -> None:
    """Same seed, same answer; the seed prefix property (the first j seeds are
    the answer for budget j) holds because selection is sequential."""
    g = unde.graphs.barabasi_albert(300, 2, seed=5)
    a = problems.influence_maximization("Independent Cascade", g, 6, p=0.1, n_realisations=300, seed=9)
    b = problems.influence_maximization("Independent Cascade", g, 6, p=0.1, n_realisations=300, seed=9)
    c = problems.influence_maximization("Independent Cascade", g, 3, p=0.1, n_realisations=300, seed=9)
    assert a == b
    assert a.seeds[:3] == c.seeds
    assert a.expected_spread == a.spread[-1].mean and a.standard_error == a.spread[-1].standard_error
    with pytest.raises(ValueError, match="Independent Cascade and Linear Threshold only"):
        problems.influence_maximization("Watts Cascade", g, 2, n_realisations=10)
    with pytest.raises(ValueError):
        problems.influence_maximization("Independent Cascade", g, 0, n_realisations=10)


@pytest.mark.parametrize(("name", "params", "strict"), [
    ("Independent Cascade", {"p": 0.1}, True),
    ("Independent Cascade", {"p": 0.01}, False),
    ("Linear Threshold", {}, True),
])
def test_greedy_beats_degree_and_random_baselines(
    name: str, params: dict[str, float], strict: bool,
) -> None:
    """Kempe et al., Sec. 3 and Figs. 1, 3, 4: the greedy algorithm does better
    than choosing the highest-degree nodes, and random nodes do worst.  The
    settings are the paper's (uniform p of 10% and 1%; Linear Threshold with
    weights 1/in-degree) but the graph is not: the paper's co-authorship graph
    is not available here, so its percentages (18% over high degree for Linear
    Threshold) are not asserted.  The graph is a 1500-node scale-free
    configuration network, 20 seeds are chosen with 1000 realisations, and the
    three seed sets are compared on one fresh sample of 4000 realisations
    (common random numbers), so each difference has its own paired standard
    error.

    Asserted for p = 10% and for Linear Threshold: greedy exceeds the degree
    heuristic, and the degree heuristic exceeds random nodes, each by more
    than Z paired standard errors (measured: 87.2 against 85.9 against 39.7
    nodes, and 416.1 against 413.7 against 96.8).

    Not reproduced for p = 1%: on this graph cascades are so small that greedy
    and high degree are indistinguishable (24.93 against 24.94, paired
    standard error 0.017), unlike the paper's Fig. 3 on its much larger and
    denser graph.  There only "greedy is not worse than high degree beyond Z
    standard errors" and "high degree beats random" are asserted.
    """
    g = unde.graphs.power_law_configuration(1500, 2.8, k_min=2, seed=6)
    k = 20
    res = problems.influence_maximization(name, g, k, params, n_realisations=1000, seed=1)
    fresh = problems.SpreadSample(name, g, params, n_realisations=4000, seed=77)
    greedy = fresh.sizes(res.seeds)
    degree = fresh.sizes(problems.heuristic_seeds(g, k, "degree"))
    rand = fresh.sizes(problems.heuristic_seeds(g, k, "random", seed=3))

    def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        d = (a - b).astype(float)
        return float(d.mean()), float(d.std(ddof=1) / math.sqrt(d.size))

    gain, se = paired(greedy, degree)
    if strict:
        assert gain > Z * se, (greedy.mean(), degree.mean(), gain, se)
    else:
        assert gain > -Z * se, (greedy.mean(), degree.mean(), gain, se)
    gain, se = paired(degree, rand)
    assert gain > Z * se, (degree.mean(), rand.mean(), gain, se)


def test_heuristic_seeds() -> None:
    g = unde.graphs.star(10)
    assert problems.heuristic_seeds(g, 3, "degree") == (0, 1, 2)
    r = problems.heuristic_seeds(g, 4, "random", seed=1)
    assert len(set(r)) == 4 and r == problems.heuristic_seeds(g, 4, "random", seed=1)


# ---------------------------------------------------------------------------
# Acquaintance immunization
# ---------------------------------------------------------------------------

def _scale_free(n: int, gamma: float, k_min: int, seed: int) -> StaticGraph:
    """Configuration-model network with P(k) ~ k^-gamma for k >= k_min: random
    pairing of stubs, self-loops and repeated edges dropped.  (The library's
    ``power_law_configuration`` insists on a simple graph by rejection, which
    is too slow for gamma < 3 at this size.)  The tests use the degrees of the
    graph actually built, so the dropped edges do not matter."""
    rng = np.random.default_rng(seed)
    ks = np.arange(k_min, n)
    pk = ks.astype(float) ** -gamma
    deg = rng.choice(ks, size=n, p=pk / pk.sum())
    if deg.sum() % 2:
        deg[0] += 1
    stubs = np.repeat(np.arange(n), deg)
    rng.shuffle(stubs)
    return StaticGraph.from_edges(n, stubs[0::2], stubs[1::2])


def test_acquaintance_immunized_set_matches_direct_recount() -> None:
    """The immunized set is what the definition says: replaying the same random
    requests in plain Python and counting how often each node is named gives
    the same set, for one and for two required referrals."""
    g = unde.graphs.barabasi_albert(500, 2, seed=1)
    for referrals in (1, 2):
        res = problems.acquaintance_immunization(g, 0.8, referrals=referrals, seed=5)
        rng = np.random.Generator(np.random.PCG64(5))
        asked = rng.integers(0, 500, size=400)
        u = rng.random(400)
        named: dict[int, int] = {}
        for a, x in zip(asked, u, strict=True):
            nb = g.indices[g.indptr[a]:g.indptr[a + 1]]
            v = int(nb[int(x * nb.size)])
            assert v in set(nb.tolist())
            named[v] = named.get(v, 0) + 1
        expected = sorted(v for v, c in named.items() if c >= referrals)
        assert res.immunized.tolist() == expected
        assert res.n_requests == 400 and res.fraction == len(expected) / 500
        assert res.susceptible().sum() == 500 - len(expected)


def test_acquaintance_immunized_fraction() -> None:
    """Fraction of nodes immunized as a function of p.

    Exact, for the graph at hand: node i escapes one request with probability
    1 - sum over neighbours j of 1 / (N k_j), so the expected immunized
    fraction is the mean of 1 - (1 - sum_j 1/(N k_j))^(N p).  The mean over 200
    runs must agree with it within Z standard errors.

    Cohen et al., Eq. (8) (with Eq. 3) replaces this by 1 - sum_k P(k) nu_p^k,
    which assumes no degree correlations and large N.  On a 20000-node
    scale-free configuration network it must agree with the exact expectation
    to 0.003 (a tolerance for the approximation, not a sampling error; the
    measured differences are below 0.001).
    """
    g = _scale_free(20_000, 2.8, 2, seed=8)
    n = g.n_nodes
    deg = g.out_degree
    inv = np.zeros(n)
    np.add.at(inv, np.repeat(np.arange(n), deg), 1.0 / (n * deg[g.indices]))
    for p in (0.2, 0.7, 1.5):
        requests = round(p * n)
        exact = float(np.mean(1.0 - (1.0 - inv) ** requests))
        runs = np.array([problems.acquaintance_immunization(g, p, seed=s).fraction
                         for s in range(200)])
        se = runs.std(ddof=1) / math.sqrt(runs.size)
        assert abs(runs.mean() - exact) < Z * se, (p, runs.mean(), exact, se)
        assert abs(problems.acquaintance_immunized_fraction(g, p) - exact) < 0.003


IMMUNIZATION_CASES = {
    "scale-free 2.5, m=1": lambda: _scale_free(300_000, 2.5, 1, seed=3),
    "scale-free 2.5, m=2": lambda: _scale_free(300_000, 2.5, 2, seed=3),
    "scale-free 3.0, m=2": lambda: _scale_free(300_000, 3.0, 2, seed=3),
    "Erdos-Renyi z=4": lambda: unde.graphs.erdos_renyi(100_000, 4.0, seed=1),
}


@pytest.mark.parametrize("case", list(IMMUNIZATION_CASES))
def test_acquaintance_immunization_threshold(case: str) -> None:
    """The analytic critical point of Cohen et al. (Eqs. 7 and 8), evaluated
    with the degree distribution of the network at hand, against the
    percolation threshold measured on that network with the library's
    component kernel.

    For p / p_c = 0.5, 0.6, ..., 1.5 the network is immunized (3 runs each)
    and the two largest components of unprotected nodes are measured.  The
    transition is located by the peak of the second-largest component, the
    usual finite-size marker of a percolation threshold.  Asserted:

    * the peak lies at p / p_c in {0.9, 1.0, 1.1}: the measured threshold
      agrees with Eq. (7) to within one grid step (10%);
    * the largest component at 0.7 p_c is more than 20 times the one at
      1.3 p_c (it is a giant component below p_c and is gone above it);
    * the fraction immunized at p_c is f_c of Eq. (8) to within 0.003
      (three standard errors of a fraction of this many nodes, plus the
      approximation error measured in ``test_acquaintance_immunized_fraction``).
    """
    g = IMMUNIZATION_CASES[case]()
    n = g.n_nodes
    p_c, f_c = problems.acquaintance_immunization_threshold(g)
    assert p_c > 0
    ratios = np.round(np.arange(0.5, 1.51, 0.1), 1)
    first, second = [], []
    for x in ratios:
        tops = [problems.component_sizes(g, problems.acquaintance_immunization(g, x * p_c, seed=s))[:2]
                for s in range(3)]
        a, b = np.mean(tops, axis=0) / n
        first.append(a)
        second.append(b)
    peak = float(ratios[int(np.argmax(second))])
    assert peak in (0.9, 1.0, 1.1), (peak, second)
    assert first[2] > 20 * first[8], (first[2], first[8])
    at_pc = np.mean([problems.acquaintance_immunization(g, p_c, seed=s).fraction for s in range(3)])
    assert abs(at_pc - f_c) < 0.003, (at_pc, f_c)


def test_acquaintance_beats_random_immunization() -> None:
    """The paper's main claim (abstract, Fig. 1): on a scale-free network with
    2 < lambda < 3 random immunization needs nearly everyone, acquaintance
    immunization a small fraction.

    Network: lambda = 2.5, m = 1, 300000 nodes.  Analytic: f_c of Eq. (8) is
    below 0.2, while the random-immunization threshold 1 - <k>/(<k^2> - <k>)
    (the site-percolation threshold of Callaway et al. 2000, Eq. 12, used by
    the library's percolation models) is above 0.95.  Simulation: with a
    fraction 1.3 f_c immunized by acquaintance no giant component is left
    (largest component below 0.5% of the nodes); with the same fraction
    immunized at random (the library's Site percolation model with occupation
    1 - f, and ``random_immunization`` with the component kernel, which must
    agree with each other) the largest component is more than 20 times larger.
    """
    g = IMMUNIZATION_CASES["scale-free 2.5, m=1"]()
    n = g.n_nodes
    p_c, f_c = problems.acquaintance_immunization_threshold(g)
    f_random = 1.0 - analytic.bond_percolation_threshold(g)
    assert f_c < 0.2 and f_random > 0.95

    acq = problems.acquaintance_immunization(g, 1.3 * p_c, seed=1)
    f = acq.fraction
    assert f_c < f < 1.4 * f_c
    giant_acq = problems.component_sizes(g, acq)[0] / n
    rnd = problems.random_immunization(g, f, seed=1)
    assert rnd.immunized.size == round(f * n) and np.unique(rnd.immunized).size == rnd.immunized.size
    giant_rnd = problems.component_sizes(g, rnd)[0] / n
    site = unde.simulate("Site percolation", g, occupation=1.0 - f, seed=2)
    giant_site = site.scalars["giant_size"] / n
    assert giant_acq < 0.005, giant_acq
    assert giant_rnd > 20 * giant_acq, (giant_rnd, giant_acq)
    assert abs(giant_site - giant_rnd) < 0.1 * giant_rnd, (giant_site, giant_rnd)


def test_acquaintance_threshold_special_cases() -> None:
    """A network with no giant component needs no immunization (p_c = f_c = 0);
    a lower transmissibility lowers the threshold (Eq. 9 against Eq. 7)."""
    k = np.arange(1, 10_000, dtype=float)
    sub = k ** -4.5
    assert problems.acquaintance_immunization_threshold((k, sub / sub.sum())) == (0.0, 0.0)
    g = unde.graphs.erdos_renyi(20_000, 4.0, seed=2)
    full = problems.acquaintance_immunization_threshold(g)
    half = problems.acquaintance_immunization_threshold(g, transmissibility=0.5)
    assert 0 < half[0] < full[0] and 0 < half[1] < full[1]
    # at transmissibility exactly at the bond-percolation threshold nothing is needed
    q_c = analytic.bond_percolation_threshold(g)
    assert problems.acquaintance_immunization_threshold(g, transmissibility=0.999 * q_c) == (0.0, 0.0)


# ---------------------------------------------------------------------------
# Rumor centrality
# ---------------------------------------------------------------------------

def _random_tree(n: int, rng: np.random.Generator) -> StaticGraph:
    """Random recursive tree: node i attaches to a uniformly chosen earlier node."""
    parents = [int(rng.integers(i)) for i in range(1, n)]
    return StaticGraph.from_edges(n, np.arange(1, n), parents)


def _permitted_permutations(neigh: list[set[int]], source: int) -> int:
    """Brute force: orderings of all nodes that start at ``source`` and in which
    every later node has a neighbour earlier in the ordering."""
    n = len(neigh)
    others = [v for v in range(n) if v != source]
    count = 0
    for perm in itertools.permutations(others):
        seen = {source}
        for v in perm:
            if not neigh[v] & seen:
                break
            seen.add(v)
        else:
            count += 1
    return count


def test_rumor_centrality_paper_example() -> None:
    """Shah & Zaman, Sec. 3.1, Fig. 5: in the 5-node tree with edges 1-2, 1-3,
    2-4, 2-5 the rumor centrality of node 1 is 5!/(5*3) = 8, and the paper
    lists the 8 permitted permutations."""
    g = StaticGraph.from_edges(5, [0, 0, 1, 1], [1, 2, 3, 4])
    est = problems.rumor_centrality(g)
    assert est.is_tree
    assert round(float(est.centrality()[0])) == 8
    listed = {(1, 3, 2, 4, 5), (1, 2, 3, 4, 5), (1, 2, 4, 3, 5), (1, 2, 4, 5, 3),
              (1, 3, 2, 5, 4), (1, 2, 3, 5, 4), (1, 2, 5, 3, 4), (1, 2, 5, 4, 3)}
    neigh = {1: {2, 3}, 2: {1, 4, 5}, 3: {1}, 4: {2}, 5: {2}}
    for perm in listed:
        assert all(neigh[v] & set(perm[:i]) for i, v in enumerate(perm) if i)
    assert len(listed) == 8


def test_rumor_centrality_counts_permitted_permutations() -> None:
    """Definition 1 against Eq. (10): on 30 random trees of 2 to 8 nodes the
    value returned for every node equals the number of permitted permutations
    counted by brute force over all orderings."""
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = 2 + trial % 7
        g = _random_tree(n, rng)
        neigh = [set(g.indices[g.indptr[v]:g.indptr[v + 1]].tolist()) for v in range(n)]
        brute = [_permitted_permutations(neigh, v) for v in range(n)]
        est = problems.rumor_centrality(g)
        assert np.round(est.centrality()).astype(int).tolist() == brute
        assert np.allclose(est.log_centrality, np.log(brute), rtol=0, atol=1e-12)
        best = max(brute)
        assert est.centers.tolist() == [v for v in range(n) if brute[v] == best]
        assert est.source in est.centers


def test_rumor_centrality_on_larger_trees() -> None:
    """Trees of 60 to 200 nodes.  (a) Every value equals N! / prod_u T_u^v
    (Eq. 10) evaluated in exact integer arithmetic from subtree sizes found by
    networkx, independently of the message-passing code.  (b) Proposition 1:
    the rumor centers are exactly the nodes all of whose subtrees hold at most
    N/2 nodes, and there are at most two.  An even path and a two-star tree
    exercise exact ties."""
    rng = np.random.default_rng(2)
    trees = [_random_tree(int(n), rng) for n in rng.integers(60, 160, size=10)]
    trees.append(unde.graphs.path(200))  # two centers
    trees.append(StaticGraph.from_edges(8, [0, 0, 0, 0, 4, 4, 4], [1, 2, 3, 4, 5, 6, 7]))
    two_centers = 0
    for g in trees:
        n = g.n_nodes
        tree = nx.from_scipy_sparse_array(g.to_scipy())
        est = problems.rumor_centrality(g, seed=1)
        centers = []
        for v in range(n):
            # subtree sizes: children before parents
            sizes = dict.fromkeys(range(n), 1)
            for above, u in reversed(list(nx.bfs_edges(tree, v))):
                sizes[above] += sizes[u]
            exact = Fraction(math.factorial(n), math.prod(sizes.values()))
            assert exact.denominator == 1
            assert est.log_centrality[v] == pytest.approx(
                math.lgamma(n + 1) - sum(math.log(s) for s in sizes.values()), rel=1e-12)
            if all(2 * sizes[u] <= n for u in tree[v]):
                centers.append(v)
        assert est.centers.tolist() == centers
        assert 1 <= len(centers) <= 2
        two_centers += len(centers) == 2
    assert two_centers >= 2


def test_rumor_centrality_general_graph_uses_bfs_trees() -> None:
    """Eq. (24): on a graph that is not a tree, each node is scored by the
    number of permitted permutations of a breadth-first tree rooted at itself.
    Checked by brute-force counting on the breadth-first trees built by
    networkx (neighbours in index order, the rule documented in the function)
    for 20 random connected graphs of 5 to 8 nodes, with the rumor on a
    subset of a larger graph in half of the cases."""
    rng = np.random.default_rng(3)
    done = 0
    while done < 20:
        n = int(rng.integers(5, 9))
        extra = int(rng.integers(0, 4))
        total = n + extra
        m = int(rng.integers(n, 2 * n))
        src = rng.integers(0, total, size=m + 2 * extra)
        dst = rng.integers(0, total, size=m + 2 * extra)
        g = StaticGraph.from_edges(total, src, dst)
        infected = np.sort(rng.choice(total, size=n, replace=False))
        full = nx.Graph()
        full.add_nodes_from(range(total))
        for u in range(total):
            for w in sorted(g.indices[g.indptr[u]:g.indptr[u + 1]].tolist()):
                full.add_edge(u, w)
        sub = nx.Graph()
        sub.add_nodes_from(infected.tolist())
        for u in infected.tolist():
            for w in sorted(full[u]):
                if w in set(infected.tolist()):
                    sub.add_edge(u, w)
        if not nx.is_connected(sub) or sub.number_of_edges() == n - 1:
            continue
        done += 1
        est = problems.rumor_centrality(g, infected)
        assert not est.is_tree and est.nodes.tolist() == infected.tolist()
        brute = []
        for v in infected.tolist():
            tree = nx.bfs_tree(sub, v, sort_neighbors=sorted).to_undirected()
            index = {u: i for i, u in enumerate(infected.tolist())}
            neigh = [set() for _ in range(n)]
            for a, b in tree.edges:
                neigh[index[a]].add(index[b])
                neigh[index[b]].add(index[a])
            brute.append(_permitted_permutations(neigh, index[v]))
        assert np.round(est.centrality()).astype(int).tolist() == brute
        best = max(brute)
        assert est.centers.tolist() == [v for v, b in zip(infected.tolist(), brute, strict=True)
                                        if b == best]


def test_rumor_centrality_rejects_bad_input() -> None:
    g = unde.graphs.path(6)
    with pytest.raises(ValueError, match="not connected"):
        problems.rumor_centrality(g, [0, 1, 4])
    with pytest.raises(ValueError):
        problems.rumor_centrality(g, [])
    with pytest.raises(ValueError):
        problems.rumor_centrality(g, [7])
    # ties are broken at random but reproducibly
    picks = {problems.rumor_centrality(g, seed=s).source for s in range(40)}
    assert picks == {2, 3}
    assert problems.rumor_centrality(g, seed=5).source == problems.rumor_centrality(g, seed=5).source


def _grow_rumor_tree(d: int, n: int, rng: np.random.Generator) -> StaticGraph:
    """The rumor graph after n infections on an infinite d-regular tree, source
    = node 0.  By Shah & Zaman, Eq. (3), the next node to be infected is
    uniform over the uninfected neighbours of the infected set, i.e. over the
    free edges of the infected nodes: the source has d, every other node d - 1."""
    slots = [0] * d
    parents = []
    # before infection number `new` there are d + (new - 1)(d - 2) free edges
    picks = (rng.random(n - 1) * (d + np.arange(n - 1) * (d - 2))).astype(np.int64).tolist()
    for new, i in enumerate(picks, start=1):
        parents.append(slots[i])
        slots[i] = new
        slots.extend([new] * (d - 2))
    return StaticGraph.from_edges(n, np.arange(1, n), parents)


def _exact_detection_probability(d: int, n: int) -> float:
    """Exact probability that the source of an n-node rumor graph on a d-regular
    tree is its unique rumor center, for odd n (no ties), worked independently
    of the paper's proofs.  By Proposition 1 the source is the rumor center
    iff none of its d subtrees holds more than n/2 nodes.  The numbers of free
    edges of the d subtrees follow a Polya urn (start 1 each, d - 2 added to
    the subtree that grows), so the size of one subtree after n - 1 infections
    is beta-binomial(n - 1, 1/(d-2), (d-1)/(d-2)); for d = 2 it is binomial
    (n - 1, 1/2).  At most one subtree can exceed n/2."""
    assert n % 2 == 1
    half = (n - 1) // 2
    if d == 2:
        return math.comb(n - 1, half) / 2 ** (n - 1)
    a, b = 1.0 / (d - 2), (d - 1.0) / (d - 2)
    return float(1.0 - d * betabinom.sf(half, n - 1, a, b))


@pytest.mark.parametrize(("d", "n"), [(2, 101), (2, 401), (3, 101), (3, 401), (4, 401), (5, 401)])
def test_rumor_center_detection_on_regular_trees(d: int, n: int) -> None:
    """Shah & Zaman, Sec. 4 and Fig. 8, on regular trees, where the rumor
    center is the maximum-likelihood estimate.

    For each (d, n), 4000 rumor graphs of n nodes are grown and the rumor
    center is compared with the true source.  The detection frequency must
    equal the exact finite-n probability (see ``_exact_detection_probability``)
    within Z binomial standard errors.  That exact probability in turn carries
    the paper's statements:

    * Theorem 3: for d = 3 it tends to 1/4 (0.2574 at n = 101, 0.2519 at n = 401);
    * Theorem 1: for d = 2 it decays like n^(-1/2) (0.0796 at n = 101, 0.0399 at
      n = 401: a factor 0.50 for four times the nodes);
    * Theorem 2 and Fig. 8: for d > 2 it stays positive and below 1/2, and
      grows slowly with d (0.252, 0.275, 0.284 for d = 3, 4, 5 at n = 401).
    """
    rng = np.random.default_rng(100 * d + n)
    trials = 4000
    hits = 0
    for t in range(trials):
        est = problems.rumor_centrality(_grow_rumor_tree(d, n, rng), seed=t)
        assert est.centers.size == 1  # n is odd: no ties
        hits += est.source == 0
    exact = _exact_detection_probability(d, n)
    se = math.sqrt(exact * (1 - exact) / trials)
    assert abs(hits / trials - exact) < Z * se, (hits / trials, exact, se)


def test_exact_detection_probabilities_carry_the_papers_statements() -> None:
    """The limits quoted in ``test_rumor_center_detection_on_regular_trees``."""
    assert _exact_detection_probability(3, 401) == pytest.approx(0.2519, abs=5e-5)
    assert _exact_detection_probability(3, 100_001) == pytest.approx(0.25, abs=1e-5)
    line = [_exact_detection_probability(2, n) for n in (101, 401, 1601)]
    assert line[1] / line[0] == pytest.approx(0.5, abs=0.005)
    assert line[2] / line[1] == pytest.approx(0.5, abs=0.002)
    by_degree = [_exact_detection_probability(d, 100_001) for d in (3, 4, 5, 6)]
    assert all(0.25 <= a < b < 0.5 for a, b in itertools.pairwise(by_degree))
    assert np.all(np.diff(by_degree, 2) < 0)  # the increases get smaller (Fig. 8)


def test_rumor_center_on_library_si_runs() -> None:
    """End to end with the library's SI model (PM-001): 2000 runs from the root
    of a finite 3-regular tree of depth 12 (12286 nodes), each stopped after
    12 infections; the 13 infected nodes are passed to ``rumor_centrality``
    with the full tree as the underlying graph.

    Twelve infections cannot get past depth 12, and a leaf infected last has
    not yet influenced anything, so the rumor graph has exactly the law of
    the infinite regular tree: the detection frequency must equal the exact
    probability for d = 3, n = 13 (28/91 = 0.3077) within Z binomial standard
    errors.  That is 4 times the 1/13 of a uniform guess among the infected
    nodes.  (A first version of this test let 40 infections happen and assumed
    they would stay away from the leaves; they do not always, so it was
    changed to a setting where the boundary provably cannot matter.)
    """
    depth = 12
    src, dst = [], []
    level = [0]
    nxt = 1
    for lv in range(depth):
        new_level = []
        for u in level:
            for _ in range(3 if lv == 0 else 2):
                src.append(u)
                dst.append(nxt)
                new_level.append(nxt)
                nxt += 1
        level = new_level
    g = StaticGraph.from_edges(nxt, src, dst)
    assert g.n_nodes == 12286 and set(g.out_degree.tolist()) == {1, 3}
    trials, hits = 2000, 0
    for r in range(trials):
        run = unde.simulate("SI", g, beta=1.0, initial=[0], seed=7, realisation=r, max_steps=12)
        infected = np.flatnonzero(~np.isnan(run.node["first_activation_time"]))
        assert infected.size == 13
        est = problems.rumor_centrality(g, infected, seed=r)
        assert est.is_tree
        hits += est.source == 0
    exact = _exact_detection_probability(3, 13)
    assert exact == pytest.approx(28 / 91, abs=1e-12)
    se = math.sqrt(exact * (1 - exact) / trials)
    assert abs(hits / trials - exact) < Z * se, (hits / trials, exact, se)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def test_cli_influence_and_immunize() -> None:
    """The two commands run and print what the functions return."""
    from typer.testing import CliRunner

    from unde.cli import app

    runner = CliRunner()
    r = runner.invoke(app, ["influence", "Independent Cascade", "--graph", "barabasi_albert:n=300,m=2",
                            "--graph-seed", "1", "-k", "4", "-n", "200", "-p", "p=0.1", "--seed", "2"])
    assert r.exit_code == 0, r.output
    g = unde.graphs.barabasi_albert(300, 2, seed=1)
    res = problems.influence_maximization("Independent Cascade", g, 4, p=0.1, n_realisations=200, seed=2)
    assert "seeds, in the order chosen: " + ", ".join(map(str, res.seeds)) in r.output
    assert f"expected spread: {res.expected_spread:.5g} nodes" in r.output
    assert "highest-degree nodes" in r.output and "random nodes" in r.output

    r = runner.invoke(app, ["immunize", "--graph", "barabasi_albert:n=2000,m=2", "--graph-seed", "1",
                            "-p", "0.5", "--seed", "3"])
    assert r.exit_code == 0, r.output
    g = unde.graphs.barabasi_albert(2000, 2, seed=1)
    acq = problems.acquaintance_immunization(g, 0.5, seed=3)
    assert f"{acq.immunized.size:,} of 2,000 nodes immunized" in r.output
    assert "acquaintance immunization" in r.output and "analytic threshold" in r.output
