"""Verification of three models:

* PM-057 selection on graphs, against Lieberman, Hauert and Nowak (2005);
* PM-274 indirect reciprocity by image scoring, against Nowak and Sigmund (1998);
* PM-054 the grammar-learning (replicator-mutator) equation, against Nowak,
  Komarova and Niyogi (2001).
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.integrate import solve_ivp
from scipy.stats import chi2

from unde import analytic, ensemble, models, simulate
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph, StaticGraph, barabasi_albert, complete, lattice, ring, star

Floats = NDArray[np.float64]


def _dense(graph: StaticGraph) -> Floats:
    w = np.zeros((graph.n_nodes, graph.n_nodes))
    rows = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    w[rows, graph.indices] = 1.0 if graph.weights is None else graph.weights
    return w


def _from_dense(w: Floats) -> StaticGraph:
    src, dst = np.nonzero(w)
    return StaticGraph.from_edges(w.shape[0], src, dst, w[src, dst], directed=True)


def _fixed_share(graph: StaticGraph, runs: int, seed: int, **params: Any) -> tuple[float, float]:
    """Share of runs in which the mutant took over, and four standard errors of it."""
    out = ensemble("PM-057", graph, params=params, n=runs, seed=seed)
    assert np.all(out.scalars["fixed"] + out.scalars["extinct"] == 1)
    share = float(out.scalars["fixed"].mean())
    return share, 4.0 * math.sqrt(max(share * (1.0 - share), 1e-4) / runs)


# ================================================================= PM-057
def test_selection_matches_the_exact_chain_on_small_graphs() -> None:
    """Exact small cases, by own calculation: the chain over all 2^N
    arrangements of mutants (the source's supplementary notes give its
    transition probabilities) solved for the probability of ending with
    mutants everywhere.  The simulation's share of runs that end so, over
    40,000 runs, lies within four standard errors of it, for a random
    weighted directed graph of 7 nodes and for a star of 6, with either way
    of choosing the parent."""
    rng = np.random.default_rng(3)
    w = rng.random((7, 7)) * (rng.random((7, 7)) < 0.5)
    np.fill_diagonal(w, 0.0)
    assert analytic.graph_root_count(w) == 1
    for graph, matrix, r in ((_from_dense(w), w, 2.0), (star(6), _dense(star(6)), 1.5),
                             (_from_dense(w), w, 0.7)):
        for update in ("vertex", "edge"):
            exact = analytic.graph_fixation_probability(matrix, r, update)
            share, margin = _fixed_share(graph, 40_000, 11, r=r, update=update)
            assert abs(share - exact) < margin, (r, update, share, exact)
    # the two ways of choosing differ on this graph, and the chain tells them apart
    assert abs(analytic.graph_fixation_probability(w, 2.0, "vertex")
               - analytic.graph_fixation_probability(w, 2.0, "edge")) > 0.02


def test_circulations_fix_like_the_well_mixed_population() -> None:
    """Source, Eq. (1) and the isothermal and circulation theorems: a graph
    has the fixation probability (1 - 1/r)/(1 - 1/r^N) of the Moran process
    if and only if every vertex has the same weight coming in as going out.

    Exact chain against the closed form, to 1e-10: complete graph, cycle,
    square lattice with wrapped edges, directed cycle (Fig. 2c, 2d, 2a), a
    random doubly stochastic weighted graph, and, with links chosen instead
    of individuals, a star (an undirected graph is then a circulation).  A
    star with individuals chosen is not isothermal and differs.  Simulation:
    30,000 runs on a directed cycle of 30 within four standard errors."""
    def cycle(n: int) -> Floats:
        w = np.zeros((n, n))
        w[np.arange(n), (np.arange(n) + 1) % n] = 1.0
        return w

    rng = np.random.default_rng(5)
    doubly = np.zeros((7, 7))
    for share in rng.dirichlet(np.ones(4)):
        order = rng.permutation(7)
        while np.any(order == np.arange(7)):
            order = rng.permutation(7)
        doubly[np.arange(7), order] += share
    assert np.allclose(doubly.sum(axis=0), 1.0) and np.allclose(doubly.sum(axis=1), 1.0)
    cases = [(_dense(complete(6)), "vertex"), (_dense(ring(8)), "vertex"), (cycle(7), "vertex"),
             (_dense(lattice((3, 3))), "vertex"), (doubly, "vertex"), (doubly, "edge"),
             (_dense(star(7)), "edge")]
    for w, update in cases:
        n = w.shape[0]
        heat = analytic.graph_temperatures(w, update)
        # as much weight comes in as goes out (rows scaled to 1 when individuals are chosen)
        assert np.allclose(heat, w.sum(axis=1) if update == "edge" else 1.0)
        for r in (0.5, 1.0, 1.1, 3.0):
            assert analytic.graph_fixation_probability(w, r, update) == pytest.approx(
                analytic.moran_fixation_probability(r, n), abs=1e-10)
    hub = _dense(star(7))
    assert not np.allclose(analytic.graph_temperatures(hub), 1.0)
    assert analytic.graph_fixation_probability(hub, 3.0) > analytic.moran_fixation_probability(3.0, 7) + 0.02
    # Definition 1 of the supplementary notes: from P mutants, (1 - r^-P)/(1 - r^-N)
    assert analytic.moran_fixation_probability(2.0, 10, 3) == pytest.approx((1 - 2.0 ** -3) / (1 - 2.0 ** -10))

    share, margin = _fixed_share(_from_dense(cycle(30)), 30_000, 2, r=1.3)
    assert abs(share - analytic.moran_fixation_probability(1.3, 30)) < margin


def test_rooted_graphs_suppress_selection() -> None:
    """Source: 'an evolutionary graph has fixation probability 1/N for all r
    if and only if it is one-rooted', and 'if a graph has more than one root,
    then the probability of fixation is always zero'.

    Exact chain: a directed line (Fig. 2g) and a 'burst' (Fig. 2f) give 1/N
    for r from 0.2 to 20; two roots feeding one vertex give 0.  Simulation: a
    directed line of 20 gives 1/20 within four standard errors for r = 5, and
    a mutant placed on one of two roots is still there, without having taken
    over, when the run stops at its step limit."""
    def line(n: int) -> Floats:
        w = np.zeros((n, n))
        w[np.arange(n - 1), np.arange(1, n)] = 1.0
        return w

    burst = np.zeros((8, 8))
    burst[0, 1:] = 1.0
    for w in (line(9), burst):
        assert analytic.graph_root_count(w) == 1
        for r in (0.2, 1.0, 1.1, 20.0):
            assert analytic.graph_fixation_probability(w, r) == pytest.approx(1.0 / w.shape[0], abs=1e-12)
        # only the root's own mutant wins
        assert np.allclose(analytic.graph_fixation_probability(w, 3.0, per_vertex=True),
                           np.eye(w.shape[0])[0])
    two_roots = np.zeros((4, 4))
    two_roots[0, 2] = two_roots[1, 2] = two_roots[2, 3] = 1.0
    assert analytic.graph_root_count(two_roots) == 2
    assert analytic.graph_fixation_probability(two_roots, 5.0) == 0.0

    share, margin = _fixed_share(_from_dense(line(20)), 20_000, 4, r=5.0)
    assert abs(share - 1.0 / 20.0) < margin
    stuck = simulate("PM-057", _from_dense(two_roots), r=5.0, seed=1, max_steps=200,
                     initial={"mode": "nodes", "nodes": [0]})
    assert stuck.stop_reason == "step-limit"
    assert stuck.scalars["fixed"] == 0 and stuck.scalars["extinct"] == 0
    assert stuck.node["final_state"][0] == 1 and stuck.node["final_state"][1] == 0


def test_star_amplifies_selection_as_in_fig_4a() -> None:
    """Source, main text and Fig. 4a: on the star the fixation probability
    for large N is (1 - 1/r^2)/(1 - 1/r^(2N)), 'any selective difference r is
    amplified to r^2'; Fig. 4a shows simulated values for r = 1.1 at
    N = 10, 100, 1000 and 10,000.

    The exact chain over (centre, number of mutant leaves) agrees with the
    chain over all arrangements for 8 vertices; gives the values read off
    Fig. 4a (0.182, 0.171, 0.1735, 0.1737, read to about 0.002); and tends
    to the source's formula (within 1e-4 at N = 10,000, and for a
    disadvantageous mutant).  The simulation on a star of 100 agrees with the
    exact value within four standard errors (20,000 runs)."""
    for r in (0.8, 1.1, 2.5):
        assert analytic.star_fixation_probability(r, 8) == pytest.approx(
            analytic.graph_fixation_probability(_dense(star(8)), r), abs=1e-12)
    for n, read in ((10, 0.182), (100, 0.171), (1000, 0.1735), (10_000, 0.1737)):
        assert abs(analytic.star_fixation_probability(1.1, n) - read) < 0.002
    limit = (1 - 1.1 ** -2) / (1 - 1.1 ** -20_000)
    assert analytic.amplified_fixation_probability(1.1, 10_000, 2.0) == pytest.approx(limit)
    assert abs(analytic.star_fixation_probability(1.1, 10_000) - limit) < 1e-4
    # a disadvantageous mutant is inhibited: below the well-mixed value
    assert analytic.star_fixation_probability(0.9, 50) < analytic.moran_fixation_probability(0.9, 50)
    assert analytic.amplification_factor(analytic.star_fixation_probability(1.1, 10_000), 1.1,
                                         10_000) == pytest.approx(2.0, abs=0.01)

    share, margin = _fixed_share(star(100), 20_000, 6, r=1.1)
    assert abs(share - analytic.star_fixation_probability(1.1, 100)) < margin


def test_scale_free_graphs_amplify_mild_advantages() -> None:
    """Source, main text and Fig. 4b: scale-free networks 'are potent
    selection amplifiers for mildly advantageous mutants (r close to 1), and
    relax to rho_1 for very advantageous mutants'; more links per new vertex
    give less amplification.

    Preferential-attachment graphs of 100 vertices, three graphs for each
    case, 4000 runs each (the amplification factor K then has a sampling
    error of about 0.04 at r = 1.25 and 0.03 at r = 10).  Measured means over
    six graphs: K = 1.36 for m = 1 and 1.11 for m = 3 at r = 1.25, 1.04 for
    m = 1 at r = 10.  Asserted: K > 1.2 for m = 1 at r = 1.25, above the
    value for m = 3 and above the value at r = 10, which is below 1.12.  The
    curves of Fig. 4b themselves are not reproduced (the figure's m = 1 curve
    starts at about 1.7) and are not asserted: the source does not say how
    its graphs were built."""
    def factor(m: int, r: float) -> float:
        ks = []
        for seed in range(3):
            out = ensemble("PM-057", barabasi_albert(100, m, seed=seed), params={"r": r}, n=4000,
                           seed=seed)
            ks.append(analytic.amplification_factor(float(out.scalars["fixed"].mean()), r, 100))
        return float(np.mean(ks))

    mild_tree, mild_dense, strong_tree = factor(1, 1.25), factor(3, 1.25), factor(1, 10.0)
    assert mild_tree > 1.2
    assert mild_tree > mild_dense + 0.1
    assert strong_tree < 1.12 < mild_tree


# ================================================================= PM-274
def _image_engine(params: dict[str, Any]) -> tuple[Any, Any]:
    spec = models.get("PM-274")
    engine: Any = engine_for(spec.engine, spec.rule)
    return engine, engine.compile(spec, NoGraph(), spec.resolve_params(params))


def _exact_next_generation(k: list[int], m: int, limit: int, b: float, c: float, base: float,
                           both: bool, p_look: float | None) -> dict[tuple[int, ...], float]:
    """Exact distribution of the next generation's strategies (sorted tuple)
    of a population with strategies ``k``: every sequence of ``m`` ordered
    pairs, and with onlookers every pattern of who looked on, is followed."""
    n = len(k)
    pairs = [(d, r) for d in range(n) for r in range(n) if d != r]
    out: dict[tuple[int, ...], float] = {}

    def clamp(v: int) -> int:
        return max(-limit, min(limit, v))

    def finish(payoff: list[float], weight: float) -> None:
        total = sum(payoff)
        chance = [x / total for x in payoff] if total > 0 else [1.0 / n] * n
        for parents in itertools.product(range(n), repeat=n):
            p = weight * math.prod(chance[i] for i in parents)
            if p > 0.0:
                key = tuple(sorted(k[i] for i in parents))
                out[key] = out.get(key, 0.0) + p

    def play(step: int, record: list[list[int]], payoff: list[float], weight: float) -> None:
        # record[i][j]: the score of i in the eyes of j (all columns equal when scores are public)
        if step == m:
            finish(payoff, weight)
            return
        for donor, other in pairs:
            gives = k[donor] <= record[other][donor]
            new_pay = list(payoff)
            if gives:
                new_pay[donor] -= c
                new_pay[other] += b
            new_pay[donor] += base
            if both:
                new_pay[other] += base
            move = 1 if gives else -1
            rest = [j for j in range(n) if j not in (donor, other)]
            if p_look is None:
                looks: list[tuple[tuple[int, ...], float]] = [(tuple(range(n)), 1.0)]
            else:
                looks = []
                for mask in itertools.product((0, 1), repeat=len(rest)):
                    seen = tuple(j for j, bit in zip(rest, mask, strict=True) if bit)
                    looks.append(((other, *seen), math.prod(p_look if bit else 1 - p_look for bit in mask)))
            for watchers, chance in looks:
                new_record = [row[:] for row in record]
                for j in watchers:
                    new_record[donor][j] = clamp(new_record[donor][j] + move)
                play(step + 1, new_record, new_pay, weight * chance / len(pairs))

    play(0, [[0] * n for _ in range(n)], [0.0] * n, 1.0)
    return out


@pytest.mark.parametrize(("to", "information"), [("both", "public"), ("donor", "public"),
                                                 ("both", "onlookers")])
def test_image_generation_matches_exact_enumeration(to: str, information: str) -> None:
    """Exact small case, by own calculation.  Three agents with strategies
    k = (0, 1, -1), scores limited to -1..1, three interactions, no mutation:
    every sequence of donor-recipient pairs (and, with onlookers, every
    pattern of who looked on, each other agent with probability 0.4) is
    enumerated, with the payoffs it gives and the chance of every make-up of
    the next generation.  The make-ups of 30,000 simulated generations are
    compared with it by a chi-squared test at the 0.1% level, for both ways
    of adding the baseline and for both kinds of information."""
    k = [0, 1, -1]
    params = {"n": 3, "m": 3, "score_limit": 1, "mutation": 0.0, "b": 1.0, "c": 0.3,
              "baseline": 0.3, "baseline_to": to, "information": information, "observers": 0.4}
    exact = _exact_next_generation(k, 3, 1, 1.0, 0.3, 0.3, to == "both",
                                   0.4 if information == "onlookers" else None)
    assert sum(exact.values()) == pytest.approx(1.0)
    engine, compiled = _image_engine(params)
    runs = 30_000
    seen: dict[tuple[int, ...], int] = {}
    for seed in range(runs):
        state = engine.initialise(compiled, InitSpec(), seed)
        state.data["k"][:] = k
        assert engine.advance(state, StopSpec(max_steps=1)) in ("step-limit", "absorbed")
        key = tuple(sorted(int(v) for v in state.data["k"]))
        seen[key] = seen.get(key, 0) + 1
    assert set(seen) <= set(exact)
    keys = sorted(exact)
    expected = np.array([exact[key] * runs for key in keys])
    assert expected.min() > 5.0
    observed = np.array([seen.get(key, 0) for key in keys])
    statistic = float(((observed - expected) ** 2 / expected).sum())
    assert statistic < chi2.ppf(0.999, len(keys) - 1), (statistic, dict(zip(keys, observed, strict=True)))


def test_image_first_generation_payoffs_and_fixation() -> None:
    """Source, Fig. 1 and its caption.  (1) With everybody helping everybody
    a player's payoff per generation is (m/n)(b - c) plus the baseline for
    each interaction it is in: 1.375 for n = 100, m = 125, b = 1, c = 0.1
    with 0.1 added to both players (exact, by own calculation), and the
    helping rate is 1.  (2) Without mutation 'eventually all players will
    adopt the same strategy', and 'cooperation is more likely to win the
    greater the number m of interactions per generation': of 200 populations
    each, the share ending on a strategy k <= 0 is higher with m = 125 than
    with m = 25, by more than four standard errors of the difference."""
    engine, compiled = _image_engine({"m": 125, "mutation": 0.0})
    state = engine.initialise(compiled, InitSpec(), 3)
    state.data["k"][:50], state.data["k"][50:] = -5, -4  # both help whatever the score
    engine._step(state, StopSpec())
    assert state.data["last_rate"] == 1.0
    assert state.data["last_payoff"] == pytest.approx(1.25 * 0.9 + 2.5 * 0.1)

    def cooperative(m: int) -> float:
        out = ensemble("PM-274", params={"m": m, "mutation": 0.0}, n=200, seed=m)
        assert np.all(out.stop_reasons == "absorbed") and np.all(out.scalars["strategies_present"] == 1)
        return float(np.mean(out.scalars["final_cooperative_share"]))

    few, many = cooperative(25), cooperative(125)
    sigma = math.sqrt(few * (1 - few) / 200 + many * (1 - many) / 200)
    assert many - few > 4.0 * sigma, (few, many)


def test_image_two_score_model_and_universal_constant() -> None:
    """Source, Methods.  (1) The difference equations for discriminators and
    defectors with scores 0 and 1 are iterated here round by round and the
    payoffs summed with weights w^(k-1): the result equals the source's
    closed form for 2(D_i - D_e), for three parameter sets.  (2) The
    condition for discriminators to resist defectors, more than
    (bq + c)/(bq - c) rounds on average and q > c/b, is where that closed
    form changes sign at x = 1 ('about 1.2 rounds' for b = 1, c = 0.1,
    q = 1).  (3) 'A universal constant of nature': with everybody using
    k = 0, the largest share that can start below score 0 with cooperation
    still winning is 0.7380294688360...; reproduced to 12 digits with that
    share at -1 and the others at score 200 (the source does not state the
    starting scores; with the others at 0 the number is 1/2)."""
    def summed(x: float, q: float, b: float, c: float, w: float, rounds: int = 600) -> float:
        y = 1.0 - x
        x0, x1, y0, y1 = 0.0, x, 0.0, y  # everybody starts with score 1
        total = 0.0
        for k in range(rounds):
            phi = x1 + y1
            give = 1.0 - q + q * phi
            p_x0, p_x1 = (-c * give + b * x * (1 - q)) / 2, (-c * give + b * x) / 2
            p_y0, p_y1 = b * x * (1 - q) / 2, b * x / 2
            total += w ** k * ((x0 * p_x0 + x1 * p_x1) / x - (y0 * p_y0 + y1 * p_y1) / y)
            x0, x1, y0, y1 = ((x0 + x * (1 - phi) * q) / 2, (x1 + x * give) / 2, (y0 + y) / 2, y1 / 2)
        return total

    for x, q, b, c, w in ((0.3, 0.7, 1.0, 0.1, 0.8), (0.9, 1.0, 1.0, 0.1, 0.5), (0.5, 0.4, 2.0, 0.5, 0.9)):
        assert analytic.image_discriminator_advantage(x, q, w, b, c) == pytest.approx(
            summed(x, q, b, c, w), abs=1e-12)
    for b, c, q in ((1.0, 0.1, 1.0), (1.0, 0.1, 0.5), (3.0, 1.0, 0.8)):
        rounds = analytic.image_minimum_rounds(b, c, q)
        for factor, sign in ((0.98, -1.0), (1.02, 1.0)):
            w = 1.0 - 1.0 / (rounds * factor)
            assert sign * analytic.image_discriminator_advantage(1.0, q, w, b, c) > 0.0
    assert analytic.image_minimum_rounds(1.0, 0.1, 1.0) == pytest.approx(1.1 / 0.9)
    assert analytic.image_minimum_rounds(1.0, 0.1, 0.1) == math.inf  # q = c/b is not enough
    assert analytic.image_score_cooperation_limit() == pytest.approx(0.7380294688360, abs=1e-12)
    assert analytic.image_score_cooperation_limit(high=0) == pytest.approx(0.5, abs=1e-12)
    # one round by hand: half at -1, half at 0; phi = 1/2
    assert np.allclose(analytic.image_score_round([0.5, 0.5], -1), [0.125, 0.375, 0.375, 0.125])


def test_image_long_run_strategies_as_in_fig_2c() -> None:
    """Source, Fig. 2c (n = 100, m = 300, mutation 0.001, 10^7 generations):
    the strategies used over time.  Read off the figure: k = -5..0 about
    0.025, 0.035, 0.075, 0.16, 0.175, 0.215 (together 0.69), k = 1, 2, 3
    almost absent, k = 4, 5, 6 about 0.065, 0.105, 0.115.

    Six runs of 500,000 generations.  Asserted, with the measured spread
    between such runs in the comments below: the cooperative share, the
    absence of k = 1..3, and the order of the bars at both ends."""
    shares = []
    for seed in range(6):
        run = simulate("PM-274", seed=100 + seed, max_steps=500_000)
        shares.append(run.events["strategy_time_share"])
        assert list(run.events["strategy"]) == list(range(-5, 7))
    mean = np.mean(shares, axis=0)
    cooperative = float(mean[:6].sum())
    sigma = float(np.std([s[:6].sum() for s in shares], ddof=1) / math.sqrt(6))
    # published 0.69 (read to about 0.02); the mean of six runs has a standard error of about 0.02
    assert abs(cooperative - 0.69) < 0.02 + 4.0 * sigma, (cooperative, sigma)
    assert sigma < 0.04
    assert mean[6:9].sum() < 0.05                      # k = 1, 2, 3 hardly occur
    assert mean[0] < mean[1] < mean[2] < mean[3]       # k = -5 < -4 < -3 < -2
    assert mean[9] < mean[10] and mean[9] < mean[11]   # k = 4 is the rarest of the defecting three
    assert mean[3:6].min() > mean[:3].max()            # k = -2, -1, 0 are the common cooperative ones


def test_image_onlookers_and_group_size_as_in_fig_3() -> None:
    """Source, Fig. 3 (onlookers: 10 per interaction on average, m = 10 n,
    10^7 generations): 'the time averages of the frequency of cooperative
    strategies (defined by k <= 0) are 90%, 47% and 18% for, respectively,
    n = 20, 50 and 100'.

    n = 20: four runs of 150,000 generations; n = 50: four runs of 60,000.
    Each mean within 4 standard errors (from the spread of the runs) plus one
    point of the published value, and cooperation rarer in the larger
    group.  (Longer trial runs gave 92.7% and 45.8%; n = 100 is in the
    catalogue entry and is not run here: it takes minutes.)"""
    def average(n: int, generations: int) -> tuple[float, float]:
        values = [simulate("PM-274", params={"n": n, "m": 10 * n, "information": "onlookers"},
                           seed=40 + s, max_steps=generations).scalars["cooperative_share"]
                  for s in range(4)]
        return float(np.mean(values)), float(np.std(values, ddof=1) / 2.0)

    small, small_error = average(20, 150_000)
    medium, medium_error = average(50, 60_000)
    assert abs(small - 0.90) < 0.01 + 4.0 * small_error, (small, small_error)
    assert abs(medium - 0.47) < 0.01 + 4.0 * medium_error, (medium, medium_error)
    assert small_error < 0.03 and medium_error < 0.06
    assert small > medium + 0.2


# ================================================================= PM-054
def _slow_rate(x: Floats, a: Floats, q: Floats) -> Floats:
    """Eq. 1 written out with loops."""
    n = x.size
    f = [sum(x[j] * 0.5 * (a[i, j] + a[j, i]) for j in range(n)) for i in range(n)]
    phi = sum(x[i] * f[i] for i in range(n))
    return np.array([sum(x[j] * f[j] * q[j, i] for j in range(n)) - phi * x[i] for i in range(n)])


def test_grammar_equation_matches_independent_integration() -> None:
    """Independent calculation: Eq. (1) written out with loops and integrated
    with SciPy's LSODA, for 6 grammars with random a_ij and the memoryless
    learner with 12 sentences, from random shares.  The engine's shares at
    t = 40 agree to 1e-7, the shares add up to 1, and the recorded coherence
    is sum_i x_i f_i."""
    rng = np.random.default_rng(8)
    a = rng.random((6, 6))
    np.fill_diagonal(a, 1.0)
    x0 = rng.dirichlet(np.ones(6))
    q = analytic.memoryless_learning_matrix(a, 12)
    assert np.allclose(q.sum(axis=1), 1.0)
    assert np.allclose(analytic.grammar_learning_rate(x0, a, q), _slow_rate(x0, a, q), atol=1e-14)
    reference = solve_ivp(lambda t, x: _slow_rate(x, a, q), (0.0, 40.0), x0, method="LSODA",
                          rtol=1e-11, atol=1e-13).y[:, -1]
    run = simulate("PM-054", params={"n": 6, "a": a.ravel().tolist(), "learning": "memoryless", "b": 12},
                   initial={"mode": "values", "values": x0.tolist()}, max_time=40.0)
    final = np.array([run.scalars[f"final_share_{i + 1}"] for i in range(6)])
    assert np.allclose(final, reference, atol=1e-7)
    assert run.scalars["total_share"] == pytest.approx(1.0, abs=1e-9)
    assert run.scalars["final_coherence"] == pytest.approx(float(final @ (0.5 * (a + a.T)) @ final), abs=1e-9)
    # a matrix Q given directly does the same as the learner that produced it
    again = simulate("PM-054", params={"n": 6, "a": a.ravel().tolist(), "learning": "matrix",
                                       "Q": q.ravel().tolist()},
                     initial={"mode": "values", "values": x0.tolist()}, max_time=40.0)
    assert again.scalars["final_share_1"] == pytest.approx(run.scalars["final_share_1"], abs=1e-9)


def test_grammar_one_grammar_states_as_in_fig_1() -> None:
    """Source, Fig. 1 and its caption (a_ij = a, Q_ii = q): one-grammar
    solutions x_i = X, x_j = (1 - X)/(n - 1) with, for n >> 1,
    X = (q/2)(1 +- sqrt(D)), D = 1 - 4[(1 - q)/q^2][a/(1 - a)]; they exist
    for q > q1 = 2 sqrt(a)/(1 + sqrt(a)); the upper branch is stable.

    (1) The exact equilibria for finite n (roots of the cubic that Eq. 1
    becomes on such states; own calculation) tend to the source's X: within
    1e-4 for n = 100,000, and they appear at q1 within 1e-3.  (2) For the
    figure's a = 1/2 and n = 10 the engine, started near one grammar, ends
    on the exact upper root (1e-8) for q = 0.9 and 0.95, and that root is
    within 0.005 of the source's formula; below q1 (q = 0.8) it ends with all
    grammars equally frequent.  (3) For q = 0.9, started exactly on the lower
    root, it stays (an equilibrium); nudged above it goes to the upper
    branch, nudged below to equal frequencies (the dashed branch of Fig. 1 is
    unstable)."""
    a = 0.5
    for q in (0.85, 0.9, 0.99):
        low, high = analytic.one_grammar_share(q, a) or (math.nan, math.nan)
        exact = analytic.one_grammar_equilibria(q, a, 100_000)
        assert len(exact) == 2 and abs(exact[0] - low) < 1e-4 and abs(exact[1] - high) < 1e-4
    q1, _ = analytic.coherence_thresholds(a, 100_000)
    assert q1 == pytest.approx(2 * math.sqrt(a) / (1 + math.sqrt(a)))
    assert analytic.one_grammar_equilibria(q1 - 1e-3, a, 100_000) == []
    assert len(analytic.one_grammar_equilibria(q1 + 1e-3, a, 100_000)) == 2
    assert analytic.one_grammar_share(0.8, a) is None

    def end(q: float, share: float, time: float = 3000.0) -> dict[str, Any]:
        start = [share, *([(1.0 - share) / 9.0] * 9)]
        return simulate("PM-054", params={"q": q}, initial={"mode": "values", "values": start},
                        max_time=time).scalars

    for q in (0.9, 0.95):
        low, high = analytic.one_grammar_equilibria(q, a, 10)
        formula = analytic.one_grammar_share(q, a)
        assert formula is not None and abs(high - formula[1]) < 0.005
        out = end(q, 0.9)
        assert out["largest_share"] == pytest.approx(high, abs=1e-8) and out["dominant_type"] == 1
    low, high = analytic.one_grammar_equilibria(0.9, a, 10)
    assert 0.1 < low < high
    assert end(0.9, low, 5.0)["final_share_1"] == pytest.approx(low, abs=1e-6)
    assert end(0.9, low + 0.02)["final_share_1"] == pytest.approx(high, abs=1e-6)
    assert end(0.9, low - 0.02)["final_share_1"] == pytest.approx(0.1, abs=1e-6)
    assert end(0.8, 0.9)["largest_share"] == pytest.approx(0.1, abs=1e-6)
    # the coherence of a one-grammar state: phi = a + (1 - a)(X^2 + (1 - X)^2/(n - 1))
    out = end(0.95, 0.9)
    x = out["largest_share"]
    assert out["final_coherence"] == pytest.approx(a + (1 - a) * (x * x + (1 - x) ** 2 / 9.0), abs=1e-9)


def test_grammar_symmetric_state_loses_stability_at_q2() -> None:
    """Source: 'the symmetric solution loses its stability when q exceeds the
    threshold q2 = 1 - (1 - a)/(na)', for n >> 1/a.

    The exact threshold for finite n (own calculation, by linearising Eq. 1
    at x_i = 1/n) tends to the source's value: relative difference of
    1 - q2 below 1% for n = 1000, a = 1/2.  For the figure's n = 10 it is
    0.925 (the source's large-n value: 0.9).  The engine, started with one
    share raised by 0.001 above 1/n: the excess shrinks for q = 0.915 and
    grows for q = 0.935."""
    assert analytic.coherence_thresholds(0.5, 1000)[1] == pytest.approx(1 - 0.5 / 500)
    exact = analytic.symmetric_stability_accuracy(0.5, 1000)
    assert abs((1 - exact) / (1 - analytic.coherence_thresholds(0.5, 1000)[1]) - 1.0) < 0.01
    assert analytic.symmetric_stability_accuracy(0.5, 10) == pytest.approx(0.925)
    assert analytic.coherence_thresholds(0.5, 10)[1] == pytest.approx(0.9)
    # 'if instead 1/a > n >> 1, then q1 = 2/sqrt(n) and q2 = 1/2'
    assert analytic.coherence_thresholds(0.001, 100) == pytest.approx((0.2, 0.5))
    assert analytic.symmetric_stability_accuracy(0.0, 100_000) == pytest.approx(0.5, abs=1e-4)
    start = [0.101, *([0.899 / 9.0] * 9)]
    for q, grows in ((0.915, False), (0.935, True)):
        out = simulate("PM-054", params={"q": q}, initial={"mode": "values", "values": start},
                       max_time=200.0).scalars
        assert (out["largest_share"] - 0.1 > 0.001) == grows, (q, out["largest_share"])


def test_grammar_learners_accuracy() -> None:
    """Source: for a_ij = a the memoryless learner ends with the teacher's
    grammar with probability q = 1 - [1 - (1 - a)/n]^b (n >> 1) and the batch
    learner with q = [1 - (1 - a^b)^n]/(n a^b).

    (1) The exact matrix of the memoryless learner's chain (own calculation:
    start uniform over the n grammars; a sentence of teacher k fits
    hypothesis i with probability a_ki; otherwise jump to one of the other
    n - 1) has diagonal exactly 1 - (1 - 1/n)(1 - (1 - a)/(n - 1))^b, which
    differs from the source's n >> 1 form by less than 1/n (n = 200,
    b = 500: 0.71716 against 0.71394).  (2) The learner played
    out 40,000 times for 5 grammars with random a_ij and 7 sentences: the
    frequencies of the final grammar agree with the matrix (chi-squared,
    0.1% level).  (3) The batch learner played out: the teacher's grammar
    always fits; each other fits all b sentences with probability a^b; one
    of the fitting grammars is picked at random.  The formula is the exact
    mean of 1/(1 + number of others that fit), checked by summing the
    binomial distribution.  (4) Eqs. (2) and (3): the b at which q reaches
    q1."""
    n, a, b = 200, 0.5, 500
    uniform = np.full((n, n), a)
    np.fill_diagonal(uniform, 1.0)
    diagonal = float(np.diagonal(analytic.memoryless_learning_matrix(uniform, b))[0])
    assert abs(diagonal - analytic.memoryless_learner_accuracy(a, n, b)) < 1 / n
    assert diagonal == pytest.approx(1 - (1 - 1 / n) * (1 - (1 - a) / (n - 1)) ** b, abs=1e-12)

    rng = np.random.default_rng(12)
    table = rng.random((5, 5))
    np.fill_diagonal(table, 1.0)
    matrix = analytic.memoryless_learning_matrix(table, 7)
    teacher, runs = 2, 40_000
    final = np.zeros(5)
    for _ in range(runs):
        guess = int(rng.integers(5))
        for _sentence in range(7):
            if rng.random() >= table[teacher, guess]:
                guess = int(rng.choice([g for g in range(5) if g != guess]))
        final[guess] += 1
    expected = matrix[teacher] * runs
    assert float(((final - expected) ** 2 / expected).sum()) < chi2.ppf(0.999, 4)

    for grammars, level, sentences in ((10, 0.5, 5), (50, 0.3, 3), (4, 0.9, 10)):
        fit = level ** sentences
        mean = sum(math.comb(grammars - 1, j) * fit ** j * (1 - fit) ** (grammars - 1 - j) / (1 + j)
                   for j in range(grammars))
        assert analytic.batch_learner_accuracy(level, grammars, sentences) == pytest.approx(mean, abs=1e-12)
    assert analytic.batch_learner_accuracy(0.5, 10, 0) == pytest.approx(0.1)

    q1 = analytic.coherence_thresholds(0.5, 10_000)[0]
    needed = analytic.sentences_for_coherence(0.5, 10_000, "memoryless")
    assert needed == pytest.approx(3.5255 * 10_000, rel=1e-4)  # 'b = 3.5 n ... with a = 1/2'
    assert analytic.memoryless_learner_accuracy(0.5, 10_000, needed) == pytest.approx(q1, abs=1e-4)
    assert analytic.sentences_for_coherence(0.5, 1024, "batch") == pytest.approx(10.0)


def test_grammar_coherence_appears_near_3_5_n_sentences_as_in_fig_2() -> None:
    """Source, Fig. 2 (n = 20 grammars, a_ij uniform on (0, 1), memoryless
    learner): 'For small b, all grammars occur at roughly similar frequency;
    the coherence is low. ... The first critical transition occurs roughly at
    b = 3.5n', that is 70 sentences; 'in the limit b -> infinity, there are n
    stable equilibria'.

    Three random tables.  The engine is started with 90% of the population
    on each grammar in turn.  With b = 35 (half of 3.5 n) no start keeps a
    majority grammar and the coherence stays below 0.6; with b = 140 (twice
    3.5 n) some start does; with b = 1,000,000 every one of the 20 grammars
    keeps its majority.  (Measured in trials on five tables: the first
    majority state appeared between b = 60 and b = 100.  How large b must be
    for all n depends on the largest a_ij, since a learner leaves a wrong
    grammar j at rate 1 - a_ij per sentence: with b = 2000 the three tables
    here, whose largest entries are 0.997, 0.999 and 0.99996, keep 18, 19
    and 19 of the 20.)"""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        a = rng.random((20, 20))
        np.fill_diagonal(a, 1.0)

        def ends(b: int, grammars: range, a: Floats = a) -> list[dict[str, Any]]:
            out = []
            for i in grammars:
                start = np.full(20, 0.1 / 19.0)
                start[i] = 0.9
                out.append(simulate("PM-054", params={"n": 20, "a": a.ravel().tolist(),
                                                      "learning": "memoryless", "b": b},
                                    initial={"mode": "values", "values": start.tolist()},
                                    max_time=3000.0).scalars)
            return out

        low = ends(35, range(20))
        assert all(o["largest_share"] < 0.5 and o["final_coherence"] < 0.6 for o in low)
        assert any(o["largest_share"] > 0.5 for o in ends(140, range(20)))
        high = ends(1_000_000, range(20))
        assert [o["dominant_type"] for o in high] == list(range(1, 21))
        assert all(o["largest_share"] > 0.9 for o in high)
