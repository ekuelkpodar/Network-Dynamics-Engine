"""Verification of the majority-vote model with noise (PM-108).

Source, typed from the paper and independent of the engine: M. J. de Oliveira,
"Isotropic majority-vote model on a square lattice", J. Stat. Phys. 66,
273-281 (1992): the flip probability of Eq. 1, the tie rule and the simulation
procedure (a)-(c) of Sec. 3; the factor (1 - q)/q between a closed path and
its reverse (Sec. 1); the sublattice transformation q -> 1 - q (Sec. 1); the
quantities of Eqs. 3-5 and the values read from Figs. 4 and 8.

Three kinds of check: (a) the simulated process against the exact Markov chain
over all configurations of a small network, built here from Eq. 1 by
enumeration; (b) exact statements of the paper about the flip probabilities;
(c) numbers published in the paper for the square lattice.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from conftest import P_MIN, Z, chi_square_p, sem

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.e1_imitation import majority_flip_probability
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import StaticGraph, erdos_renyi, lattice


# ------------------------------------------------------------ the paper's rule
def _sign(x: int) -> int:
    """S(x) of the paper: the sign of x, with S(0) = 0."""
    return (x > 0) - (x < 0)


def _w(spins: tuple[int, ...] | list[int], i: int, nbrs: list[list[int]], q: float) -> float:
    """Eq. 1: w_i = (1/2) [1 - (1 - 2q) sigma_i S(sum of the neighbours' spins)]."""
    return 0.5 * (1.0 - (1.0 - 2.0 * q) * spins[i] * _sign(sum(spins[j] for j in nbrs[i])))


def _neighbours(graph: StaticGraph) -> list[list[int]]:
    return [[int(j) for j in graph.indices[graph.indptr[i]:graph.indptr[i + 1]]]
            for i in range(graph.n_nodes)]


def _spins(code: int, n: int) -> tuple[int, ...]:
    """Configuration number ``code``: node i is +1 when bit i is set."""
    return tuple(1 if code >> i & 1 else -1 for i in range(n))


def _step_matrix(nbrs: list[list[int]], q: float) -> np.ndarray:
    """One spin-flip trial of Sec. 3: (a) a spin chosen uniformly, (b)-(c)
    flipped with probability w_i."""
    n = len(nbrs)
    p = np.zeros((2 ** n, 2 ** n))
    for c in range(2 ** n):
        s = _spins(c, n)
        for i in range(n):
            p[c, c ^ (1 << i)] += _w(s, i, nbrs, q) / n
        p[c, c] = 1.0 - p[c].sum()
    return p


def _stationary(p: np.ndarray) -> np.ndarray:
    """The stationary distribution of an irreducible chain, by repeated squaring."""
    m = p.copy()
    for _ in range(60):
        m = m @ m
        m /= m.sum(axis=1, keepdims=True)
    assert np.abs(m[0] - m[-1]).max() < 1e-12
    return np.asarray(m[0])


def _moments(pi: np.ndarray, n: int) -> tuple[float, float, float]:
    """<|m|>, <m^2>, <m^4> for m = (sum of spins)/N."""
    m = np.array([sum(_spins(c, n)) / n for c in range(pi.size)])
    return float(pi @ np.abs(m)), float(pi @ m ** 2), float(pi @ m ** 4)


# ------------------------------------------------------------------ the engine
def _engine() -> tuple[unde.ModelSpec, object]:
    spec = unde.models.get("PM-108")
    return spec, engine_for(spec.engine, spec.rule)


def _magnetization_series(graph: StaticGraph, q: float, steps: int, burn: int, seed: int,
                          up: list[int] | None = None) -> np.ndarray:
    """(number at +1 - number at -1)/N after each of ``steps`` Monte Carlo
    steps (N spin-flip trials each), the first ``burn`` left out.  The start is
    a random half of the nodes at +1, or the nodes ``up``."""
    spec, engine = _engine()
    n = graph.n_nodes
    compiled = engine.compile(spec, graph, spec.resolve_params({"q": q}))  # type: ignore[attr-defined]
    init = InitSpec(mode="random", count=n // 2) if up is None else InitSpec(mode="nodes", nodes=up)
    state = engine.initialise(compiled, init, seed)  # type: ignore[attr-defined]
    why = engine.advance(state, StopSpec(max_time=steps, max_steps=steps + 1))  # type: ignore[attr-defined]
    assert why == "time-limit"
    _t, series, *_ = engine.summarise(state)  # type: ignore[attr-defined]
    assert len(series["+1"]) == steps + 1  # the start and one row per Monte Carlo step
    return np.asarray((2.0 * series["+1"][burn + 1:] - n) / n)


def _final_configurations(graph: StaticGraph, q: float, start: tuple[int, ...], trials: int,
                          runs: int, seed: int) -> np.ndarray:
    """The node states after ``trials`` spin-flip trials, in ``runs`` realisations."""
    spec, engine = _engine()
    compiled = engine.compile(spec, graph, spec.resolve_params({"q": q}))  # type: ignore[attr-defined]
    init = InitSpec(mode="nodes", nodes=[i for i, s in enumerate(start) if s > 0])
    out = np.empty((runs, graph.n_nodes), np.int64)
    for k, s in enumerate(derive_seeds(seed, runs)):
        state = engine.initialise(compiled, init, int(s))  # type: ignore[attr-defined]
        why = engine.advance(state, StopSpec(max_time=trials / graph.n_nodes))  # type: ignore[attr-defined]
        assert why == "time-limit"
        out[k] = state.codes
    return out


# a triangle with a two-node tail and one node without neighbours: degrees 2, 2, 3, 2, 1, 0,
# so that majorities, ties (even degree and no neighbours) and single neighbours all occur
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
N6 = 6


def _small_graph() -> StaticGraph:
    return StaticGraph.from_edges(N6, [a for a, _ in EDGES], [b for _, b in EDGES])


# ================================================================ (b) the rule
@pytest.mark.parametrize("q", [0.0, 0.075, 0.3, 0.5, 0.8, 1.0])
def test_flip_probability_is_eq_1(q: float) -> None:
    """The engine's flip probability and the catalogue's formula against Eq. 1,
    for every neighbourhood of 0 to 6 neighbours and both signs of the spin;
    and Eq. 1 against the paper's words: flip with probability q when agreeing
    with the majority, 1 - q when not, 1/2 on a tie."""
    for k in range(7):
        for around in itertools.product((-1, 1), repeat=k):
            for own in (-1, 1):
                spins = [own, *around]
                nbrs = [list(range(1, k + 1))]
                literal = _w(spins, 0, nbrs, q)
                disagree = sum(1 for s in around if s != own)
                assert majority_flip_probability(disagree, k, q) == pytest.approx(literal, abs=1e-15)
                assert analytic.majority_vote_flip_probability(own, sum(around), q) == pytest.approx(
                    literal, abs=1e-15)
                agree = k - disagree
                worded = q if agree > disagree else (1.0 - q if agree < disagree else 0.5)
                assert literal == pytest.approx(worded, abs=1e-15)


@pytest.mark.parametrize("down_next_to_spin_2", [1, 2])
@pytest.mark.parametrize("q", [0.03, 0.075, 0.2])
def test_closed_path_and_its_reverse_differ_by_the_factor_of_the_paper(q: float,
                                                                      down_next_to_spin_2: int) -> None:
    """Sec. 1: a nearest-neighbour pair of up spins, spin 1 with no down
    neighbours and spin 2 with one or two; flipping them in the order 1212 is
    more probable than in the order 2121 by the factor (1 - q)/q.  The flip
    probabilities are the engine's, on a 6 x 6 periodic square lattice."""
    side = 6
    graph = lattice([side, side], periodic=True)
    nbrs = _neighbours(graph)
    assert all(len(set(v)) == 4 for v in nbrs)
    one = 2 * side + 2
    two = next(j for j in nbrs[one])
    others = [j for j in nbrs[two] if j != one and j not in nbrs[one]]
    assert len(others) == 3
    spins = [1] * (side * side)
    for j in others[:down_next_to_spin_2]:
        spins[j] = -1
    assert all(spins[j] == 1 for j in nbrs[one])

    def path(order: tuple[int, ...]) -> float:
        s = list(spins)
        prob = 1.0
        for i in order:
            disagree = sum(1 for j in nbrs[i] if s[j] != s[i])
            w = majority_flip_probability(disagree, len(nbrs[i]), q)
            assert w == pytest.approx(_w(s, i, nbrs, q), abs=1e-15)
            prob *= w
            s[i] = -s[i]
        assert s == spins  # a closed path
        return prob

    assert path((one, two, one, two)) / path((two, one, two, one)) == pytest.approx((1 - q) / q, rel=1e-12)


def test_sublattice_reversal_maps_q_to_one_minus_q() -> None:
    """Sec. 1: reversing all spins of one sublattice and replacing q by 1 - q
    leaves every w_i unchanged.  Exactly, for random configurations of a
    periodic 6 x 6 lattice; and in a simulation: the staggered magnetization at
    q = 0.95 has the stationary mean of the magnetization at q = 0.05."""
    side = 6
    graph = lattice([side, side], periodic=True)
    nbrs = _neighbours(graph)
    # the two sublattices: a proper two-colouring found from the links themselves
    colour = [-1] * graph.n_nodes
    colour[0] = 0
    stack = [0]
    while stack:
        i = stack.pop()
        for j in nbrs[i]:
            if colour[j] < 0:
                colour[j] = 1 - colour[i]
                stack.append(j)
            assert colour[j] != colour[i]
    stagger = np.array([1 if c == 0 else -1 for c in colour])
    rng = np.random.default_rng(5)
    for q in (0.0, 0.05, 0.3, 0.5):
        for _ in range(20):
            s = [int(x) for x in rng.choice((-1, 1), graph.n_nodes)]
            t = [int(a * b) for a, b in zip(s, stagger, strict=True)]
            for i in range(graph.n_nodes):
                assert _w(s, i, nbrs, q) == pytest.approx(_w(t, i, nbrs, 1.0 - q), abs=1e-15)
                d = sum(1 for j in nbrs[i] if t[j] != t[i])
                assert majority_flip_probability(d, 4, 1.0 - q) == pytest.approx(_w(s, i, nbrs, q), abs=1e-15)

    steps, burn, seeds = 20_000, 1_000, 8
    plain, staggered = [], []
    spec, engine = _engine()
    for k in range(seeds):
        plain.append(float(np.abs(_magnetization_series(graph, 0.05, steps, burn, 100 + k)).mean()))
        compiled = engine.compile(spec, graph, spec.resolve_params({"q": 0.95}))  # type: ignore[attr-defined]
        state = engine.initialise(compiled, InitSpec(mode="random", count=18), 200 + k)  # type: ignore[attr-defined]
        total, count = 0.0, 0
        for step in range(1, steps + 1):  # the staggered sum is not a series of the engine
            engine.advance(state, StopSpec(max_time=step, max_steps=step + 1))  # type: ignore[attr-defined]
            if step > burn and step % 5 == 0:
                total += abs(float(((2 * state.codes.astype(np.int64) - 1) * stagger).mean()))
                count += 1
        staggered.append(total / count)
    a, b = np.array(plain), np.array(staggered)
    assert a.mean() > 0.5  # ordered: independent spins would give about 0.13 on 36 sites
    assert abs(a.mean() - b.mean()) < Z * float(np.hypot(sem(a), sem(b)))


# ======================================================= (a) exact Markov chain
@pytest.mark.parametrize(("q", "trials"), [(0.075, 14), (0.3, 9), (0.0, 11), (0.9, 8)])
def test_small_network_matches_exact_markov_chain(q: float, trials: int) -> None:
    """Distribution over all 64 configurations of a six-node network after a
    number of spin-flip trials, against the power of the one-trial matrix built
    from Eq. 1.  The network has nodes of degree 0, 1, 2 and 3."""
    graph = _small_graph()
    start = (1, -1, -1, 1, -1, 1)
    exact = np.linalg.matrix_power(_step_matrix(_neighbours(graph), q), trials)[
        sum(1 << i for i, s in enumerate(start) if s > 0)]
    finals = _final_configurations(graph, q, start, trials, 40_000, seed=31 + trials)
    codes = finals @ (1 << np.arange(N6))
    assert chi_square_p(np.bincount(codes, minlength=2 ** N6), exact) > P_MIN
    up = finals.sum(axis=1)
    mean = float(exact @ np.array([bin(c).count("1") for c in range(2 ** N6)]))
    assert abs(up.mean() - mean) < Z * sem(up)


@pytest.mark.parametrize("q", [0.05, 0.15])
def test_stationary_moments_on_a_small_lattice_match_the_exact_chain(q: float) -> None:
    """Eqs. 3-5 on the periodic 3 x 3 square lattice (512 configurations, four
    distinct neighbours per site): time averages of |m|, m^2 and m^4 over long
    runs against the exact stationary distribution; the cumulant follows."""
    graph = lattice([3, 3], periodic=True)
    nbrs = _neighbours(graph)
    assert all(len(set(v)) == 4 and i not in v for i, v in enumerate(nbrs))
    pi = _stationary(_step_matrix(nbrs, q))
    m1, m2, m4 = _moments(pi, 9)
    # the catalogue's exact routine solves the same chain by a linear system
    told = analytic.majority_vote_moments(graph, q)
    assert told["magnetization"] == pytest.approx(m1, abs=1e-9)
    assert told["m2"] == pytest.approx(m2, abs=1e-9)
    assert told["susceptibility"] == pytest.approx(9 * (m2 - m1 * m1), abs=1e-8)
    assert told["cumulant"] == pytest.approx(1 - m4 / (3 * m2 * m2), abs=1e-9)

    runs = np.array([[np.abs(m).mean(), (m ** 2).mean(), (m ** 4).mean()]
                     for m in (_magnetization_series(graph, q, 60_000, 200, 40 + k) for k in range(10))])
    for column, exact in enumerate((m1, m2, m4)):
        assert abs(runs[:, column].mean() - exact) < Z * sem(runs[:, column])
        assert sem(runs[:, column]) < 0.01 * exact  # the comparison is sharp, about 1 per cent or better


def test_noise_one_half_makes_the_spins_independent() -> None:
    """Sec. 1: 'When q = 1/2 the spins flip independently'.  Exactly: w = 1/2
    whatever the neighbours, and the stationary distribution on a small
    network is uniform.  In a simulation on a random network of 300 nodes the
    stationary m has variance 1/N and the fourth moment of independent spins."""
    graph = _small_graph()
    assert np.allclose(_stationary(_step_matrix(_neighbours(graph), 0.5)), 1 / 2 ** N6)
    assert np.allclose(analytic.majority_vote_stationary_distribution(graph, 0.5), 1 / 2 ** N6)

    n = 300
    big = erdos_renyi(n, 5.0, seed=4)
    runs = np.array([[(m ** 2).mean(), (m ** 4).mean()]
                     for m in (_magnetization_series(big, 0.5, 30_000, 50, 70 + k) for k in range(8))])
    assert abs(runs[:, 0].mean() - 1 / n) < Z * sem(runs[:, 0])
    fourth = (3 * n - 2) / n ** 3  # <m^4> of N independent +-1 spins
    assert abs(runs[:, 1].mean() - fourth) < Z * sem(runs[:, 1])
    assert sem(runs[:, 0]) < 0.02 / n


# ====================================================== (c) published numbers
@pytest.mark.parametrize("side", [10, 20])
def test_cumulant_and_magnetization_at_the_published_critical_noise(side: int) -> None:
    """At q = 0.075 on the periodic L x L lattice the paper reports the
    cumulant U* = 0.61 +- 0.01 for every L (Fig. 4) and the magnetization
    M_L = (0.94 +- 0.01) L^(-1/8) (Fig. 8, with beta/nu = 0.125).  Runs as in
    Sec. 3: a random start, the first steps discarded, about 10^5 Monte Carlo
    steps.  Allowed difference: the paper's error plus Z standard errors of
    the mean over independent runs."""
    est = analytic.majority_vote_square_lattice_estimates()
    assert (est["critical_noise"], est["cumulant_at_critical_noise"], est["magnetization_amplitude"],
            est["beta_over_nu"]) == (0.075, 0.61, 0.94, 0.125)
    graph = lattice([side, side], periodic=True)
    rows = []
    for k in range(4):
        m = _magnetization_series(graph, 0.075, 100_000, 5_000, 300 + side + k)
        rows.append([np.abs(m).mean(), 1.0 - (m ** 4).mean() / (3.0 * (m ** 2).mean() ** 2)])
    got = np.array(rows)
    magnetization, cumulant = got[:, 0], got[:, 1]
    assert abs(cumulant.mean() - 0.61) < 0.01 + Z * sem(cumulant)
    scale = side ** -0.125
    assert abs(magnetization.mean() - 0.94 * scale) < 0.01 * scale + Z * sem(magnetization)
    # the runs are long enough for the comparison to mean something
    assert sem(cumulant) < 0.01 and sem(magnetization) < 0.01


def test_order_below_and_disorder_above_the_critical_noise() -> None:
    """Sec. 3 with Fig. 2: for q < q_c the magnetization approaches a nonzero
    value as L grows; for q > q_c it 'behaves as 1/L'.  At q = 0.05 the
    magnetization of L = 16 and L = 32 agree within 2 per cent and are large;
    at q = 0.12 doubling L from 32 to 64 halves it."""
    def mean_abs(side: int, q: float, steps: int, seeds: int) -> tuple[float, float]:
        graph = lattice([side, side], periodic=True)
        # below q_c the start is ordered, to skip the slow coarsening of a random start
        up = list(range(side * side)) if q < 0.075 else None
        vals = np.array([np.abs(_magnetization_series(graph, q, steps, steps // 5, 500 + side + k, up)).mean()
                         for k in range(seeds)])
        return float(vals.mean()), sem(vals)

    low16, _ = mean_abs(16, 0.05, 4_000, 4)
    low32, _ = mean_abs(32, 0.05, 4_000, 4)
    assert low16 > 0.85 and low32 > 0.85
    assert abs(low16 - low32) < 0.02 * low32

    high32, e32 = mean_abs(32, 0.12, 6_000, 4)
    high64, e64 = mean_abs(64, 0.12, 6_000, 4)
    ratio = high64 / high32
    error = ratio * float(np.hypot(e32 / high32, e64 / high64))
    assert abs(ratio - 0.5) < 0.03 + Z * error
