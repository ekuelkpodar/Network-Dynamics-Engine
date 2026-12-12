"""One-step contagion on E1: PM-012 Competitive SIR (Karrer and Newman 2011)
and PM-122 Kinouchi-Copelli excitable network (Kinouchi and Copelli 2006).

Exact checks.  The references below are written from the papers' model
definitions and share no code with the engine:

* PM-012: the joint distribution of the two final outbreak sizes on a small
  graph, by enumeration of every sequence of infections, for each tie rule
  and for time steps with and without simultaneous ticks; and the
  single-disease outbreak size against bond percolation (the mapping the
  paper's Sec. I starts from).
* PM-122: the distribution of the state counts after a fixed number of steps
  on a small graph, from the transition matrix over all configurations; the
  law of the survival time on a single link, which is what fixed, symmetric,
  uniformly drawn link probabilities give; and uncoupled elements against the
  exact single-element chain.

Published results:

* PM-012: the slopes printed in Fig. 2 from Eq. 9; Eqs. 24 and 26 and the
  statements around them; Eq. 29 for the final sizes of large runs (Fig. 5,
  left column); the dominant disease's share far from the growth-rate
  boundary (Fig. 3).
* PM-122: the dynamic range printed in Fig. 2C-D from Eq. 3; simulated
  response against Eq. 3 with the parameters of Fig. 2 and the exponents 1
  and 1/2 of Fig. 2A; self-sustained activity only above sigma = 1.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from functools import cache

import numpy as np
import pytest
from conftest import P_MIN, Z, chi_square_p, sem

import unde
from unde import analytic

# ------------------------------------------------------------------ PM-012
# a triangle, a tail, and a chord: six nodes
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (4, 5), (1, 4)]
N = 6
RED_NODE, BLUE_NODE = 0, 3
T_RED, T_BLUE = 0.6, 0.5
N_RUNS = 40_000


def _neighbours(edges: list[tuple[int, int]], n: int) -> list[list[int]]:
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    return nbrs


def exact_final_sizes(alpha: Fraction, tie: str) -> dict[tuple[int, int], float]:
    """Joint distribution of (ever red, ever blue) in the two-disease
    Reed-Frost model of the paper's Sec. I.  Node states: S susceptible,
    r/b infected (will transmit at the disease's next tick), R/B recovered.
    Red ticks at alpha, 2 alpha, ...; blue at 1, 2, ..."""
    nbrs = _neighbours(EDGES, N)

    @cache
    def go(config: str, red_ticks: int, blue_ticks: int) -> tuple[tuple[tuple[int, int], float], ...]:
        has_red, has_blue = "r" in config, "b" in config
        if not has_red and not has_blue:
            return (((config.count("R"), config.count("B")), 1.0),)
        t_red = (red_ticks + 1) * alpha if has_red else None
        t_blue = Fraction(blue_ticks + 1) if has_blue else None
        t = min(x for x in (t_red, t_blue) if x is not None)
        red_now, blue_now = t_red == t, t_blue == t
        # per susceptible node: probabilities of staying S, turning red, turning blue
        options: list[list[tuple[str, float]]] = []
        for v in range(N):
            s = config[v]
            if s == "r" and red_now:
                options.append([("R", 1.0)])
            elif s == "b" and blue_now:
                options.append([("B", 1.0)])
            elif s != "S":
                options.append([(s, 1.0)])
            else:
                pr = 1.0 - (1.0 - T_RED) ** sum(1 for u in nbrs[v] if config[u] == "r") if red_now else 0.0
                pb = 1.0 - (1.0 - T_BLUE) ** sum(1 for u in nbrs[v] if config[u] == "b") if blue_now else 0.0
                both = pr * pb
                share = {"random": 0.5, "red": 1.0, "blue": 0.0}[tie]
                options.append([("S", (1 - pr) * (1 - pb)), ("r", pr * (1 - pb) + share * both),
                                ("b", (1 - pr) * pb + (1 - share) * both)])
        out: dict[tuple[int, int], float] = {}
        for combo in itertools.product(*options):
            prob = math.prod(p for _, p in combo)
            if prob == 0.0:
                continue
            nxt = "".join(s for s, _ in combo)
            for sizes, q in go(nxt, red_ticks + red_now, blue_ticks + blue_now):
                out[sizes] = out.get(sizes, 0.0) + prob * q
        return tuple(out.items())

    start = ["S"] * N
    start[RED_NODE], start[BLUE_NODE] = "r", "b"
    return dict(go("".join(start), 0, 0))


def _small_graph() -> unde.StaticGraph:
    src, dst = zip(*EDGES, strict=True)
    return unde.StaticGraph.from_edges(N, src, dst)


# alpha = 1/2: every blue tick coincides with a red one; 1: all ticks coincide; 7/10: none do
@pytest.mark.parametrize(("tie", "alpha"), [("random", "0.5"), ("red", "1.0"), ("blue", "1.0"),
                                            ("random", "1.0"), ("random", "0.7")],
                         ids=["random-0.5", "red-1.0", "blue-1.0", "random-1.0", "random-0.7"])
def test_competing_matches_exact_enumeration(tie: str, alpha: str) -> None:
    exact = exact_final_sizes(Fraction(alpha), tie)
    assert abs(sum(exact.values()) - 1.0) < 1e-12
    ens = unde.ensemble("PM-012", _small_graph(), T_red=T_RED, T_blue=T_BLUE, alpha=float(alpha), tie=tie,
                        n=N_RUNS, initial=[RED_NODE, BLUE_NODE], seed=2011)
    assert np.all(ens.stop_reasons == "absorbed")
    red, blue = ens.scalars["total_red"], ens.scalars["total_blue"]
    assert np.all(red + blue + ens.scalars["final_susceptible"] == N)
    mean_red = sum(k[0] * p for k, p in exact.items())
    mean_blue = sum(k[1] * p for k, p in exact.items())
    assert abs(red.mean() - mean_red) < Z * sem(red)
    assert abs(blue.mean() - mean_blue) < Z * sem(blue)
    keys = sorted(exact)
    observed = np.zeros(len(keys))
    for pair in zip(red.tolist(), blue.tolist(), strict=True):
        assert pair in exact, f"engine produced sizes {pair} that cannot occur"
        observed[keys.index(pair)] += 1
    assert chi_square_p(observed, np.array([exact[k] for k in keys])) > P_MIN


def test_tie_rule_matters_only_when_ticks_coincide() -> None:
    """The exact distributions for the three tie rules differ at alpha = 1 and
    are identical at alpha = 7/10, where no two ticks coincide on this graph."""
    at_one = [exact_final_sizes(Fraction(1), tie) for tie in ("random", "red", "blue")]
    assert max(abs(at_one[0][k] - at_one[1].get(k, 0.0)) for k in at_one[0]) > 0.01
    apart = [exact_final_sizes(Fraction(7, 10), tie) for tie in ("random", "red", "blue")]
    for other in apart[1:]:
        assert other.keys() == apart[0].keys()
        assert max(abs(apart[0][k] - other[k]) for k in other) < 1e-12


def test_single_disease_is_bond_percolation() -> None:
    """One Reed-Frost disease reaches exactly the bond-percolation cluster of
    its first carrier, with occupation probability T (paper, Sec. I)."""
    t = 0.45
    nbr_edges = EDGES
    exact = np.zeros(N + 1)
    for kept in itertools.product((False, True), repeat=len(nbr_edges)):
        prob = math.prod(t if k else 1 - t for k in kept)
        cluster = {RED_NODE}
        grew = True
        while grew:
            grew = False
            for (a, b), k in zip(nbr_edges, kept, strict=True):
                if k and (a in cluster) != (b in cluster):
                    cluster |= {a, b}
                    grew = True
        exact[len(cluster)] += prob
    ens = unde.ensemble("PM-012", _small_graph(), T_red=t, T_blue=0.9, alpha=0.3, n=N_RUNS,
                        initial=[RED_NODE], seed=5)
    assert np.all(ens.scalars["total_blue"] == 0)
    observed = np.bincount(ens.scalars["total_red"], minlength=N + 1).astype(float)
    assert chi_square_p(observed, exact) > P_MIN


def test_growth_ratio_reproduces_printed_slopes() -> None:
    """Fig. 2 prints, next to each data set, the exponent with which the
    slower disease grows with network size: beta (Eq. 9) when red is slower,
    1/beta when blue is.  Poisson degrees with mean 3, so phi_c = 1/3; T_b = 1."""
    printed = {  # (alpha, T_r): slope
        (0.3, 0.37): 0.32, (0.3, 0.42): 0.70, (0.3, 0.55): 0.66, (0.3, 0.75): 0.41,
        (0.7, 0.4): 0.24, (0.7, 0.5): 0.53, (0.7, 0.6): 0.76, (0.7, 0.8): 0.88, (0.7, 1.0): 0.70,
    }
    for (alpha, t_red), slope in printed.items():
        beta = analytic.competing_growth_ratio(t_red, 1.0, alpha, 1.0 / 3.0)
        assert min(beta, 1.0 / beta) == pytest.approx(slope, abs=0.005), (alpha, t_red)
    # the growth-rate boundary, Eq. 10: equal growth where alpha = ln(c T_r) / ln(c T_b)
    alpha = math.log(3 * 0.6) / math.log(3 * 0.8)
    assert analytic.competing_growth_ratio(0.6, 0.8, alpha, 1.0 / 3.0) == pytest.approx(1.0)


def test_coexistence_formulas_of_the_paper() -> None:
    c = 3.0
    # Eq. 24 is where the slower blue disease stops spreading on what red leaves over
    for t_blue in (0.5, 0.8, 1.0):
        phi_x = analytic.competing_coexistence_threshold_poisson(t_blue, c)
        assert 1.0 / c < phi_x < t_blue  # Eq. 21 and the text after it: coexistence needs T_r < T_b
        below = analytic.competing_sizes_poisson(phi_x - 0.01, t_blue, 0.01, c)
        above = analytic.competing_sizes_poisson(phi_x + 0.01, t_blue, 0.01, c)
        assert below[0] > 0.01 and below[1] > 1e-4
        assert above[0] > 0.01 and above[1] < 1e-9
    # 'we cannot have coexistence of two diseases with the same transmissibility'
    assert analytic.competing_sizes_poisson(0.7, 0.7, 0.5, c)[1] < 1e-9
    # Eq. 26: 'a monotone decreasing function of T_b [with] a maximum value of 1/2 as T_b -> 1/c'
    values = [analytic.competing_alpha_max_poisson(t, c) for t in (1 / c + 1e-7, 0.4, 0.6, 0.8, 1.0)]
    assert values[0] == pytest.approx(0.5, abs=1e-4)
    assert all(a > b for a, b in itertools.pairwise(values))
    # at alpha_max the growth-rate boundary meets the coexistence threshold (Fig. 1)
    for t_blue in (0.6, 1.0):
        phi_x = analytic.competing_coexistence_threshold_poisson(t_blue, c)
        alpha = analytic.competing_alpha_max_poisson(t_blue, c)
        assert analytic.competing_growth_ratio(phi_x, t_blue, alpha, 1 / c) == pytest.approx(1.0)


BIG_N = 100_000


@pytest.fixture(scope="module")
def poisson_graph() -> unde.StaticGraph:
    return unde.graphs.erdos_renyi(BIG_N, 3.0, seed=1)


# the four rows of Fig. 5: (T_b, T_r, alpha), all close to the growth-rate boundary
@pytest.mark.parametrize(("t_blue", "t_red", "alpha"),
                         [(0.8, 0.6, 0.5), (0.8, 0.6, 0.8), (1.0, 0.45, 0.25), (1.0, 0.45, 0.4)])
def test_final_sizes_obey_the_papers_relation(poisson_graph: unde.StaticGraph, t_blue: float,
                                              t_red: float, alpha: float) -> None:
    """Eq. 29: whichever disease wins a run, the two final fractions satisfy
    F1(1 - T_r p_r - T_b p_b) = 1 - p_r - p_b (Fig. 5, left column: 'all
    points lie on the curves').  Fractions of a network of n nodes fluctuate
    by about 1/sqrt(n); 5/sqrt(n) is allowed.  The check has force: a run in
    which nothing spread satisfies it trivially and is left out, and moving
    the red fraction by 0.1 breaks it in every run."""
    c = 2.0 * poisson_graph.n_edges / BIG_N
    ens = unde.ensemble("PM-012", poisson_graph, T_red=t_red, T_blue=t_blue, alpha=alpha, n=40,
                        initial=2, seed=7)
    pr, pb = ens.scalars["fraction_red"], ens.scalars["fraction_blue"]
    spread = pr + pb > 0.1
    assert spread.sum() >= 20
    tol = 5.0 / math.sqrt(BIG_N)
    gap = analytic.competing_size_relation_poisson(pr[spread], pb[spread], t_red, t_blue, c)
    assert np.abs(gap).max() < tol
    moved = analytic.competing_size_relation_poisson(pr[spread] + 0.1, pb[spread], t_red, t_blue, c)
    assert np.abs(moved).min() > tol


def test_faster_disease_takes_its_single_disease_share(poisson_graph: unde.StaticGraph) -> None:
    """Fig. 3 (T_r = 0.6, T_b = 0.8): far below the growth-rate boundary
    (alpha = 0.67) red grows faster and ends with the share a single disease
    of transmissibility 0.6 would reach, Eqs. 11-12, while blue stays
    negligible.  At alpha = 0.1 the growth ratio is 6.7, so blue's share is
    of order n^(1/6.7 - 1), far below the statistical error.  Above the
    boundary (alpha = 1) blue is the faster one and wins; there the paper
    itself finds slow convergence with n, so only the reversal is asserted."""
    c = 2.0 * poisson_graph.n_edges / BIG_N
    assert analytic.competing_growth_ratio(0.6, 0.8, 0.1, 1 / c) == pytest.approx(6.71, abs=0.01)
    expected_red, expected_blue = analytic.competing_sizes_poisson(0.6, 0.8, 0.1, c)
    assert expected_blue < 1e-9
    ens = unde.ensemble("PM-012", poisson_graph, T_red=0.6, T_blue=0.8, alpha=0.1, n=60, initial=2, seed=9)
    red, blue = ens.scalars["fraction_red"], ens.scalars["fraction_blue"]
    took_off = red > 0.3
    assert took_off.sum() >= 30
    assert abs(red[took_off].mean() - expected_red) < Z * sem(red[took_off])
    assert blue[took_off].max() < 0.01

    ens = unde.ensemble("PM-012", poisson_graph, T_red=0.6, T_blue=0.8, alpha=1.0, n=60, initial=2, seed=9)
    red, blue = ens.scalars["fraction_red"], ens.scalars["fraction_blue"]
    both = (red > 1e-3) & (blue > 1e-3)  # runs in which neither died out at the start
    assert both.sum() >= 20
    assert np.mean(blue[both] > red[both]) > 0.9
    limit = analytic.competing_sizes_poisson(0.6, 0.8, 1.0, c)[1]
    assert blue.max() < limit + 5.0 / math.sqrt(BIG_N)


# ------------------------------------------------------------------ PM-122
KC_EDGES = [(0, 1), (1, 2), (0, 2), (2, 3)]
KC_N = 4


def exact_excitable(n_states: int, p: float, lam: float, steps: int,
                    start: tuple[int, ...]) -> tuple[np.ndarray, list[tuple[int, ...]], float]:
    """Distribution over all configurations after ``steps`` synchronous
    updates, and the expected mean activity over those steps.

    The paper's rule: state 0 rests, 1 is excited, 2 .. n-1 are refractory.
    A resting element becomes excited with probability lam from outside and
    with probability p from each neighbour that is excited, independently;
    any other state s becomes (s + 1) mod n."""
    nbrs = _neighbours(KC_EDGES, KC_N)
    configs = list(itertools.product(range(n_states), repeat=KC_N))
    index = {cfg: i for i, cfg in enumerate(configs)}
    trans = np.zeros((len(configs), len(configs)))
    for cfg in configs:
        options = []
        for v in range(KC_N):
            if cfg[v] == 0:
                k = sum(1 for u in nbrs[v] if cfg[u] == 1)
                fire = 1.0 - (1.0 - lam) * (1.0 - p) ** k
                options.append([(0, 1.0 - fire), (1, fire)])
            else:
                options.append([((cfg[v] + 1) % n_states, 1.0)])
        for combo in itertools.product(*options):
            trans[index[cfg], index[tuple(s for s, _ in combo)]] += math.prod(q for _, q in combo)
    excited = np.array([sum(1 for s in cfg if s == 1) for cfg in configs], float)
    dist = np.zeros(len(configs))
    dist[index[start]] = 1.0
    activity = 0.0
    for _ in range(steps):
        dist = dist @ trans
        activity += float(dist @ excited)
    return dist, configs, activity / (steps * KC_N)


def _kc_graph() -> unde.StaticGraph:
    src, dst = zip(*KC_EDGES, strict=True)
    return unde.StaticGraph.from_edges(KC_N, src, dst)


@pytest.mark.parametrize(("n_states", "steps"), [(4, 7), (2, 5), (3, 6)])
def test_excitable_matches_exact_markov_chain(n_states: int, steps: int) -> None:
    sigma, r = 0.9, 0.2
    mean_degree = 2.0 * len(KC_EDGES) / KC_N
    start = (0, 1, 0, 0)
    dist, configs, activity = exact_excitable(n_states, sigma / mean_degree, 1.0 - math.exp(-r), steps, start)
    assert abs(dist.sum() - 1.0) < 1e-12
    ens = unde.ensemble("PM-122", _kc_graph(), sigma=sigma, r=r, n_states=n_states,
                        link_probabilities="equal", n=N_RUNS, initial=[1], seed=2006, max_steps=steps)
    assert np.all(ens.stop_reasons == "step-limit")
    f = ens.scalars["mean_activity"]
    assert abs(f.mean() - activity) < Z * sem(f)
    # counts of (resting, excited, refractory)
    exact: dict[tuple[int, int, int], float] = {}
    for cfg, q in zip(configs, dist, strict=True):
        key = (cfg.count(0), cfg.count(1), KC_N - cfg.count(0) - cfg.count(1))
        exact[key] = exact.get(key, 0.0) + float(q)
    keys = sorted(exact)
    observed = np.zeros(len(keys))
    sc = ens.scalars
    for key in zip(sc["final_resting"].tolist(), sc["final_excited"].tolist(),
                   sc["final_refractory"].tolist(), strict=True):
        assert exact.get(key, 0.0) > 0.0, f"engine produced counts {key} that cannot occur"
        observed[keys.index(key)] += 1
    assert chi_square_p(observed, np.array([exact[k] for k in keys])) > P_MIN


def test_excitable_link_probabilities_are_fixed_and_symmetric() -> None:
    """Two elements joined by one link, two states, no stimulus, sigma = 1/2:
    the mean degree is 1, so the link's probability p is uniform on [0, 1].
    The excitation is handed back and forth; with one p used in both
    directions for the whole run it survives exactly d hand-overs with
    probability E[p^d (1 - p)] = 1 / ((d + 1)(d + 2)).  (Redrawing p at every
    step would give 2^-(d+1); two independent directions another law again.)"""
    g = unde.StaticGraph.from_edges(2, [0], [1])
    cap = 200
    ens = unde.ensemble("PM-122", g, sigma=0.5, n_states=2, n=20_000, initial=[0], seed=4, max_steps=cap)
    d = ens.scalars["duration"].astype(int)
    exact = np.array([1.0 / ((k + 1) * (k + 2)) for k in range(cap)] + [1.0 / (cap + 1)])
    assert abs(exact.sum() - 1.0) < 1e-12
    observed = np.bincount(d, minlength=cap + 1).astype(float)
    assert chi_square_p(observed, exact) > P_MIN
    redrawn = np.array([0.5 ** (k + 1) for k in range(cap)] + [0.5 ** cap])
    assert chi_square_p(observed, redrawn) < 1e-12  # the test can tell the two apart


def test_uncoupled_elements_follow_exact_response() -> None:
    """sigma = 0: every element is an independent cycle driven by the
    stimulus.  The expected activity over the first T steps follows from the
    n-state chain of one element, and for long runs it is Eq. 3 with
    sigma = 0, F = lambda / (1 + (n - 1) lambda)."""
    n_states, n, steps, runs = 5, 2000, 300, 30
    g = unde.graphs.erdos_renyi(n, 4.0, seed=2)
    for r in (0.02, 0.5):
        lam = 1.0 - math.exp(-r)
        assert analytic.excitable_response(0.0, r, 4.0, n_states) == pytest.approx(
            lam / (1.0 + (n_states - 1) * lam), rel=1e-12)
        step = np.zeros((n_states, n_states))
        step[0, 0], step[0, 1] = 1.0 - lam, lam
        for s in range(1, n_states):
            step[s, (s + 1) % n_states] = 1.0
        expected = 0.0
        for first, weight in ((0, (n - 1) / n), (1, 1 / n)):  # one element starts excited
            dist = np.eye(n_states)[first]
            for _ in range(steps):
                dist = dist @ step
                expected += weight * dist[1] / steps
        ens = unde.ensemble("PM-122", g, sigma=0.0, r=r, n_states=n_states, n=runs, initial=1, seed=8,
                            max_steps=steps)
        f = ens.scalars["mean_activity"]
        assert abs(f.mean() - expected) < Z * sem(f), (r, f.mean(), expected)
        # the transient is short: the long-run value is within 2 % already
        assert expected == pytest.approx(lam / (1.0 + (n_states - 1) * lam), rel=0.02)


def test_mean_field_reproduces_printed_dynamic_range() -> None:
    """Eq. 3 with the parameters of Fig. 2 (K = 10, n = 5)."""
    k, n = 10.0, 5
    # sigma = 0 is exact: F = lam / (1 + 4 lam), Fmax = 1/5, so r_x = -ln(1 - x / (5 - 4 x))
    r10, r90 = -math.log(1 - 0.1 / 4.6), -math.log(1 - 0.9 / 1.4)
    assert analytic.excitable_dynamic_range(0.0, k, n) == pytest.approx(10 * math.log10(r90 / r10), abs=1e-9)
    # Fig. 2D: the curve starts near 16.7 dB at sigma = 0; Fig. 2C prints 22 dB for sigma = 1.2
    assert analytic.excitable_dynamic_range(0.0, k, n) == pytest.approx(16.7, abs=0.05)
    assert analytic.excitable_dynamic_range(1.2, k, n) == pytest.approx(22.0, abs=0.5)
    # Fig. 2D: 'dynamic range vs. branching ratio is optimized at the critical point sigma = 1'
    sigmas = np.round(np.arange(0.0, 2.01, 0.1), 1)
    ranges = [analytic.excitable_dynamic_range(float(s), k, n) for s in sigmas]
    assert sigmas[int(np.argmax(ranges))] == 1.0
    assert 26.0 < max(ranges) < 27.0  # the peak of the curve in Fig. 2D
    assert all(a < b for a, b in itertools.pairwise(ranges[:11]))
    assert all(a > b for a, b in itertools.pairwise(ranges[10:]))
    # 'the shape of the plot in Fig. 2D does not depend on K or n'
    for kk, nn in ((4.0, 3), (20.0, 10)):
        other = [analytic.excitable_dynamic_range(float(s), kk, nn) for s in sigmas]
        assert sigmas[int(np.argmax(other))] == 1.0
    # critical behaviour (p. 5): F = (sigma - 1)/C without stimulus, F = sqrt(r/C) at sigma = 1
    const = analytic.excitable_critical_constant(k, n)
    assert const == pytest.approx(4 + 9 / 20)
    assert analytic.excitable_response(1.001, 0.0, k, n) == pytest.approx(0.001 / const, rel=0.01)
    assert analytic.excitable_response(1.0, 1e-7, k, n) == pytest.approx(math.sqrt(1e-7 / const), rel=0.01)
    assert analytic.excitable_response(0.9, 0.0, k, n) == 0.0
    # the inverse is consistent with the response
    f = analytic.excitable_response(1.3, 0.03, k, n)
    assert analytic.excitable_stimulus(1.3, f, k, n) == pytest.approx(0.03, rel=1e-8)


@pytest.fixture(scope="module")
def fig2_graph() -> unde.StaticGraph:
    """The network of the paper's Fig. 2: 10^5 elements, mean degree 10."""
    return unde.graphs.erdos_renyi(100_000, 10.0, seed=1)


def test_response_follows_mean_field_curve(fig2_graph: unde.StaticGraph) -> None:
    """Fig. 2A with the paper's parameters (N = 10^5, K = 10, n = 5, T = 10^3
    steps, random link probabilities): the simulated response lies on the
    curve of Eq. 3 ('a very good fit ... without free parameters').  Eq. 3 is
    an approximation (equal degrees and equal link probabilities), so this is
    not a statistical test: 10 % is allowed, about a symbol width on the
    figure's logarithmic axis.  The exponents of the weak-stimulus response,
    F ~ r^m, are the paper's m = 1 below the critical point and m = 1/2 at
    it; they are asymptotic, measured here over one decade, and 0.1 is allowed."""
    def response(sigma: float, r: float) -> float:
        run = unde.simulate("PM-122", fig2_graph, sigma=sigma, r=r, initial=1, seed=5, max_steps=1000)
        assert run.stop_reason == "step-limit"
        return float(run.scalars["mean_activity"])

    seen: dict[tuple[float, float], float] = {}
    for sigma, r in ((1.0, 1e-3), (1.0, 1e-2), (1.0, 1e-1), (0.4, 1e-3), (0.4, 1e-2), (1.6, 1e-1)):
        seen[sigma, r] = response(sigma, r)
        assert seen[sigma, r] == pytest.approx(analytic.excitable_response(sigma, r, 10.0, 5), rel=0.10)
    critical = math.log10(seen[1.0, 1e-2] / seen[1.0, 1e-3])
    subcritical = math.log10(seen[0.4, 1e-2] / seen[0.4, 1e-3])
    assert critical == pytest.approx(0.5, abs=0.1)
    assert subcritical == pytest.approx(1.0, abs=0.1)


def test_activity_survives_only_above_branching_ratio_one() -> None:
    """Without stimulus 'only supercritical networks (sigma > 1) have
    self-sustained activity' (Fig. 1B and the inset of Fig. 2A)."""
    n = 20_000
    g = unde.graphs.erdos_renyi(n, 10.0, seed=3)
    below = unde.ensemble("PM-122", g, sigma=0.8, n=20, initial=200, seed=1, max_steps=1000)
    assert np.all(below.stop_reasons == "absorbed")
    assert np.all(below.scalars["final_resting"] == n)
    above = unde.simulate("PM-122", g, sigma=1.5, initial=200, seed=1, max_steps=1000)
    assert above.stop_reason == "step-limit"
    late = float(above.series["excited"][-200:].mean()) / n
    # the level of the self-sustained activity is the non-zero solution of Eq. 3 (inset of
    # Fig. 2A); the formula is approximate, so 10 % is allowed, as in the test above
    assert late == pytest.approx(analytic.excitable_response(1.5, 0.0, 10.0, 5), rel=0.10)
