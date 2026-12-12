"""Verification of engine E1 imitation rules: q-voter (PM-105), noisy voter
(PM-109) and zealot voter (PM-174).

Sources, typed from the papers and independent of the engine:

* Castellano, Muñoz, Pastor-Satorras, "Nonlinear q-voter model", Phys. Rev. E
  80, 041129 (2009): update rule (i)-(v) of Sec. II and Eqs. 1-29.
* Starnini et al., "Opinion dynamics: Statistical physics and beyond",
  arXiv:2507.11521v2: Sec. V.A.2.d (rates w±, Eqs. 18-19), Table II, Fig. 9.
* Mobilia, "Does a single zealot affect an infinite group of voters?", Phys.
  Rev. Lett. 91, 028701 (2003), arXiv:cond-mat/0304670v2: Eqs. 1, 3, 9, 11,
  17, 19 and the values printed after Eq. 19.

Three kinds of check: (a) the simulated process on a small network against the
exact Markov chain over all its configurations, built here from the papers'
rules by enumeration; (b) the simulated process against closed-form results of
the sources that are exact for finite systems; (c) the formulas in
:mod:`unde.analytic` against numbers and equations printed in the sources.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from conftest import P_MIN, Z, chi_square_p, sem
from scipy.linalg import expm, solve_banded

import unde
from unde import analytic
from unde.engines import engine_for
from unde.engines.rng import derive_seeds
from unde.run.config import InitSpec, StopSpec
from unde.substrates import StaticGraph, complete, ring

# an asymmetric 5-node network: a triangle with a two-node tail
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
N5 = 5
NBRS: list[list[int]] = [[] for _ in range(N5)]
for _a, _b in EDGES:
    NBRS[_a].append(_b)
    NBRS[_b].append(_a)
START = (1, 0, 0, 1, 0)  # opinion of nodes 0..4; 1 is the second state
RUNS = 40_000


def _small_graph() -> StaticGraph:
    return StaticGraph.from_edges(N5, [a for a, _ in EDGES], [b for _, b in EDGES])


def _index(config: tuple[int, ...]) -> int:
    return sum(s << i for i, s in enumerate(config))


CONFIGS = sorted(itertools.product((0, 1), repeat=N5), key=_index)


def _flipped(config: tuple[int, ...], v: int) -> int:
    return _index(config) ^ (1 << v)


def _literal_flip_probability(config: tuple[int, ...], v: int, q: int, e: float) -> float:
    """Rule (ii)-(iv) of Castellano et al.: draw q neighbours of v with
    repetition; if they agree v takes their opinion, otherwise v flips with
    probability e.  Every ordered q-tuple of neighbours is enumerated."""
    total = 0.0
    draws = list(itertools.product(NBRS[v], repeat=q))
    for draw in draws:
        seen = {config[u] for u in draw}
        if len(seen) == 1:
            total += 1.0 if seen != {config[v]} else 0.0
        else:
            total += e
    return total / len(draws)


def _sequential_matrix(q: int, e: float) -> np.ndarray:
    """One elementary step of the q-voter model: a node chosen uniformly."""
    p = np.zeros((2 ** N5, 2 ** N5))
    for c in CONFIGS:
        i = _index(c)
        for v in range(N5):
            p[i, _flipped(c, v)] += _literal_flip_probability(c, v, q, e) / N5
        p[i, i] = 1.0 - p[i].sum()
    return p


def _generator(copy: float, noise: float, zealots: tuple[int, ...], gamma: float) -> np.ndarray:
    """Continuous time: node v changes at rate copy * (share of its neighbours
    that disagree) + noise, plus gamma if it is a zealot holding the first state."""
    g = np.zeros((2 ** N5, 2 ** N5))
    for c in CONFIGS:
        i = _index(c)
        for v in range(N5):
            share = sum(1 for u in NBRS[v] if c[u] != c[v]) / len(NBRS[v])
            g[i, _flipped(c, v)] += copy * share + noise + (gamma if v in zealots and c[v] == 0 else 0.0)
        g[i, i] = -g[i].sum()
    return g


def _final_configurations(model: str, graph: StaticGraph, params: dict[str, object],
                          start: tuple[int, ...], max_time: float, runs: int, seed: int) -> np.ndarray:
    """The final node states of ``runs`` realisations, one row each."""
    spec = unde.models.get(model)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, graph, spec.resolve_params(dict(params)))
    init = InitSpec(mode="nodes", nodes=[i for i, s in enumerate(start) if s])
    out = np.empty((runs, graph.n_nodes), np.int8)
    for k, s in enumerate(derive_seeds(seed, runs)):
        state = engine.initialise(compiled, init, int(s))
        why = engine.advance(state, StopSpec(max_time=max_time))
        assert why in ("time-limit", "absorbed")
        out[k] = state.codes
    return out


def _histogram(finals: np.ndarray) -> np.ndarray:
    codes = finals.astype(np.int64) @ (1 << np.arange(finals.shape[1]))
    return np.bincount(codes, minlength=2 ** finals.shape[1])


# ====================================================================== q-voter
@pytest.mark.parametrize("q", [1, 2, 3, 4])
def test_flip_probability_is_the_rule_of_drawing_q_neighbours(q: int) -> None:
    """Eq. 1 of Castellano et al. against the enumeration of all ordered
    q-tuples of neighbours, for every configuration of the small network."""
    e = 0.3
    for c in CONFIGS:
        for v in range(N5):
            x = sum(1 for u in NBRS[v] if c[u] != c[v]) / len(NBRS[v])
            assert float(analytic.imitation_flip_probability(x, q, e)) == pytest.approx(
                _literal_flip_probability(c, v, q, e), abs=1e-12)
    # q = 1 is the voter model whatever e; q = 2 with e = 1/2 as well (Sec. III.A)
    x = np.linspace(0, 1, 11)
    assert np.allclose(analytic.imitation_flip_probability(x, 1, 0.9), x)
    assert np.allclose(analytic.imitation_flip_probability(x, 2, 0.5), x)


@pytest.mark.parametrize(("q", "e", "steps"), [(2, 0.3, 12), (3, 0.1, 17), (1, 0.0, 9)])
def test_q_voter_small_network_matches_exact_markov_chain(q: int, e: float, steps: int) -> None:
    """Distribution over all 32 configurations after a number of elementary
    steps (time = steps / N), against the transition matrix built from the
    paper's literal rule."""
    exact = np.linalg.matrix_power(_sequential_matrix(q, e), steps)[_index(START)]
    finals = _final_configurations("PM-105", _small_graph(), {"q": q, "epsilon": e}, START,
                                   steps / N5, RUNS, seed=11 + q)
    assert chi_square_p(_histogram(finals), exact) > P_MIN
    up = finals.sum(axis=1)
    mean = float(exact @ np.array([sum(c) for c in CONFIGS]))
    assert abs(up.mean() - mean) < Z * sem(up)


def test_q_voter_mean_field_formulas_match_the_paper() -> None:
    """Our Eqs. 8, 9, 20-23 against the special cases the paper prints."""
    x = np.linspace(0.01, 0.99, 99)
    for e in (0.0, 0.2, 0.7):
        # Eqs. 12-14: the drift for q = 2, 3, 4
        assert np.allclose(analytic.q_voter_drift(x, 2, e), (-1 + 2 * e) * (1 - x) * x * (1 - 2 * x))
        assert np.allclose(analytic.q_voter_drift(x, 3, e), (-1 + 3 * e) * (1 - x) * x * (1 - 2 * x))
        assert np.allclose(analytic.q_voter_drift(x, 4, e),
                           (1 - x) * x * (1 - 2 * x) * (-1 + 4 * e + x * (1 - x) * (1 - 2 * e)))
        # Eq. 24
        a, b = analytic.q_voter_langevin_coefficients(4, e)
        assert a == pytest.approx((3 - 14 * e) / 8) and b == pytest.approx((2 * e - 1) / 8)
        # q = 2 and q = 3: b = 0, a = 1/2 - e and (1 - 3e)/2 (text after Eq. 21)
        assert analytic.q_voter_langevin_coefficients(2, e) == pytest.approx((0.5 - e, 0.0))
        assert analytic.q_voter_langevin_coefficients(3, e) == pytest.approx(((1 - 3 * e) / 2, 0.0))
    # the voter model: no drift, D = 2x(1 - x)/N (text after Eq. 11)
    assert np.allclose(analytic.q_voter_drift(x, 1, 0.4), 0.0)
    assert np.allclose(analytic.q_voter_diffusion(x, 1, 0.4, 50), 2 * x * (1 - x) / 50)
    # Eqs. 20-21 are the expansion of Eq. 8 in the magnetisation phi = 2x - 1:
    # d(phi)/dt = 2 v(x) = (1 - phi^2)(a phi - b phi^3 + ...), also for q that is not whole
    h = 0.02
    for q in (1.5, 2.0, 2.5, 3.0, 4.0, 5.5):
        for e in (0.1, 0.4):
            def g(phi: float, q: float = q, e: float = e) -> float:
                return 2.0 * float(analytic.q_voter_drift((1 + phi) / 2, q, e)) / (1 - phi * phi)
            a, b = analytic.q_voter_langevin_coefficients(q, e)
            first = (8 * (g(h) - g(-h)) - (g(2 * h) - g(-2 * h))) / (12 * h)
            third = (g(2 * h) - 2 * g(h) + 2 * g(-h) - g(-2 * h)) / (2 * h ** 3)
            assert first == pytest.approx(a, abs=1e-5)
            assert -third / 6 == pytest.approx(b, abs=2e-3)
    # Eqs. 22-24: e1 = 3/14 and e2 = 1/4 at q = 4; they are where a = 0 and a = b
    assert analytic.q_voter_transition_points(4) == pytest.approx((3 / 14, 1 / 4))
    for q in (1.5, 2.5, 4.0, 6.0):
        e1, e2 = analytic.q_voter_transition_points(q)
        assert analytic.q_voter_langevin_coefficients(q, e1)[0] == pytest.approx(0.0, abs=1e-12)
        a, b = analytic.q_voter_langevin_coefficients(q, e2)
        assert a == pytest.approx(b, abs=1e-12)
        # Fig. 2 and the text: e1 > e2 for 2 < q < 3, e1 < e2 for 1 < q < 2 and q > 3
        assert (e1 > e2) == (2 < q < 3)
    # voter points: q = 2 at e = 1/2 and q = 3 at e = 1/3, where both vanish
    assert analytic.q_voter_transition_points(2)[0] == pytest.approx(1 / 2)
    assert analytic.q_voter_transition_points(3) == pytest.approx((1 / 3, 1 / 3))
    # Eqs. 26-27: drift and diffusion at q = 4, e = 3/14
    assert np.allclose(analytic.q_voter_drift(x, 4, 3 / 14), -(1 - x) * x * (1 - 2 * x) ** 3 / 7)
    assert np.allclose(analytic.q_voter_diffusion(x, 4, 3 / 14, 80),
                       (1 - x) * x * (24 * x * x - 24 * x + 13) / (7 * 80))
    # Eq. 29 (one dimension): p1 = 2^-q + e (1 - 2^(1-q)) is f(1/2, q), and gamma = 2 at e = 1/2
    for q in (2, 3, 5):
        assert float(analytic.imitation_flip_probability(0.5, q, 0.3)) == pytest.approx(
            2.0 ** -q + 0.3 * (1 - 2.0 ** (1 - q)))
        assert 1 / float(analytic.imitation_flip_probability(0.5, q, 0.5)) == pytest.approx(2.0)


def _complete_network_chain(n: int, q: float, e: float, self_included: bool) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities per elementary step that the number k of +1 nodes on a
    fully connected network goes up or down.  A -1 node sees k disagreeing
    nodes among its n - 1 neighbours; with ``self_included`` the fraction is
    taken as k / n, the simplification of the paper's Eqs. 2-3."""
    k = np.arange(n + 1)
    around = n if self_included else n - 1
    up = (n - k) / n * analytic.imitation_flip_probability(np.minimum(k / around, 1.0), q, e)
    down = k / n * analytic.imitation_flip_probability(np.minimum((n - k) / around, 1.0), q, e)
    return up, down


def _exit_probability(up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """P(reach k = n before k = 0) from every k, for a birth-death chain."""
    n = up.size - 1
    log_ratio = np.concatenate([[0.0], np.cumsum(np.log(down[1:n]) - np.log(up[1:n]))])
    w = np.exp(log_ratio - log_ratio.max())
    c = np.concatenate([[0.0], np.cumsum(w)])
    return np.asarray(c / c[-1])


def _mean_absorption_time(up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Mean time to reach k = 0 or k = n, each elementary step lasting 1/n."""
    n = up.size - 1
    # up[k] (T[k+1] - T[k]) + down[k] (T[k-1] - T[k]) = -1/n for 0 < k < n, T[0] = T[n] = 0
    band = np.zeros((3, n - 1))
    band[0, 1:] = up[1:n - 1]
    band[1] = -(up[1:n] + down[1:n])
    band[2, :-1] = down[2:n]
    return np.concatenate([[0.0], solve_banded((1, 1), band, -np.ones(n - 1) / n), [0.0]])


def test_q_voter_exit_probability_formula_eq28() -> None:
    """Eq. 28 as printed equals the general solution of Eq. 10, and both equal
    the exact exit probability of the chain of the paper's Eqs. 2-3 (x = k/N)."""
    xs = np.array([0.1, 0.3, 0.4, 0.45, 0.5, 0.7])
    for n in (100, 1000, 10_000):
        printed = analytic.q_voter_exit_probability_q4(xs, n)
        assert np.allclose(analytic.q_voter_exit_probability(xs, 4, 3 / 14, n), printed, rtol=1e-3, atol=1e-9)
        # Eq. 28 is a diffusion approximation of that chain: the two agree to four decimals
        # (largest difference found 2.8e-5, at N = 100 and x = 0.1; in the far tail, where E is of
        # order 1e-6, the relative difference is about half a percent)
        exact = _exit_probability(*_complete_network_chain(n, 4, 3 / 14, self_included=True))
        assert np.abs(exact[np.round(xs * n).astype(int)] - printed).max() < 5e-5
    # Fig. 4: the curve steepens at x = 1/2 as N grows
    slopes = [float(np.diff(analytic.q_voter_exit_probability_q4(np.array([0.49, 0.51]), n))[0])
              for n in (100, 1000, 10_000, 100_000)]
    assert slopes == sorted(slopes) and slopes[-1] > 5 * slopes[0]
    # the voter model, q = 1: E(x) = x (text after Eq. 11)
    assert np.allclose(analytic.q_voter_exit_probability(xs, 1, 0.3, 500), xs, atol=1e-6)


@pytest.mark.parametrize(("n", "e"), [(100, 3 / 14), (100, 0.15), (200, 3 / 14)])
def test_q_voter_on_complete_network_matches_exact_chain(n: int, e: float) -> None:
    """q = 4 on a fully connected network (the setting of Figs. 3 and 4): the
    share of runs that end with everyone +1 and the mean time to consensus,
    against the exact birth-death chain for the number of +1 nodes."""
    up, down = _complete_network_chain(n, 4, e, self_included=False)
    exit_p, mean_t = _exit_probability(up, down), _mean_absorption_time(up, down)
    g = complete(n)
    runs = 2000
    for x0 in (0.3, 0.45, 0.5):
        k0 = round(x0 * n)
        ens = unde.ensemble("PM-105", g, q=4, epsilon=e, initial=k0, n=runs, seed=round(1000 * x0))
        assert set(ens.stop_reasons) == {"absorbed"}
        won = ens.scalars["all_+1"]
        assert np.all(won + ens.scalars["all_-1"] == 1)
        p = exit_p[k0]
        assert abs(won.mean() - p) < Z * math.sqrt(p * (1 - p) / runs)
        t = ens.scalars["absorbed_time"]
        assert abs(t.mean() - mean_t[k0]) < Z * sem(t)


def test_q_voter_consensus_time_growth_of_fig3() -> None:
    """Fig. 3 and Sec. III.C, from the exact chain on a fully connected
    network with q = 4: the mean consensus time from x = 1/2 grows like N^1/2 at
    e = 3/14, logarithmically below it and exponentially above 1/4."""
    def time_from_half(n: int, e: float) -> float:
        return float(_mean_absorption_time(*_complete_network_chain(n, 4, e, self_included=False))[n // 2])

    sizes = (400, 1600, 6400)
    critical = [time_from_half(n, 3 / 14) for n in sizes]
    slopes = np.diff(np.log(critical)) / math.log(4)
    assert np.all(np.abs(slopes - 0.5) < 0.03)
    ordered = [time_from_half(n, 0.15) for n in sizes]
    steps = np.diff(ordered)  # equal increments per factor of 4 in N: logarithmic growth
    assert abs(steps[1] / steps[0] - 1) < 0.05
    disordered = [time_from_half(n, 0.35) for n in (40, 80, 160)]
    assert disordered[1] / disordered[0] > 20 and disordered[2] / disordered[1] > 400


def test_q_equal_to_one_is_the_voter_model() -> None:
    """For q = 1 the model is the voter model for any e (Sec. II): on a network
    whose nodes all have the same degree the probability of ending with
    everyone +1 is the initial share of +1 nodes."""
    runs = 4000
    for g, k0, e in ((ring(30), 9, 0.7), (complete(25), 15, 0.2)):
        ens = unde.ensemble("PM-105", g, q=1, epsilon=e, initial=k0, n=runs, seed=5)
        p = k0 / g.n_nodes
        assert abs(ens.scalars["all_+1"].mean() - p) < Z * math.sqrt(p * (1 - p) / runs)
        assert set(ens.stop_reasons) == {"absorbed"}


# ================================================================== noisy voter
def test_noisy_voter_small_network_matches_exact_markov_chain() -> None:
    """Distribution over all 32 configurations at time T on a network whose
    nodes differ in degree, against exp(QT) with Q built from Table II of the
    review: a node flips at rate noise + copy * (share of disagreeing neighbours)."""
    copy, noise, t_end = 1.3, 0.4, 1.7
    exact = expm(_generator(copy, noise, (), 0.0) * t_end)[_index(START)]
    finals = _final_configurations("PM-109", _small_graph(), {"copy_rate": copy, "noise_rate": noise},
                                   START, t_end, RUNS, seed=21)
    assert chi_square_p(_histogram(finals), exact) > P_MIN
    # Table II in its own symbols: F = Q + (1 - 2Q) m/k is copy rate 1 - 2Q, noise rate Q
    big_q = 0.15
    exact = expm(_generator(1 - 2 * big_q, big_q, (), 0.0) * 2.5)[_index(START)]
    finals = _final_configurations("PM-109", _small_graph(),
                                   {"copy_rate": 1 - 2 * big_q, "noise_rate": big_q}, START, 2.5, RUNS, seed=22)
    assert chi_square_p(_histogram(finals), exact) > P_MIN


def test_noisy_voter_mean_follows_eq19() -> None:
    """Eq. 19 of the review, dx/dt = noise (1 - 2x): exact for the mean on a
    network whose nodes all have the same degree, whatever the copy rate."""
    runs = 3000
    for g, copy in ((complete(40), 1.0), (ring(60), 2.5)):
        n = g.n_nodes
        k0 = round(0.9 * n)
        for noise, t_end in ((0.05, 3.0), (0.05, 12.0), (0.3, 4.0)):
            ens = unde.ensemble("PM-109", g, copy_rate=copy, noise_rate=noise, initial=k0, n=runs,
                                max_time=t_end, seed=31)
            up = ens.scalars["final_1"]
            want = n * float(analytic.noisy_voter_mean_fraction(t_end, k0 / n, noise))
            assert abs(up.mean() - want) < Z * sem(up)
            assert set(ens.stop_reasons) == {"time-limit"}
    # the same mean from the linear equations for the node means, on the irregular small network
    s = analytic.voter_mean_opinion(_small_graph(), 1.7, 2 * np.array(START) - 1.0, copy_rate=1.3, noise=0.4)
    exact = expm(_generator(1.3, 0.4, (), 0.0) * 1.7)[_index(START)]
    assert np.allclose(s, 2 * exact @ np.array(CONFIGS) - 1.0, atol=1e-10)


def _all_to_all_generator(n: int, noise: float) -> np.ndarray:
    """Sec. V.A.2.d: k -> k + 1 at rate k(n - k)/n + noise (n - k), k -> k - 1
    at rate k(n - k)/n + noise k."""
    k = np.arange(n + 1)
    up = k * (n - k) / n + noise * (n - k)
    down = k * (n - k) / n + noise * k
    g = np.diag(up[:-1], 1) + np.diag(down[1:], -1)
    return np.asarray(g - np.diag(g.sum(axis=1)))


def test_noisy_voter_stationary_distribution_formulas() -> None:
    """The exact stationary distribution of the review's all-to-all rates, the
    transition at noise * N = 1 and the Fokker-Planck density of Eq. 18."""
    n = 500
    x = np.arange(n + 1) / n
    for noise in (1 / 2000, 1 / 500, 1 / 50):
        pk = analytic.noisy_voter_stationary_counts(n, noise)
        assert pk.sum() == pytest.approx(1.0)
        # it is stationary: the flow k -> k + 1 balances the flow k + 1 -> k for every k
        gen = _all_to_all_generator(n, noise)
        k = np.arange(n)
        assert np.allclose(pk[k] * gen[k, k + 1], pk[k + 1] * gen[k + 1, k], rtol=1e-9, atol=0.0)
        dens = analytic.noisy_voter_stationary_density(x, noise, n)
        mid = slice(n // 10, n - n // 10 + 1)
        if noise * n < 1:      # Fig. 9(b): two peaks, at the two consensus states
            assert pk.argmax() in (0, n) and pk[n // 2] == pk.min()
            assert dens[0] > dens[n // 2] == dens.min()
        elif noise * n > 1:    # Fig. 9(d): one peak, at one half
            assert pk.argmax() == n // 2 and dens.argmax() == n // 2
        else:                  # exactly flat at the transition point of Eq. 18
            assert np.allclose(pk, 1 / (n + 1)) and np.allclose(dens, 1.0)
        # Eq. 18 gives the shape of the exact distribution away from the ends
        assert np.allclose(dens[mid] / dens[n // 2], pk[mid] / pk[n // 2], rtol=0.01)
    # for noise * N well above 1 hardly any weight is near the ends, and Eq. 18 is
    # accurate in absolute terms too
    pk = analytic.noisy_voter_stationary_counts(n, 1 / 50)
    dens = analytic.noisy_voter_stationary_density(x, 1 / 50, n) / n
    assert np.abs(dens - pk).max() < 0.01 * pk.max()


@pytest.mark.parametrize(("noise", "t_end", "runs"), [(1 / 50, 150.0, 300), (1 / 2000, 800.0, 200)])
def test_noisy_voter_two_regimes_of_fig9(noise: float, t_end: float, runs: int) -> None:
    """Fig. 9 of the review: N = 500 with all-to-all interaction, noise 1/50
    (both opinions coexist) and 1/2000 (the population sits near one consensus
    or the other).  The number of agents in opinion 1 at time ``t_end``, from
    half and half, against the exact distribution exp(Q t) of the rates of
    Sec. V.A.2.d.  With copy rate (N - 1)/N the complete network has exactly
    those rates."""
    n = 500
    exact = expm(_all_to_all_generator(n, noise) * t_end)[n // 2]
    ens = unde.ensemble("PM-109", complete(n), copy_rate=(n - 1) / n, noise_rate=noise,
                        initial=n // 2, n=runs, max_time=t_end, seed=41)
    up = ens.scalars["final_1"]
    edges = np.array([0, 25, 100, 175, 225, 276, 326, 401, 476, 501])
    observed = np.histogram(up, bins=edges)[0]
    expected = np.add.reduceat(exact, edges[:-1])
    assert chi_square_p(observed, expected) > P_MIN
    mean = exact @ np.arange(n + 1)
    assert mean == pytest.approx(n / 2) and abs(up.mean() - n / 2) < Z * sem(up)
    # the two regimes: at most a tenth of the runs, or most of them, are far from one half,
    # and the most likely count is one half, or all or nothing with one half the least likely
    far = float(np.mean(np.abs(up - n / 2) > 150))
    far_exact = float(exact[:100].sum() + exact[401:].sum())
    assert abs(far - far_exact) < Z * math.sqrt(far_exact * (1 - far_exact) / runs)
    if noise * n > 1:
        assert far_exact < 0.1 and exact.argmax() == n // 2
    else:
        assert far_exact > 0.5 and exact.argmax() in (0, n) and exact.argmin() == n // 2


# ================================================================= zealot voter
@pytest.mark.parametrize("zealots", [(1,), (0, 4)])
def test_zealot_small_network_matches_exact_markov_chain(zealots: tuple[int, ...]) -> None:
    """Distribution over all 32 configurations at time T against exp(QT), Q
    built from Mobilia's Eq. 1: voter copying for everyone, and a zealot
    holding -1 also switches to +1 at rate gamma."""
    copy, gamma, t_end = 1.1, 0.8, 1.7
    exact = expm(_generator(copy, 0.0, zealots, gamma) * t_end)[_index(START)]
    finals = _final_configurations("PM-174", _small_graph(),
                                   {"copy_rate": copy, "zealot_rate": gamma, "zealots": list(zealots)},
                                   START, t_end, RUNS, seed=51 + len(zealots))
    assert chi_square_p(_histogram(finals), exact) > P_MIN
    s = analytic.voter_mean_opinion(_small_graph(), t_end, 2 * np.array(START) - 1.0, copy_rate=copy,
                                    biased=zealots, bias_rate=gamma)
    assert np.allclose(s, 2 * exact @ np.array(CONFIGS) - 1.0, atol=1e-10)


def test_zealot_local_magnetisation_follows_eq3() -> None:
    """Mobilia's Eq. 3 on a periodic chain of 41 sites with the zealot at site
    0: dS_r/dt = beta (S_r-1 - 2 S_r + S_r+1) - gamma (S_0 - 1) delta_r0, from a
    random start with as many +1 as -1 as possible.  Mean opinion of every site,
    and total magnetisation, at two times."""
    n, beta, gamma, runs = 41, 1.0, 2.0, 5000
    g = ring(n)
    k0 = 20
    lap = np.zeros((n, n))
    for r in range(n):
        lap[r, r] -= 2 * beta
        lap[r, (r - 1) % n] += beta
        lap[r, (r + 1) % n] += beta
    lap[0, 0] -= gamma
    source = np.zeros(n)
    source[0] = gamma
    spec = unde.models.get("PM-174")
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params({"copy_rate": 2 * beta, "zealot_rate": gamma}))
    for t_end, seed in ((2.0, 61), (8.0, 62)):
        # S(t) = S* + exp(Lt)(S(0) - S*), S* = 1 the stationary solution of Eq. 3
        want = 1.0 + expm(lap * t_end) @ (np.full(n, 2 * k0 / n - 1.0) - 1.0)
        assert np.allclose(lap @ np.ones(n) + source, 0.0)
        total = np.zeros(n)
        totals = np.empty(runs)
        for k, s in enumerate(derive_seeds(seed, runs)):
            state = engine.initialise(compiled, InitSpec(mode="random", count=k0), int(s))
            engine.advance(state, StopSpec(max_time=t_end))
            sigma = 2.0 * state.codes - 1.0
            total += sigma
            totals[k] = sigma.sum()
        mean = total / runs
        se = np.sqrt((1 - want ** 2) / runs)
        assert np.all(np.abs(mean - want) < Z * se)
        assert abs(totals.mean() - want.sum()) < Z * sem(totals)
        # the library's solver gives the same numbers
        assert np.allclose(analytic.voter_mean_opinion(g, t_end, 2 * k0 / n - 1.0, copy_rate=2 * beta,
                                                       biased=[0], bias_rate=gamma), want, atol=1e-9)


def test_zealot_one_dimensional_asymptotics_eq9_eq11() -> None:
    """Eqs. 9 and 11: S_r(t) = 1 - (r + 2 beta/gamma)/sqrt(pi beta t) at long
    times on an infinite chain from zero magnetisation.  Checked against the
    exact solution of Eq. 3 on a ring far larger than sqrt(beta t); the
    relative difference shrinks as the time grows, as an asymptotic form should."""
    beta, gamma = 1.0, 1.0
    g = ring(2001)
    r = np.arange(6)
    gaps = []
    for bt in (100.0, 400.0, 1600.0):
        exact = analytic.voter_mean_opinion(g, bt / beta, 0.0, copy_rate=2 * beta, biased=[0], bias_rate=gamma)
        formula = analytic.zealot_magnetization_1d(r, bt / beta, beta, gamma)
        gaps.append(float(np.max(np.abs((1 - formula) / (1 - exact[r]) - 1))))
    assert gaps[0] < 0.06 and gaps[1] < 0.03 and gaps[2] < 0.015
    assert gaps[0] > gaps[1] > gaps[2]
    # a different zealot strength changes only the offset 2 beta/gamma (Eq. 11)
    exact = analytic.voter_mean_opinion(g, 1600.0, 0.0, copy_rate=2 * beta, biased=[0], bias_rate=4.0)
    formula = analytic.zealot_magnetization_1d(r, 1600.0, beta, 4.0)
    assert np.max(np.abs((1 - formula) / (1 - exact[r]) - 1)) < 0.015
    # Eq. 20: the total magnetisation grows as (beta t)^1/2 in one dimension.  The paper's
    # M(t) = M(0) + gamma * integral of [1 - S_0] with Eq. 9 for S_0 gives the growth between two
    # late times as 4 sqrt(beta/pi) (sqrt(t2) - sqrt(t1)).
    m = [float(analytic.voter_mean_opinion(g, bt, 0.0, copy_rate=2 * beta, biased=[0], bias_rate=gamma).sum())
         for bt in (400.0, 1600.0)]
    assert m[1] - m[0] == pytest.approx(4 * math.sqrt(beta / math.pi) * (40.0 - 20.0), rel=0.01)


def test_zealot_three_dimensional_values_printed_in_the_paper() -> None:
    """The stationary magnetisation on the infinite cubic lattice: the numbers
    printed after Eq. 19 for gamma = 2 beta, and the closed form at the zealot."""
    beta = 0.7
    gamma = 2 * beta
    g0 = analytic.cubic_lattice_green((0, 0, 0))
    assert g0 == pytest.approx(0.505462, abs=1e-6)
    # the closed form of g0 against its own defining integral
    from scipy.integrate import quad
    from scipy.special import ive
    body = quad(lambda u: float(ive(0, u) ** 3), 0, 400, limit=2000)[0]
    assert body + (2 * math.pi) ** -1.5 * (2 / 20 + 0.25 * 400 ** -1.5) == pytest.approx(g0, abs=1e-7)
    assert analytic.zealot_stationary_magnetization_3d((0, 0, 0), beta, gamma) == pytest.approx(
        gamma * g0 / (2 * beta + gamma * g0))
    assert round(analytic.zealot_stationary_magnetization_3d((3, 1, 0), beta, gamma), 4) == 0.0339
    assert round(analytic.zealot_stationary_magnetization_3d((3, 1, 1), beta, gamma), 4) == 0.0319
    assert round(analytic.zealot_stationary_magnetization_3d_continuum(math.sqrt(10), beta, gamma), 4) == 0.0334
    assert round(analytic.zealot_stationary_magnetization_3d_continuum(math.sqrt(11), beta, gamma), 4) == 0.0319
    # the lattice function is symmetric under permutations and sign changes of r
    assert analytic.cubic_lattice_green((1, -3, 0)) == pytest.approx(analytic.cubic_lattice_green((3, 1, 0)))
