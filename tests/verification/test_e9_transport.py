"""Verification of the transport models of engine E9: the exclusion process
(PM-040, Derrida 1998), the zero-range process (PM-039, Evans & Hanney 2005)
and the loss network (PM-282, Kelly 1991).

Two kinds of check.  Deterministic ones compare the closed forms of the
sources (in :mod:`unde.analytic`) with the stationary distribution of the
Markov chain of a small system, which each test builds from the model's
definition and solves by linear algebra, independently of the engine and of
the closed forms.  Statistical ones compare simulated long-run averages with
those exact values.

Stationary averages are estimated from independent replications (separate
runs with separate random streams); the standard error of a mean is the
standard deviation across replications divided by the square root of their
number, which is valid whatever the correlation inside a run.  Unless a
docstring says otherwise a statistical check passes when the difference is
below four standard errors.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable

import numpy as np

from unde import analytic, ensemble, simulate
from unde.engines.e9_transport import hop_weights
from unde.substrates import StaticGraph, complete, path, ring

Z = 4.0
State = tuple[int, ...]


def _se(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1) / np.sqrt(x.shape[0]))


def _close(x: np.ndarray, exact: float, what: object) -> None:
    assert abs(float(x.mean()) - exact) < Z * _se(x), (what, float(x.mean()), exact, _se(x))


def _stationary(states: list[State], moves: Callable[[State], Iterable[tuple[State, float]]]) -> np.ndarray:
    """Stationary distribution of a continuous-time Markov chain given by its
    states and, for each state, the states it jumps to with their rates."""
    index = {s: k for k, s in enumerate(states)}
    q = np.zeros((len(states), len(states)))
    for s in states:
        for target, rate in moves(s):
            q[index[target], index[s]] += rate
            q[index[s], index[s]] -= rate
    q[-1, :] = 1.0
    rhs = np.zeros(len(states))
    rhs[-1] = 1.0
    return np.asarray(np.linalg.solve(q, rhs))


# ============================================================ exclusion process
def _open_chain(n: int, alpha: float, beta: float) -> tuple[list[State], np.ndarray]:
    """Derrida (1998), Sec. 3: hop right at rate 1 into an empty site, enter
    site 1 at rate alpha if empty, leave site N at rate beta."""
    def moves(s: State) -> Iterable[tuple[State, float]]:
        if s[0] == 0:
            yield (1, *s[1:]), alpha
        if s[-1] == 1:
            yield (*s[:-1], 0), beta
        for i in range(n - 1):
            if s[i] == 1 and s[i + 1] == 0:
                yield (*s[:i], 0, 1, *s[i + 2:]), 1.0

    states = list(itertools.product((0, 1), repeat=n))
    return states, _stationary(states, moves)


def test_tasep_matrix_product_matches_master_equation() -> None:
    """The matrix-product results of Derrida (1998) against the Markov chain of
    short open chains: the density profile (Eq. 27, evaluated from the algebra
    of Eqs. 18-20), the normalisation (Eq. 30) through the current
    Z_{N-1}/Z_N, and on the line alpha + beta = 1 the product measure of
    density alpha (Eqs. 34-35).  Includes alpha = beta, where Eq. 30 as printed
    is 0/0 and its limit is used.  Deterministic, to rounding."""
    for n, alpha, beta in [(1, 0.3, 0.7), (2, 0.5, 0.5), (4, 0.6, 0.3), (5, 0.3, 0.3), (6, 1.0, 1.0),
                           (7, 0.2, 0.9), (8, 0.8, 0.2), (8, 1.7, 0.4)]:
        states, p = _open_chain(n, alpha, beta)
        occupation = np.asarray(states, float).T @ p
        current = alpha * (1.0 - occupation[0])
        profile, j = analytic.tasep_open_profile(n, alpha, beta)
        assert np.allclose(profile, occupation, rtol=0, atol=1e-12), (n, alpha, beta)
        assert abs(j - current) < 1e-12
        ratio = (analytic.tasep_open_normalisation(n - 1, alpha, beta)
                 / analytic.tasep_open_normalisation(n, alpha, beta))
        assert abs(ratio - current) < 1e-12, (n, alpha, beta)
        assert abs(beta * occupation[-1] - current) < 1e-12  # Eq. 15 in the steady state
        if abs(alpha + beta - 1.0) < 1e-12:
            product = np.array([np.prod([alpha if t else 1 - alpha for t in s]) for s in states])
            assert np.allclose(p, product, rtol=0, atol=1e-12)


def test_tasep_open_chain_matches_master_equation() -> None:
    """Simulated long-run averages of a chain of 4 sites (alpha = 0.6,
    beta = 0.3) against its 16-state Markov chain: current, mean density and
    the occupation of the first, second and last site.  40 replications of
    5,000 time units after a warm-up of 100; and the full profile from the
    per-site averages of 20 single runs."""
    n, alpha, beta = 4, 0.6, 0.3
    states, p = _open_chain(n, alpha, beta)
    occupation = np.asarray(states, float).T @ p
    params = {"sites": n, "alpha": alpha, "beta": beta, "warmup": 100.0}
    e = ensemble("PM-040", params=params, max_time=5_100.0, n=40, seed=11)
    exact = {"current": alpha * (1 - occupation[0]), "mean_density": occupation.mean(),
             "mean_density_first_site": occupation[0], "mean_density_centre_site": occupation[1],
             "mean_density_last_site": occupation[3]}
    for name, value in exact.items():
        _close(e.scalars[name], float(value), name)
    assert _se(e.scalars["current"]) < 0.005 * exact["current"]  # the check is sharp
    assert np.all(np.isnan(e.scalars["velocity"]))  # defined on a ring only
    runs = np.array([simulate("PM-040", params=params, max_time=5_100.0, seed=12, realisation=k)
                     .events["mean_occupation"] for k in range(20)])
    for i in range(n):
        _close(runs[:, i], float(occupation[i]), f"site {i + 1}")


def test_tasep_ring_velocity_and_uniform_measure() -> None:
    """On a ring all configurations are equally likely (Derrida 1998, Eq. 8)
    and a particle makes v = (N - P)/(N - 1) hops per unit time (Eq. 10).
    Deterministic part: the Markov chain of 3 particles on 6 sites has the
    uniform distribution and that velocity.  Statistical part: 40 replications
    of 12 sites and 5 particles for 4,000 time units; velocity, current
    v P/N, and the occupation of single sites (P/N, also from Eq. 8)."""
    n, parts = 6, 3
    states = [s for s in itertools.product((0, 1), repeat=n) if sum(s) == parts]

    def moves(s: State) -> Iterable[tuple[State, float]]:
        for i in range(n):
            j = (i + 1) % n
            if s[i] == 1 and s[j] == 0:
                t = list(s)
                t[i], t[j] = 0, 1
                yield tuple(t), 1.0

    p = _stationary(states, moves)
    assert np.allclose(p, 1.0 / math.comb(n, parts), rtol=0, atol=1e-13)
    hops = sum(p[k] * sum(1 for i in range(n) if s[i] == 1 and s[(i + 1) % n] == 0)
               for k, s in enumerate(states))
    assert abs(hops / parts - analytic.tasep_ring_velocity(n, parts)) < 1e-12

    n, parts = 12, 5
    e = ensemble("PM-040", params={"sites": n, "boundary": "ring", "particles": parts},
                 max_time=4_000.0, n=40, seed=13)
    v = analytic.tasep_ring_velocity(n, parts)
    _close(e.scalars["velocity"], v, "velocity")
    _close(e.scalars["current"], v * parts / n, "current")
    for name in ("mean_density_first_site", "mean_density_centre_site", "mean_density_last_site"):
        _close(e.scalars[name], parts / n, name)
    assert np.all(e.scalars["n_particles"] == parts)
    assert np.allclose(e.scalars["mean_density"], parts / n, rtol=0, atol=1e-12)  # conserved
    assert _se(e.scalars["velocity"]) < 0.005 * v


def test_tasep_ring_diffusion_constant() -> None:
    """Diffusion constant of a tagged particle on a ring, Derrida (1998)
    Eq. 11: D = (2N-3)!/((2P-1)!(2N-2P-1)!) [(P-1)!(N-P)!/(N-1)!]^2, which is
    lim Var(Y_t)/t for the number of hops Y_t of one particle.  Particles
    cannot overtake, so the total number of hops X_t of all P particles
    differs from P Y_t by a bounded amount and Var(X_t)/(P^2 t) has the same
    limit (the source's Eq. 36 uses the same fact).  2,000 independent runs
    of 8 sites and 4 particles to t = 2,000.

    Tolerance: the variance estimated from n runs of a nearly normal quantity
    has relative standard error sqrt(2/(n - 1)) = 3.2 %; the check allows four
    of these.  The bias from the finite run length is of order 1/t relative
    and far below that."""
    n, parts, t_end, runs = 8, 4, 2_000.0, 2_000
    e = ensemble("PM-040", params={"sites": n, "boundary": "ring", "particles": parts},
                 max_time=t_end, n=runs, seed=14)
    moves = e.scalars["moves"].astype(float)
    estimate = moves.var(ddof=1) / (parts**2 * t_end)
    exact = analytic.tasep_ring_diffusion(n, parts)
    assert abs(exact - math.factorial(13) / (math.factorial(7) * math.factorial(7))
               * (math.factorial(3) * math.factorial(4) / math.factorial(7)) ** 2) < 1e-12
    assert abs(estimate / exact - 1.0) < Z * math.sqrt(2.0 / (runs - 1)), (estimate, exact)
    # the mean of the same runs gives the velocity (Eq. 10), far more sharply
    assert abs(moves.mean() / (parts * t_end) - analytic.tasep_ring_velocity(n, parts)) \
        < Z * moves.std(ddof=1) / math.sqrt(runs) / (parts * t_end)


def test_tasep_phases_of_figure_2() -> None:
    """Derrida (1998), Fig. 2: occupation of the central site of a chain of 61
    sites at beta = 0.2, as a function of alpha.  Below alpha = beta the chain
    is in the low-density phase (density alpha, Eq. 32), above it in the
    high-density phase (density 1 - beta, Eq. 33).  Two values of alpha, one
    on each side: the simulated occupation agrees with the exact value for 61
    sites (Eq. 27) within four standard errors, and that exact value is within
    0.002 of the infinite-chain density.  16 replications of 20,000 time
    units after a warm-up of 2,000 from the empty chain; the current is
    checked as well.  (Figure values were not read off the plot.)"""
    n, beta = 61, 0.2
    for seed, alpha, bulk in [(15, 0.1, 0.1), (16, 0.4, 0.8)]:
        profile, current = analytic.tasep_open_profile(n, alpha, beta)
        centre = float(profile[(n - 1) // 2])
        assert abs(centre - bulk) < 0.002
        assert analytic.tasep_open_bulk_density(alpha, beta)[0] == bulk
        e = ensemble("PM-040", params={"sites": n, "alpha": alpha, "beta": beta, "warmup": 2_000.0},
                     max_time=22_000.0, n=16, seed=seed)
        _close(e.scalars["mean_density_centre_site"], centre, ("centre", alpha))
        _close(e.scalars["current"], current, ("current", alpha))
        _close(e.scalars["mean_density_first_site"], float(profile[0]), ("first", alpha))
        _close(e.scalars["mean_density_last_site"], float(profile[-1]), ("last", alpha))
        assert _se(e.scalars["mean_density_centre_site"]) < 0.01
    assert analytic.tasep_open_bulk_density(0.7, 0.9) == (0.5, "maximal current")
    assert abs(analytic.tasep_open_profile(121, 0.7, 0.9)[0][60] - 0.5) < 0.01


# =========================================================== zero-range process
def _compositions(total: int, parts: int) -> list[State]:
    if parts == 1:
        return [(total,)]
    return [(k, *rest) for k in range(total + 1) for rest in _compositions(total - k, parts - 1)]


def _zrp_chain(graph: StaticGraph, total: int, b: float) -> tuple[list[State], np.ndarray]:
    """Evans & Hanney (2005), Secs. 2.1 and 2.3: a node holding n >= 1
    particles sends one away at rate u(n) = 1 + b/n, to an out-neighbour
    chosen uniformly."""
    n = graph.n_nodes
    out = [graph.indices[graph.indptr[i]:graph.indptr[i + 1]].tolist() for i in range(n)]

    def moves(s: State) -> Iterable[tuple[State, float]]:
        for i in range(n):
            if s[i] == 0:
                continue
            for j in out[i]:
                t = list(s)
                t[i] -= 1
                t[j] += 1
                yield tuple(t), (1.0 + b / s[i]) / len(out[i])

    states = _compositions(total, n)
    return states, _stationary(states, moves)


def _directed_ring(n: int) -> StaticGraph:
    return StaticGraph.from_edges(n, np.arange(n), (np.arange(n) + 1) % n, directed=True)


_KITE = ([0, 0, 0, 1, 3], [1, 2, 3, 2, 4])  # degrees 3, 2, 2, 2, 1


def test_zrp_factorised_state_matches_master_equation() -> None:
    """The factorised steady state of Evans & Hanney (2005) against the Markov
    chain of small systems, deterministic to rounding: P({n_l}) proportional
    to prod_l f_l(n_l) with f_l(n) = prod_{i<=n} s_l/u(i) (Eqs. 2, 4, 15), s
    the single-walker weights of Eq. 16; the single-node distribution
    (Eq. 10); the mean hop rate s_l Z_{N-1}/Z_N (Eq. 11).  Four networks: a
    directed ring (the totally asymmetric model of Sec. 2.1), an undirected
    ring, a path and an irregular network (weights proportional to degree, as
    in the source's body-centred cubic example), and a directed network that
    is not a ring."""
    cases = [(_directed_ring(4), 5, 3.0), (ring(4), 4, 5.0), (path(3), 5, 2.0),
             (StaticGraph.from_edges(5, *_KITE), 4, 1.5),
             (StaticGraph.from_edges(4, [0, 1, 2, 2, 3], [1, 2, 0, 3, 0], directed=True), 4, 2.5)]
    for graph, total, b in cases:
        n = graph.n_nodes
        states, p = _zrp_chain(graph, total, b)
        s = hop_weights(graph)
        if not graph.directed:
            assert np.allclose(s, graph.out_degree / graph.out_degree.mean())
        weight = np.array([np.prod([analytic.zrp_single_site_weight(b, total, float(s[i]))[k]
                                    for i, k in enumerate(state)]) for state in states])
        assert np.allclose(p, weight / weight.sum(), rtol=0, atol=1e-12)
        arr = np.asarray(states)
        rates = np.where(arr > 0, 1.0 + b / np.maximum(arr, 1), 0.0)
        predicted_rate = analytic.zrp_mean_hop_rate(b, n, total, s)
        for i in range(n):
            marginal = np.bincount(arr[:, i], weights=p, minlength=total + 1)
            assert np.allclose(analytic.zrp_occupation_distribution(b, n, total, s, node=i), marginal,
                               rtol=0, atol=1e-12)
            assert abs(float(p @ rates[:, i]) - predicted_rate[i]) < 1e-12
    # equal nodes: the recursion Z_{L,N} = sum_n f(n) Z_{L-1,N-n} (Eq. 12), done by hand
    f = analytic.zrp_single_site_weight(3.0, 6)
    z = [f.copy()]
    for _ in range(3):
        z.append(np.array([sum(f[k] * z[-1][m - k] for k in range(m + 1)) for m in range(7)]))
    assert np.allclose(analytic.zrp_occupation_distribution(3.0, 4, 6), f * z[2][::-1] / z[3][6])
    assert np.allclose(analytic.zrp_mean_hop_rate(3.0, 4, 6), z[3][5] / z[3][6])


def test_zrp_small_network_matches_master_equation() -> None:
    """Simulated long-run averages on a path of 3 nodes (degrees 1, 2, 1) with
    5 particles and b = 2 against the 21-state Markov chain: the average
    occupation of every node (30 single runs of 4,000 time units after a
    warm-up of 50), and the share of empty nodes, the mean hop rate and the
    number of hops per node per unit time, which equals the mean hop rate
    (40 replications)."""
    graph, total, b = path(3), 5, 2.0
    states, p = _zrp_chain(graph, total, b)
    arr = np.asarray(states)
    params = {"density": total / 3, "b": b, "warmup": 50.0}
    runs = [simulate("PM-039", graph, params, max_time=4_050.0, seed=21, realisation=k) for k in range(30)]
    assert all(r.scalars["n_particles"] == total for r in runs)
    occupation = np.array([r.node["mean_occupation"] for r in runs])
    for i in range(3):
        _close(occupation[:, i], float(p @ arr[:, i]), f"node {i}")
    assert np.all(np.abs(occupation.sum(axis=1) - total) < 1e-9)  # particles are conserved
    shares = np.array([np.pad(r.events["share_of_nodes"], (0, total + 1))[:total + 1] for r in runs])
    for k in range(total + 1):
        _close(shares[:, k], float(p @ (arr == k).mean(axis=1)), f"share with {k}")
    rate = float(p @ np.where(arr > 0, 1.0 + b / np.maximum(arr, 1), 0.0).mean(axis=1))
    e = ensemble("PM-039", graph, params, max_time=4_050.0, n=40, seed=22)
    _close(e.scalars["share_of_empty_nodes"], float(p @ (arr == 0).mean(axis=1)), "empty")
    _close(e.scalars["mean_hop_rate"], rate, "mean hop rate")
    _close(e.scalars["hops_per_node_per_time"], rate, "hops")
    assert _se(e.scalars["mean_hop_rate"]) < 0.005 * rate


def test_zrp_directed_ring_matches_recursion() -> None:
    """The totally asymmetric zero-range process in one dimension (Evans &
    Hanney 2005, Sec. 2.1): a directed ring of 20 nodes, 30 particles, b = 3.
    The single-node distribution p(n) = f(n) Z_{L-1,N-n}/Z_{L,N} (Eq. 10, from
    the recursion Eq. 12) and the current <u> = Z_{L,N-1}/Z_{L,N} (Eq. 11)
    against 24 runs of 6,000 time units after a warm-up of 1,000."""
    n, total, b = 20, 30, 3.0
    exact = analytic.zrp_occupation_distribution(b, n, total)
    rate = float(analytic.zrp_mean_hop_rate(b, n, total)[0])
    params = {"density": total / n, "b": b, "warmup": 1_000.0}
    graph = _directed_ring(n)
    runs = [simulate("PM-039", graph, params, max_time=7_000.0, seed=23, realisation=k) for k in range(24)]
    shares = np.array([np.pad(r.events["share_of_nodes"], (0, total + 1))[:total + 1] for r in runs])
    for k in range(8):
        _close(shares[:, k], float(exact[k]), f"p({k})")
    _close(shares[:, 8:].sum(axis=1), float(exact[8:].sum()), "p(8 or more)")
    for name in ("mean_hop_rate", "hops_per_node_per_time"):
        _close(np.array([r.scalars[name] for r in runs]), rate, name)
    assert abs(rate - 1.0) > 0.05  # a finite system: clearly not the infinite-system value


def test_zrp_occupation_follows_degree_on_a_network() -> None:
    """On a network a node's weight is that of a single walker (Evans & Hanney
    2005, Eqs. 15-16), proportional to its number of links when a particle
    goes to a uniformly chosen neighbour (the source's body-centred cubic
    example, Eqs. 21-24).  A network of 5 nodes with degrees 3, 2, 2, 2, 1,
    12 particles, b = 1.5: the average occupation of every node from Eq. 10
    with those weights against 30 runs of 6,000 time units after a warm-up of
    500.  The node with 3 links holds most of the particles."""
    graph, total, b = StaticGraph.from_edges(5, *_KITE), 12, 1.5
    s = hop_weights(graph)
    exact = np.array([analytic.zrp_occupation_distribution(b, 5, total, s, node=i) @ np.arange(total + 1)
                      for i in range(5)])
    assert abs(exact.sum() - total) < 1e-9 and exact.argmax() == 0 and exact.argmin() == 4
    params = {"density": total / 5, "b": b, "warmup": 500.0}
    runs = np.array([simulate("PM-039", graph, params, max_time=6_500.0, seed=24, realisation=k)
                     .node["mean_occupation"] for k in range(30)])
    for i in range(5):
        _close(runs[:, i], float(exact[i]), f"node {i}")
    assert exact[0] > 0.6 * total  # and the simulation agrees with that, by the check above


def test_zrp_critical_density_and_figure_4() -> None:
    """Deterministic checks of the condensation results of Evans & Hanney
    (2005) for u(n) = 1 + b/n.  The critical density rho_c = F'(1)/F(1)
    (Eq. 38) summed numerically equals 1/(b - 2) (Eq. 59), and F(1) =
    b/(b - 1).  Fig. 4 (L = 1000, b = 5, from the recursion Eq. 12): at
    rho = 1/4 the single-site distribution decreases monotonically (fluid
    phase); at rho = 4 it has, beyond a minimum, a second maximum (the
    condensate), located at the excess (rho - rho_c) L = 3667 particles to
    within the width of the bump, and the probability under the bump is 1/L:
    one node holds the condensate."""
    for b in (3.5, 5.0, 8.0):
        f = analytic.zrp_single_site_weight(b, 2_000_000)
        k = np.arange(f.size)
        tail = f[-1] * (f.size - 1) ** b  # f(n) ~ tail / n^b beyond the sum (Eq. 39)
        norm = f.sum() + tail * (f.size - 1) ** (1 - b) / (b - 1)
        mean = (f * k).sum() + tail * (f.size - 1) ** (2 - b) / (b - 2)
        assert abs(norm - b / (b - 1)) < 1e-6
        assert abs(mean / norm - analytic.zrp_critical_density(b)) < 2e-5 * analytic.zrp_critical_density(b)
    assert analytic.zrp_critical_density(2.0) == math.inf

    fluid = analytic.zrp_occupation_distribution(5.0, 1000, 250)
    assert np.all(np.diff(fluid[fluid > 1e-300]) < 0)
    condensed = analytic.zrp_occupation_distribution(5.0, 1000, 4000)
    excess = (4.0 - 1.0 / 3.0) * 1000
    low = int(np.argmin(condensed[:3000]))
    peak = low + int(np.argmax(condensed[low:]))
    assert 100 < low < 3000 and condensed[peak] > 100 * condensed[low]
    assert abs(peak - excess) < 40, peak
    assert abs(condensed[low:].sum() - 1e-3) < 2e-5
    # The fluid part tends to the critical distribution f(n)/F(1) (Eq. 40 at z = beta; Sec. 4.3)
    # as the system grows: for n <= 20 the largest relative difference is 2.6 % at L = 1000 and
    # 11 % at L = 250, both at rho = 4 (computed values; a finite-size effect of order 1/L).
    f = analytic.zrp_single_site_weight(5.0, 20) / 1.25
    small = analytic.zrp_occupation_distribution(5.0, 250, 1000)
    gap_large = float(np.max(np.abs(condensed[:21] / f - 1.0)))
    gap_small = float(np.max(np.abs(small[:21] / f - 1.0)))
    assert gap_large < 0.03 and gap_large < gap_small / 3.0, (gap_large, gap_small)


def test_zrp_condensate_forms_above_the_critical_density() -> None:
    """Condensation in a simulation (Evans & Hanney 2005, Sec. 4.2): a ring of
    30 nodes with b = 5, where rho_c = 1/3.  At rho = 4 (120 particles) one
    node ends up holding most of the particles; at rho = 0.2 (6 particles)
    none does.  Long-run averages against the exact canonical values (Eqs.
    10-12): the share of empty nodes, the mean hop rate, and the share of
    nodes holding at least half of all particles, which the exact
    distribution puts at 1/30 at rho = 4 (exactly one such node).  16
    replications of 60,000 time units after a warm-up of 20,000, from a
    random start."""
    n, b = 30, 5.0
    graph = ring(n)
    for seed, total in [(25, 120), (26, 6)]:
        exact = analytic.zrp_occupation_distribution(b, n, total)
        rate = float(analytic.zrp_mean_hop_rate(b, n, total)[0])
        params = {"density": total / n, "b": b, "warmup": 20_000.0}
        runs = [simulate("PM-039", graph, params, max_time=80_000.0, seed=seed, realisation=k)
                for k in range(16)]
        shares = np.array([np.pad(r.events["share_of_nodes"], (0, total + 1))[:total + 1] for r in runs])
        _close(shares[:, 0], float(exact[0]), ("empty", total))
        _close(shares[:, 1], float(exact[1]), ("one", total))
        _close(np.array([r.scalars["mean_hop_rate"] for r in runs]), rate, ("rate", total))
        half = (total + 1) // 2
        big = shares[:, half:].sum(axis=1)
        _close(big, float(exact[half:].sum()), ("big", total))
        fullest = np.array([r.scalars["share_on_fullest_node"] for r in runs])
        if total == 120:
            assert abs(exact[half:].sum() - 1 / n) < 1e-4
            assert fullest.min() > 0.75
            # the condensate holds the excess over the critical density: N - rho_c L = 110
            assert abs(float(exact[half:] @ np.arange(half, total + 1)) * n - 110) < 3
        else:
            assert exact[half:].sum() < 0.01


# ================================================================ loss network
def _loss_states(capacity: list[int], routes: list[list[int]]) -> list[State]:
    """The feasible states n of Kelly (1991), Eq. 1.3: A n <= C."""
    top = [min(capacity[j] for j in r) for r in routes]
    out = []
    for s in itertools.product(*(range(t + 1) for t in top)):
        used = [0] * len(capacity)
        for r, k in enumerate(s):
            for j in routes[r]:
                used[j] += k
        if all(u <= c for u, c in zip(used, capacity, strict=True)):
            out.append(s)
    return out


def _loss_chain(capacity: list[int], routes: list[list[int]],
                nu: list[float]) -> tuple[list[State], np.ndarray, np.ndarray]:
    """Kelly (1991), Sec. 1.2 with exponential holding times: route r gains a
    call at rate nu_r if the new state is feasible and loses one at rate n_r.
    Returns the states, their stationary probabilities and the loss
    probability of every route (the probability that a call of the route
    would not fit: arrivals are Poisson)."""
    states = _loss_states(capacity, routes)
    feasible = set(states)

    def moves(s: State) -> Iterable[tuple[State, float]]:
        for r in range(len(routes)):
            up = (*s[:r], s[r] + 1, *s[r + 1:])
            if up in feasible:
                yield up, nu[r]
            if s[r] > 0:
                yield (*s[:r], s[r] - 1, *s[r + 1:]), float(s[r])

    p = _stationary(states, moves)
    loss = np.array([sum(p[k] for k, s in enumerate(states)
                         if (*s[:r], s[r] + 1, *s[r + 1:]) not in feasible) for r in range(len(routes))])
    return states, p, loss


def test_loss_product_form_matches_master_equation() -> None:
    """Kelly (1991), Eqs. 1.2-1.5, against the Markov chain of small networks,
    deterministic to rounding: the stationary distribution is proportional to
    prod_r nu_r^(n_r)/n_r! on the feasible states, and a route's loss
    probability is 1 - G(C - A e_r)/G(C).  A line of two links with the three
    routes of the source's cable example, a star of three links with routes
    over pairs of links, and one link (Erlang's formula, Eq. 1.1)."""
    cases: list[tuple[list[int], list[list[int]], list[float]]] = [
        ([2, 3], [[0], [0, 1], [1]], [0.7, 1.1, 1.6]),
        ([3, 2, 4], [[0, 1], [0, 2], [1, 2], [0]], [1.0, 0.5, 2.0, 0.8]),
        ([4], [[0]], [2.5]),
    ]
    for capacity, routes, nu in cases:
        states, p, loss = _loss_chain(capacity, routes, nu)
        weight = np.array([np.prod([nu[r] ** k / math.factorial(k) for r, k in enumerate(s)])
                           for s in states])
        assert np.allclose(p, weight / weight.sum(), rtol=0, atol=1e-13)
        assert np.allclose(analytic.loss_network_exact(capacity, routes, nu), loss, rtol=0, atol=1e-13)
    assert abs(analytic.erlang_b(2.5, 4) - loss[0]) < 1e-13
    by_hand = (2.5**4 / 24) / sum(2.5**k / math.factorial(k) for k in range(5))
    assert abs(analytic.erlang_b(2.5, 4) - by_hand) < 1e-15
    # the source's overflow example (Sec. 1.1): two links in tandem lose E(nu, C + C')
    assert abs(analytic.erlang_b(3.0, 5) - (3.0**5 / 120) / sum(3.0**k / math.factorial(k) for k in range(6))) < 1e-15


def test_loss_single_link_is_erlang() -> None:
    """One link of 5 circuits offered traffic 4 loses Erlang's share
    E(4, 5) = 0.1991 of its calls (Kelly 1991, Eq. 1.1), and carries
    4 (1 - E) calls on average.  40 replications of 3,000 time units after a
    warm-up of 20."""
    e = ensemble("PM-282", path(2), {"circuits": [5], "arrival_rate": [4.0], "warmup": 20.0},
                 max_time=3_020.0, n=40, seed=31)
    blocking = analytic.erlang_b(4.0, 5)
    assert abs(blocking - 0.19907) < 1e-5
    _close(e.scalars["loss_probability"], blocking, "loss")
    _close(e.scalars["mean_calls_in_progress"], 4.0 * (1 - blocking), "calls")
    _close(e.scalars["mean_share_of_circuits_busy"], 4.0 * (1 - blocking) / 5, "busy")
    assert np.all(e.scalars["n_routes"] == 1) and np.all(e.scalars["n_links"] == 1)
    assert _se(e.scalars["loss_probability"]) < 0.01 * blocking


def test_loss_line_network_matches_product_form() -> None:
    """The source's cable example (Kelly 1991, Sec. 1.5): stations on a line,
    a call between two stations uses the links between them.  A line of 4
    nodes (3 links with 3, 2 and 4 circuits) and its 6 routes with different
    arrival rates: every route's loss probability and every link's mean number
    of busy circuits against the Markov chain (which the product form Eqs.
    1.2-1.5 reproduces, see the deterministic test).  30 runs of 6,000 time
    units after a warm-up of 20."""
    capacity = [3, 2, 4]
    routes = [[0], [0, 1], [0, 1, 2], [1], [1, 2], [2]]  # node pairs (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
    nu = [1.2, 0.6, 0.3, 0.5, 0.4, 2.0]
    states, p, loss = _loss_chain(capacity, routes, nu)
    arr = np.asarray(states, float)
    busy = [float(p @ arr[:, [r for r in range(6) if j in routes[r]]].sum(axis=1)) for j in range(3)]
    params = {"circuits": capacity, "arrival_rate": nu, "warmup": 20.0}
    runs = [simulate("PM-282", path(4), params, max_time=6_020.0, seed=32, realisation=k) for k in range(30)]
    ev = runs[0].events
    assert ev["route_first_node"].tolist() == [0, 0, 0, 1, 1, 2]
    assert ev["route_last_node"].tolist() == [1, 2, 3, 2, 3, 3]
    assert ev["route_links"].tolist() == [1, 2, 3, 1, 2, 1] and ev["link_circuits"].tolist() == capacity
    lost = np.array([r.events["route_lost"] / r.events["route_offered"] for r in runs])
    for r in range(6):
        _close(lost[:, r], float(loss[r]), f"route {r}")
    link_busy = np.array([r.events["link_mean_busy"] for r in runs])
    for j in range(3):
        _close(link_busy[:, j], busy[j], f"link {j}")
    overall = float(np.dot(nu, loss) / sum(nu))
    _close(np.array([r.scalars["loss_probability"] for r in runs]), overall, "overall")
    assert loss[2] > loss[1] > loss[0]  # the longer the route, the more calls it loses


def test_loss_listed_routes_match_product_form() -> None:
    """Routes typed in by the user, on a triangle with 2 circuits per link:
    the three single links and the three two-link detours, each at rate 0.6.
    Overall loss, calls in progress and the share of busy circuits against the
    Markov chain; 40 replications of 4,000 time units after a warm-up of 20."""
    # links of the triangle in link order: (0,1) (0,2) (1,2)
    capacity = [2, 2, 2]
    routes = [[0], [1], [2], [0, 2], [0, 1], [1, 2]]
    listed = [0, 1, -1, 0, 2, -1, 1, 2, -1, 0, 1, 2, -1, 1, 0, 2, -1, 0, 2, 1]
    nu = [0.6] * 6
    states, p, loss = _loss_chain(capacity, routes, nu)
    arr = np.asarray(states, float)
    lengths = np.array([len(r) for r in routes])
    e = ensemble("PM-282", complete(3), {"circuits": [2], "arrival_rate": [0.6], "routes": "listed",
                                         "route_nodes": listed, "warmup": 20.0},
                 max_time=4_020.0, n=40, seed=33)
    assert np.all(e.scalars["n_routes"] == 6)
    _close(e.scalars["loss_probability"], float(loss.mean()), "loss")
    _close(e.scalars["mean_calls_in_progress"], float(p @ arr.sum(axis=1)), "calls")
    _close(e.scalars["mean_share_of_circuits_busy"], float(p @ (arr @ lengths)) / 6, "busy")
    assert np.allclose(analytic.loss_network_exact(capacity, routes, nu), loss, atol=1e-13)


def test_erlang_fixed_point() -> None:
    """The Erlang fixed point (Kelly 1991, Eqs. 1.9-1.11), deterministic.  The
    solution returned satisfies E_j = E(rho_j, C_j) with the reduced loads of
    Eq. 1.10.  For a single link it is Erlang's formula, exactly.  For a star
    of three links with routes over pairs of links, the approximate loss
    probabilities approach the exact ones (Eq. 1.5) as capacities and offered
    traffics are increased together, which the source states for this
    limiting regime (Sec. 1.3): the largest error over the routes is 0.021,
    0.015, 0.013 and 0.010 for 4, 8, 16 and 32 circuits per link (computed
    values); the test asserts that it falls at each doubling."""
    e, loss = analytic.erlang_fixed_point([6], [[0]], [4.5])
    assert abs(e[0] - analytic.erlang_b(4.5, 6)) < 1e-12 and abs(loss[0] - e[0]) < 1e-15
    routes = [[0, 1], [0, 2], [1, 2]]
    errors = []
    for scale in (1, 2, 4, 8):
        capacity = [4 * scale, 4 * scale, 4 * scale]
        nu = [1.5 * scale, 2.0 * scale, 2.5 * scale]
        e, approx = analytic.erlang_fixed_point(capacity, routes, nu)
        for j in range(3):
            load = sum(nu[r] * math.prod(1 - e[i] for i in routes[r] if i != j)
                       for r in range(3) if j in routes[r])
            assert abs(e[j] - analytic.erlang_b(load, capacity[j])) < 1e-10
        assert np.allclose(approx, [1 - (1 - e[i]) * (1 - e[j]) for i, j in routes])
        errors.append(float(np.max(np.abs(approx - analytic.loss_network_exact(capacity, routes, nu)))))
    assert all(a > b for a, b in itertools.pairwise(errors)), errors
    assert errors[-1] < 0.5 * errors[0], errors
