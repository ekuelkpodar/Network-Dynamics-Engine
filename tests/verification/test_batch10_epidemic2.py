"""Verification of three models:

* PM-010 non-Markovian contagion, against Van Mieghem and van de Bovenkamp (2013);
* PM-101 traffic-driven epidemic, against Meloni, Arenas, Moreno (2009);
* PM-266 multi-strain cross-immunity, against Gog and Grenfell (2002).
"""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.stats import binom

from unde import analytic, ensemble, simulate
from unde.engines import e4_strains
from unde.engines.e1_renewal import weibull
from unde.engines.rng import seed_state
from unde.substrates import complete, from_networkx, lattice, path, ring
from unde.substrates.static import StaticGraph


# ---------------------------------------------------------------- PM-010
def test_weibull_waiting_times_have_the_mean_and_variance_of_the_source() -> None:
    """The source fixes the mean infection time to 1/β by b = 1/(β Γ(1 + 1/α));
    the variance is then (1/β²)(Γ(1 + 2/α)/Γ²(1 + 1/α) - 1) (its p. 2).  The
    sampler of the engine is compared with both; the standard errors come from
    the fourth moment of the same distribution."""
    beta, draws = 0.4, 400_000
    for alpha in (0.5, 1.0, 1.5):
        scale = analytic.weibull_scale(beta, alpha)
        rng = seed_state(np.uint64(11))
        x = np.array([weibull(rng, alpha, scale) for _ in range(draws)])
        g1, g2, g4 = (math.gamma(1.0 + k / alpha) for k in (1, 2, 4))
        mean, var = 1.0 / beta, (g2 / g1**2 - 1.0) / beta**2
        assert abs(x.mean() - mean) < 4.0 * math.sqrt(var / draws)
        # variance of the squared deviation, bounded by the fourth raw moment
        fourth = scale**4 * g4
        assert abs(x.var() - var) < 4.0 * math.sqrt(fourth / draws)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5])
def test_attempts_per_infectious_period_match_renewal_theory(alpha: float) -> None:
    """Closed forms that hold for every shape α, on any network.

    An infected node is cured after an exponential time, so each waiting time
    on a link ends in an attempt with the same probability p = E[exp(-δ T)], and
    the number of attempts per link and infectious period is geometric with
    mean p/(1 - p).  On a ring every node has two links.  The waiting times
    that do end in an attempt (the source's Fig. 4) have mean E[T exp(-δT)]/p.
    Both integrals are done here, independently of the library."""
    beta, delta, runs = 0.8, 1.0, 20
    scale = 1.0 / (beta * math.gamma(1.0 + 1.0 / alpha))

    def density(t: float) -> float:
        return (alpha / scale) * (t / scale) ** (alpha - 1.0) * math.exp(-((t / scale) ** alpha))

    # the density is unbounded at 0 for α < 1: integrate each side of the scale separately
    p = sum(quad(lambda t: density(t) * math.exp(-delta * t), a, b, limit=400)[0]
            for a, b in ((0.0, scale), (scale, math.inf)))
    waited = sum(quad(lambda t: t * density(t) * math.exp(-delta * t), a, b, limit=400)[0]
                 for a, b in ((0.0, scale), (scale, math.inf))) / p
    assert analytic.renewal_attempt_probability(beta, alpha, delta) == pytest.approx(p, rel=1e-7)
    assert analytic.renewal_attempts_per_infection(beta, alpha, delta) == pytest.approx(p / (1 - p), rel=1e-6)
    assert analytic.renewal_mean_time_before_attempt(beta, alpha, delta) == pytest.approx(waited, rel=1e-6)
    if alpha == 1.0:
        assert p == pytest.approx(beta / (beta + delta)) and waited == pytest.approx(1 / (beta + delta))

    e = ensemble("PM-010", ring(40), beta=beta, alpha=alpha, delta=delta, max_time=2000.0, initial=40,
                 seed=2, n=runs)
    per_link = e.scalars["infection_attempts"] / e.scalars["cures"] / 2.0
    spread = per_link.std(ddof=1) / math.sqrt(runs)
    assert abs(per_link.mean() - p / (1 - p)) < 4.0 * spread
    logged = e.scalars["mean_time_before_attempt"]
    assert abs(logged.mean() - waited) < 4.0 * logged.std(ddof=1) / math.sqrt(runs)


def test_shape_one_is_the_markov_process_on_a_complete_graph() -> None:
    """With α = 1 the process is the Markovian SIS process.  On a complete
    graph the number of infected nodes is then a birth-death chain (up at rate
    β k (N - k), down at rate δ k, and no step down from 1 because the last
    infected node is re-infected).  Its stationary law is computed here from
    the generator matrix and compared with the time average of the runs."""
    for n, beta in ((12, 0.06), (30, 0.05)):
        q = np.zeros((n, n))
        for k in range(1, n + 1):
            if k < n:
                q[k - 1, k] = beta * k * (n - k)
            if k > 1:
                q[k - 1, k - 2] = 1.0 * k
        q -= np.diag(q.sum(axis=1))
        a = np.vstack([q.T, np.ones(n)])
        pi = np.linalg.lstsq(a, np.append(np.zeros(n), 1.0), rcond=None)[0]
        exact = float(np.arange(1, n + 1) @ pi / n)
        assert analytic.sis_restart_complete_graph_prevalence(n, beta) == pytest.approx(exact, rel=1e-9)
        runs = 40
        e = ensemble("PM-010", complete(n), beta=beta, alpha=1.0, max_time=3000.0, initial=3, seed=1, n=runs)
        share = e.scalars["late_mean_infected_fraction"]
        assert abs(share.mean() - exact) < 4.0 * share.std(ddof=1) / math.sqrt(runs)


def _grid_share(alpha: float, tau: float) -> list[float]:
    """Steady infected share on the source's grid of 484 nodes and 924 links,
    from 10% and from all nodes infected (the two starts of the source)."""
    grid = lattice((22, 22), periodic=False)
    assert grid.n_nodes == 484 and grid.n_edges == 924
    return [float(simulate("PM-010", grid, beta=tau, alpha=alpha, max_time=1500.0, initial=k,
                           seed=3).scalars["late_mean_infected_fraction"]) for k in (48, 484)]


def test_grid_thresholds_published_in_the_source() -> None:
    """The source's p. 4: on the grid 'τ_c(0.5) ≈ 0.11, τ_c(1) ≈ 0.41 and
    τ_c(1.5) ≈ 0.56'.  15% below each of these the infection is kept alive
    only by the re-infection of the last node (a few per cent of the nodes at
    most); 25% above, a sizeable share of the nodes stays infected.  Both
    starts must agree on which side a rate lies."""
    for alpha, published in ((0.5, 0.11), (1.0, 0.41), (1.5, 0.56)):
        below = _grid_share(alpha, 0.85 * published)
        above = _grid_share(alpha, 1.25 * published)
        assert max(below) < 0.03, (alpha, below)
        assert min(above) > 0.10, (alpha, above)


def test_grid_prevalence_read_from_figure_3() -> None:
    """Values read off the source's Fig. 3 (grid, N = 484), to the accuracy
    with which the printed curves can be read (0.04)."""
    for alpha, tau, read in ((1.0, 1.0, 0.70), (1.0, 0.6, 0.43), (1.5, 1.0, 0.65), (0.5, 0.4, 0.61)):
        shares = _grid_share(alpha, tau)
        assert abs(shares[0] - shares[1]) < 0.02
        assert np.mean(shares) == pytest.approx(read, abs=0.04), (alpha, tau, shares)


# ---------------------------------------------------------------- PM-101
def _two_node_chain(packets: int, beta: float, mu: float) -> np.ndarray:
    """Transition matrix of the two-node network over the states (x0, x1) in
    the order 00, 01, 10, 11.  Each of the ``packets`` packets of a step goes
    from node 0 to node 1 or back with probability 1/2; a packet sent by an
    infected node infects the receiver with probability beta; an infected node
    that is not infected anew stays infected with probability 1 - mu."""
    states = list(itertools.product((0, 1), repeat=2))
    matrix = np.zeros((4, 4))
    for a, (x0, x1) in enumerate(states):
        for k in range(packets + 1):  # k packets go from node 0 to node 1
            weight = binom.pmf(k, packets, 0.5)
            hit1 = x0 * (1.0 - (1.0 - beta) ** k)
            hit0 = x1 * (1.0 - (1.0 - beta) ** (packets - k))
            on0 = hit0 + (1.0 - hit0) * x0 * (1.0 - mu)
            on1 = hit1 + (1.0 - hit1) * x1 * (1.0 - mu)
            for b, (y0, y1) in enumerate(states):
                matrix[a, b] += weight * (on0 if y0 else 1.0 - on0) * (on1 if y1 else 1.0 - on1)
    return matrix


@pytest.mark.parametrize("mu", [1.0, 0.6])
def test_traffic_epidemic_on_two_nodes_is_an_exact_chain(mu: float) -> None:
    """Two linked nodes, three packets per step: the pair of node states is a
    Markov chain with four states, of which 'nobody infected' is absorbing.
    The mean number of steps until the infection is gone, and the share of
    runs in which it is still there after five steps, follow from its
    transition matrix."""
    beta, packets, runs = 0.5, 3, 4000
    matrix = _two_node_chain(packets, beta, mu)
    assert matrix.sum(axis=1) == pytest.approx(1.0)
    transient = matrix[1:, 1:]
    fundamental = np.linalg.inv(np.eye(3) - transient)
    mean_steps = fundamental.sum(axis=1)[2]  # start: both infected
    # variance of the time to absorption: (2 N - I) t - t^2 with t = N 1
    variance = ((2.0 * fundamental - np.eye(3)) @ fundamental.sum(axis=1))[2] - mean_steps**2
    alive_after_5 = np.linalg.matrix_power(transient, 5).sum(axis=1)[2]

    e = ensemble("PM-101", path(2), flow=packets / 2, beta=beta, mu=mu, max_time=10_000.0,
                 initial=[0, 1], seed=6, n=runs)
    steps = e.scalars["steps"]
    assert e.scalars["extinct"].all()
    assert steps.var(ddof=1) == pytest.approx(variance, rel=0.15)
    assert abs(steps.mean() - mean_steps) < 4.0 * math.sqrt(variance / runs)
    share = float(np.mean(steps > 5))
    assert abs(share - alive_after_5) < 4.0 * math.sqrt(alive_after_5 * (1 - alive_after_5) / runs)


def test_traffic_epidemic_single_step_infection_probability() -> None:
    """One infected node of two, p packets in the step: each packet leaves the
    infected node with probability 1/2 and then infects with probability β, so
    the other node is infected after one step with probability 1 - (1 - β/2)^p
    (and the first node, with µ = 1, has recovered)."""
    beta, packets, runs = 0.3, 4, 6000
    e = ensemble("PM-101", path(2), flow=packets / 2, beta=beta, mu=1.0, max_time=1.0, initial=[0],
                 seed=8, n=runs)
    exact = 1.0 - (1.0 - beta / 2.0) ** packets
    got = float(np.mean(e.scalars["final_infected_fraction"] == 0.5))
    assert set(np.unique(e.scalars["final_infected_fraction"])) <= {0.0, 0.5}
    assert abs(got - exact) < 4.0 * math.sqrt(exact * (1 - exact) / runs)


def _arrival_probabilities(graph: nx.Graph) -> np.ndarray:
    """For every node, the probability that a packet with uniformly random
    origin and different destination arrives at it, when each hop goes to one
    of the neighbours closer to the destination with equal probability.
    Computed by following the probability of the packet's position hop by hop."""
    n = graph.number_of_nodes()
    dist = dict(nx.all_pairs_shortest_path_length(graph))
    arrive = np.zeros(n)
    for origin in range(n):
        for goal in range(n):
            if origin == goal:
                continue
            at = {origin: 1.0}
            while at:
                following: dict[int, float] = {}
                for node, prob in at.items():
                    closer = [v for v in graph[node] if dist[v][goal] == dist[node][goal] - 1]
                    for v in closer:
                        arrive[v] += prob / len(closer)
                        if v != goal:
                            following[v] = following.get(v, 0.0) + prob / len(closer)
                at = following
    return arrive / (n * (n - 1))


def test_packets_received_match_the_expected_flow() -> None:
    """Traffic alone (β = 0, µ = 0: the states never change).  On a 3 x 4 grid,
    where most pairs of nodes have several shortest paths, the number of
    packets each node receives per step is compared with λN times the
    probability that a packet arrives there, computed here by enumeration.
    A packet visits a node at most once, so the count at a node over T steps
    has variance at most T λN b (1 - b); packets still on their way at the end
    (at most 5 steps' worth) are allowed for."""
    gx = nx.convert_node_labels_to_integers(nx.grid_2d_graph(3, 4))
    grid = from_networkx(gx)
    b = _arrival_probabilities(gx)
    assert analytic.traffic_epidemic_betweenness(grid) == pytest.approx(b, rel=1e-9)
    steps, flow = 20_000, 2.0
    run = simulate("PM-101", grid, flow=flow, beta=0.0, mu=0.0, max_time=float(steps), initial=1, seed=9)
    assert run.scalars["steps"] == steps and run.scalars["packets_per_step"] == 24
    got = run.node["packets_received_per_step"]
    mean = flow * 12 * b
    assert np.all(np.abs(got - mean) < 5.0 * np.sqrt(mean * (1 - b) / steps) + mean * 5 / steps)
    assert run.scalars["packet_moves_per_step"] == pytest.approx(got.sum())
    # Eq. (8) of the source from these numbers
    assert analytic.traffic_epidemic_threshold(grid, flow) == pytest.approx(
        b.mean() / ((b**2).mean() * flow * 12), rel=1e-9)


def _random_scale_free(n: int, gamma: float, seed: int) -> StaticGraph:
    """Largest connected part of a random network whose degrees are drawn from
    P(k) ~ k^-gamma for k from 2 to sqrt(n) (the source's 'random SF networks'
    built with the configuration model; multiple links and self-links dropped)."""
    rng = np.random.default_rng(seed)
    ks = np.arange(2, int(math.sqrt(n)) + 1)
    weights = ks.astype(float) ** (-gamma)
    while True:
        degrees = rng.choice(ks, size=n, p=weights / weights.sum())
        if degrees.sum() % 2 == 0:
            break
    g = nx.Graph(nx.configuration_model(degrees.tolist(), seed=seed))
    g.remove_edges_from(nx.selfloop_edges(g))
    largest = max(nx.connected_components(g), key=len)
    return from_networkx(nx.convert_node_labels_to_integers(g.subgraph(largest).copy()))


def test_threshold_follows_eq_8_and_falls_with_the_flow() -> None:
    """The source's central result, its Eq. (8): on scale-free networks with
    shortest-path routing the infection persists above
    β_c = <b>/(<b²> λN), so the threshold falls as 1/λ.

    On a random scale-free network like those of the source's Figs. 3-6
    (degree exponent 2.7, about 1000 nodes) the infection dies out in every
    run at 0.6 of that value and persists in most runs at twice that value,
    for λ = 1 and for λ = 4; and at the same multiple of the threshold the
    infected share is the same for both flows.  (Eq. (8) is a mean-field
    estimate; the runs put the threshold about 20% above it.)"""
    graph = _random_scale_free(1000, 2.7, 3)
    n = graph.n_nodes
    assert n > 900
    levels = []
    for packets_per_node in (1, 4):
        flow = float(packets_per_node)
        critical = analytic.traffic_epidemic_threshold(graph, flow)
        below = ensemble("PM-101", graph, flow=flow, beta=0.6 * critical, max_time=600.0, initial=n,
                         seed=4, n=6)
        assert below.scalars["extinct"].all()
        above = ensemble("PM-101", graph, flow=flow, beta=2.0 * critical, max_time=600.0, initial=n,
                         seed=4, n=6)
        alive = above.scalars["extinct"] == 0
        assert alive.sum() >= 4
        levels.append(float(above.scalars["late_mean_infected_fraction"][alive].mean()))
        assert levels[-1] > 0.05
    # thresholds in the ratio 1 : 4, as the two flows
    assert analytic.traffic_epidemic_threshold(graph, 1.0) == pytest.approx(
        4.0 * analytic.traffic_epidemic_threshold(graph, 4.0))
    assert levels[0] == pytest.approx(levels[1], rel=0.1)


# ---------------------------------------------------------------- PM-266
def _strain_equations(t: float, y: np.ndarray, n: int, beta: float, nu: float, mu: float, m: float,
                      d: float) -> list[float]:
    """Eqs. 1-2 of the source with the mutation term of its appendix, written
    out strain by strain (not the matrix form the library uses)."""
    s, i = y[:n], y[n:]
    out_s, out_i = [], []
    for a in range(n):
        immunised = 0.0
        for b in range(n):
            sigma = (1.0 if a == b else 0.0) if d == 0 else math.exp(-(((a - b) / d) ** 2))
            immunised += beta * s[a] * sigma * i[b]
        out_s.append(mu - immunised - mu * s[a])
        change = beta * s[a] * i[a] - nu * i[a] - mu * i[a]
        if a > 0:
            change += m * (i[a - 1] - i[a])
        if a < n - 1:
            change += m * (i[a + 1] - i[a])
        out_i.append(change)
    return out_s + out_i


def test_strain_equations_match_an_independent_integration() -> None:
    params = {"strains": 12, "beta": 6.0, "nu": 2.0, "mu": 0.3, "m": 0.2, "d": 2.0,
              "first_strain": 4, "initial_infectious": 1e-3}
    run = simulate("PM-266", max_time=12.0, **params)
    y0 = np.concatenate([np.ones(12), np.zeros(12)])
    y0[12 + 3] = 1e-3
    ref = solve_ivp(_strain_equations, (0.0, 12.0), y0, method="LSODA", rtol=1e-10, atol=1e-14,
                    args=(12, 6.0, 2.0, 0.3, 0.2, 2.0))
    assert run.events["susceptible"] == pytest.approx(ref.y[:12, -1], rel=1e-6)
    assert run.events["infectious"] == pytest.approx(ref.y[12:, -1], rel=1e-6)
    assert run.series["infectious_total"][-1] == pytest.approx(ref.y[12:, -1].sum(), rel=1e-6)
    # mutation moves infections and removes none: with no recovery, death or
    # transmission the total infectious share is constant, and after many
    # times the relaxation time 81 / (pi^2 m) = 12 it is spread evenly
    still = simulate("PM-266", max_time=400.0, strains=9, beta=0.0, nu=0.0, mu=0.0, m=0.7, d=3.0,
                     first_strain=1, initial_infectious=0.2)
    assert still.series["infectious_total"] == pytest.approx(0.2, rel=1e-9)
    assert still.events["infectious"] == pytest.approx(0.2 / 9, rel=1e-8)


def test_single_strain_settles_on_its_endemic_state() -> None:
    """One strain alone is the SIR model with births and deaths: setting
    Eqs. 1-2 to zero gives S = (ν + μ)/β and I = μ (1 - S)/(β S)."""
    beta, nu, mu = 3.0, 1.0, 0.5
    s, i = (nu + mu) / beta, mu * (1 - (nu + mu) / beta) / (nu + mu)
    assert analytic.strain_endemic_state(beta, nu, mu) == pytest.approx((s, i))
    assert analytic.strain_endemic_state(1.0, 0.6, 0.5) == (1.0, 0.0)
    run = simulate("PM-266", max_time=200.0, strains=1, beta=beta, nu=nu, mu=mu, m=0.0, d=10.0)
    assert run.events["susceptible"][0] == pytest.approx(s, rel=1e-8)
    assert run.events["infectious"][0] == pytest.approx(i, rel=1e-8)
    # several strains without mutation or cross-immunity do not interact
    many = simulate("PM-266", max_time=200.0, strains=3, beta=beta, nu=nu, mu=mu, m=0.0, d=0.0,
                    first_strain=2)
    assert many.events["infectious"] == pytest.approx([0.0, i, 0.0], abs=1e-9)
    assert many.events["susceptible"] == pytest.approx([1.0, s, 1.0], abs=1e-9)


def test_mutation_and_cross_immunity_matrices() -> None:
    sigma = e4_strains.cross_immunity(5, 10.0)
    assert sigma[0, 0] == 1.0 and sigma[1, 3] == pytest.approx(math.exp(-0.04))  # Fig. 1 of the source
    assert sigma[4, 0] == pytest.approx(math.exp(-0.16)) and np.allclose(sigma, sigma.T)
    assert np.array_equal(e4_strains.cross_immunity(4, 0.0), np.eye(4))
    lap = e4_strains.mutation_matrix(5)
    assert np.array_equal(lap[2], [0.0, 1.0, -2.0, 1.0, 0.0])  # I_(i-1) - 2 I_i + I_(i+1)
    assert np.array_equal(lap[0], [-1.0, 1.0, 0.0, 0.0, 0.0])
    assert np.allclose(lap.sum(axis=0), 0.0)


def test_wave_speed_formula_and_figure_3a() -> None:
    """C_min of the source's appendix against a search over λ done here, and
    against the curve of its Fig. 3a (short infection: ν = 52, β = 3ν,
    μ = 1/80), which runs from about 23 strains per year at m = 0.1 to about
    46 at m = 2 (read from the figure to about 1.5)."""
    lam = np.linspace(0.01, 20.0, 400_000)
    for beta, nu, mu, m in ((156.0, 52.0, 1 / 80, 0.1), (156.0, 52.0, 1 / 80, 2.0), (3.0, 1.0, 0.5, 0.7)):
        brute = float(((beta - nu - mu + 2 * m * (np.cosh(lam) - 1)) / lam).min())
        assert analytic.strain_wave_speed(beta, nu, mu, m) == pytest.approx(brute, rel=1e-8)
    assert analytic.strain_wave_speed(156.0, 52.0, 1 / 80, 2.0) == pytest.approx(46.0, abs=1.5)
    assert analytic.strain_wave_speed(156.0, 52.0, 1 / 80, 0.1) == pytest.approx(23.0, abs=1.5)
    assert analytic.strain_wave_speed(156.0, 52.0, 1 / 80, 1.0) == pytest.approx(38.5, abs=1.5)
    assert analytic.strain_wave_speed(1.0, 0.6, 0.5, 1.0) == 0.0


@pytest.mark.parametrize("m", [0.1, 2.0])
def test_drift_speed_without_cross_immunity_matches_the_linear_speed(m: float) -> None:
    """Fig. 3a of the source: 'the speed of mutation between individual strains
    (with no cross-immunity)', measured by 'a linear fit in time to the mean
    strain over the number of infecteds', lies on the curve C_min.  The front
    of the nonlinear equations approaches that speed from below, so the
    measured speed is slightly smaller (2% is allowed; the appendix proves it
    cannot be larger)."""
    linear = analytic.strain_wave_speed(156.0, 52.0, 1 / 80, m)
    run = simulate("PM-266", max_time=100.0 / linear, strains=200, m=m, d=0.0)
    measured = run.scalars["drift_speed"]
    assert run.scalars["linear_wave_speed"] == pytest.approx(linear)
    assert 0.98 * linear < measured <= linear
    # the same fit done here on the recorded series
    t, mean = run.t, run.series["mean_strain"]
    use = (mean >= 1 + 0.1 * 199) & (mean <= 1 + 0.9 * 199)
    assert measured == pytest.approx(np.polyfit(t[use], mean[use], 1)[0])


def test_short_infection_gives_one_cluster_at_a_time_as_in_figure_2b() -> None:
    """Fig. 2b of the source (the default values): 'the clusters are narrow
    and appear only for a short time before vanishing again.  There is at most
    one cluster at any given time.'  In the figure six clusters appear in five
    years, about 0.75 years and 18 strains apart."""
    run = simulate("PM-266", max_time=5.0)
    assert run.scalars["clusters"] in (6, 7)
    total, t = run.series["infectious_total"], run.t
    peaks = [k for k in range(1, len(t) - 1) if total[k] > total[k - 1] and total[k] >= total[k + 1]
             and total[k] > 0.1 * total.max()]
    later = peaks[1:]  # the first maximum is the outbreak of the strain present at the start
    gaps = np.diff(t[later])
    assert len(later) >= 5 and gaps.mean() == pytest.approx(0.75, abs=0.08)
    strains = run.series["dominant_strain"][later]
    assert np.diff(strains).mean() == pytest.approx(18.0, abs=2.5)
    # between two clusters hardly anybody is infectious
    assert all(total[a:b].min() < 1e-3 * total[a] for a, b in itertools.pairwise(later))
    # at the height of a cluster the infections sit in one narrow group of strains
    for when in t[later[:3]]:
        shares = simulate("PM-266", max_time=float(when)).events["infectious"]
        high = np.flatnonzero(shares > 0.05 * shares.max())
        assert high.max() - high.min() < 20 and np.array_equal(high, np.arange(high.min(), high.max() + 1))
