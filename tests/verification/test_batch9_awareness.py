"""Verification of PM-014 awareness-epidemic coupled dynamics (engine E1,
awareness-epidemic rule on a two-layer multiplex network).

Source: Granell, Gomez, Arenas, 'Dynamical interplay between awareness and
epidemic spreading in multiplex networks', Phys. Rev. Lett. 111, 128701
(2013), read as arXiv:1306.4136v2.  One time step is the probability trees of
its Fig. 2: awareness (forget with δ, be told with λ per aware neighbour of
the first layer), then infection (β per infected neighbour of the second
layer if unaware, γβ if aware), then recovery (μ); the infected are aware.
"""

from __future__ import annotations

import itertools

import igraph as ig
import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, ensemble, simulate
from unde.engines.e1_awareness import AWARE, INFECTED, UNAWARE, step
from unde.substrates import multilayer
from unde.substrates.multilayer import MultilayerGraph
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]


def _layers(n: int, information: list[tuple[int, int]], contact: list[tuple[int, int]]) -> MultilayerGraph:
    def graph(edges: list[tuple[int, int]]) -> StaticGraph:
        e = np.asarray(edges, np.int64).reshape(-1, 2)
        return StaticGraph.from_edges(n, e[:, 0], e[:, 1])

    return multilayer([graph(information), graph(contact)])


# ------------------------------------------------------- one step, by hand
def test_one_step_follows_the_trees_of_figure_2() -> None:
    """Five nodes; node 0 is infected, node 1 aware, the others unaware.
    Talk: 0-2, 1-2, 1-3.  Contact: 0-1, 0-2, 0-4.  Every outcome below is
    worked out from Fig. 2 for the uniform numbers given."""
    m = _layers(5, [(0, 2), (1, 2), (1, 3)], [(0, 1), (0, 2), (0, 4)])
    a, b = m.layers[0].to_scipy(), m.layers[1].to_scipy()
    lam, delta, beta, mu, gamma = 0.3, 0.6, 0.5, 0.4, 0.2
    codes = np.array([INFECTED, AWARE, UNAWARE, UNAWARE, UNAWARE], np.int8)

    def after(first: list[float], second: list[float], third: list[float]) -> list[int]:
        return step(codes, a, b, lam, delta, beta, mu, gamma, np.array([first, second, third])).tolist()

    # node 0 (AI): forgets (0.5 < δ) and recovers (0.3 < μ): unaware susceptible
    # node 1 (AS): keeps awareness (0.7 ≥ δ); infected with γβ = 0.1: 0.05 < 0.1 infected
    # node 2 (US): two aware neighbours, told with 1 − 0.7² = 0.51: 0.5 < 0.51 aware; then γβ: 0.2 ≥ 0.1 stays
    # node 3 (US): one aware neighbour, 0.3: 0.31 ≥ 0.3 stays unaware; no infected neighbour
    # node 4 (US): nobody to tell it; infected with β = 0.5: 0.49 < 0.5 infected, and so aware
    assert after([0.5, 0.7, 0.5, 0.31, 0.0], [0.0, 0.05, 0.2, 0.0, 0.49], [0.3, 0.0, 0.0, 0.0, 0.0]) == [
        UNAWARE, INFECTED, AWARE, UNAWARE, INFECTED]
    # node 0: keeps awareness, recovers (aware susceptible); node 1: forgets (0.59 < δ) and is then
    # infected with the full β (0.3 < 0.5); node 2: not told (0.51), infected with β (0.4 < 0.5);
    # node 3: told (0.29 < 0.3); node 4: 0.5 ≥ β, stays
    assert after([0.6, 0.59, 0.51, 0.29, 0.9], [0.0, 0.3, 0.4, 0.0, 0.5], [0.39, 0.0, 0.0, 0.0, 0.0]) == [
        AWARE, INFECTED, INFECTED, AWARE, UNAWARE]
    # node 0: forgets but does not recover (0.4 ≥ μ): still infected, so aware again;
    # node 1: forgets, not infected (0.5 ≥ β): unaware susceptible
    assert after([0.1, 0.1, 0.9, 0.9, 0.9], [0.0, 0.5, 0.9, 0.9, 0.9], [0.4, 0.0, 0.0, 0.0, 0.0]) == [
        INFECTED, UNAWARE, UNAWARE, UNAWARE, UNAWARE]


# -------------------------------------------- exact chain of a small case
def _exact_chain(information: Floats, contact: Floats, lam: float, delta: float, beta: float, mu: float,
                 gamma: float) -> tuple[list[tuple[int, ...]], Floats]:
    """Transition matrix over all 3^N configurations, written from Fig. 2 of
    the source node by node; shares nothing with the engine."""
    n = information.shape[0]
    configs = list(itertools.product((0, 1, 2), repeat=n))
    index = {c: i for i, c in enumerate(configs)}
    matrix = np.zeros((len(configs), len(configs)))
    for c in configs:
        per_node = []
        for i in range(n):
            aware_nb = sum(1 for j in range(n) if information[j, i] and c[j] >= 1)
            infected_nb = sum(1 for j in range(n) if contact[j, i] and c[j] == 2)
            r = (1 - lam) ** aware_nb            # not told by any neighbour
            q_u = (1 - beta) ** infected_nb      # not infected, if unaware
            q_a = (1 - gamma * beta) ** infected_nb
            if c[i] == 2:    # tree (a)
                p = {0: delta * mu, 1: (1 - delta) * mu, 2: 1 - mu}
            elif c[i] == 0:  # tree (b)
                p = {0: r * q_u, 1: (1 - r) * q_a, 2: (1 - r) * (1 - q_a) + r * (1 - q_u)}
            else:            # tree (c)
                p = {0: delta * q_u, 1: (1 - delta) * q_a, 2: delta * (1 - q_u) + (1 - delta) * (1 - q_a)}
            per_node.append(p)
        for d in configs:
            matrix[index[c], index[d]] = np.prod([per_node[i][d[i]] for i in range(n)])
    return configs, matrix


@pytest.mark.parametrize(("gamma", "steps"), [(0.0, 3), (0.5, 4), (1.0, 2)])
def test_simulated_counts_match_the_exact_markov_chain(gamma: float, steps: int) -> None:
    """Three nodes, different links in the two layers, node 0 infected at the
    start.  The distribution of (aware susceptible, aware infected) counts
    after a few steps, over 30000 runs, against the exact chain."""
    m = _layers(3, [(0, 1), (1, 2)], [(0, 2), (1, 2)])
    lam, delta, beta, mu = 0.45, 0.35, 0.55, 0.3
    configs, matrix = _exact_chain(m.layers[0].to_scipy().toarray(), m.layers[1].to_scipy().toarray(),
                                   lam, delta, beta, mu, gamma)
    assert np.allclose(matrix.sum(axis=1), 1.0)
    dist = np.zeros(len(configs))
    dist[configs.index((2, 0, 0))] = 1.0
    for _ in range(steps):
        dist = dist @ matrix
    exact: dict[tuple[int, int], float] = {}
    for c, w in zip(configs, dist, strict=True):
        key = (c.count(1), c.count(2))
        exact[key] = exact.get(key, 0.0) + float(w)

    runs = 30_000
    out = ensemble("PM-014", m, n=runs, initial=[0], seed=11, max_steps=steps, infect=beta, recover=mu,
                   inform=lam, forget=delta, attenuation=gamma)
    aware_s = out.scalars["final_aware_susceptible"]
    aware_i = out.scalars["final_aware_infected"]
    for key, p in exact.items():
        seen = float(np.mean((aware_s == key[0]) & (aware_i == key[1])))
        assert abs(seen - p) < 5 * np.sqrt(p * (1 - p) / runs) + 1e-9, (key, seen, p)
    assert sum(exact.values()) == pytest.approx(1.0)


# -------------------------------------- the source's equations and figure
def _figure_3_multiplex(seed: int, n: int = 1000, extra: int = 400) -> MultilayerGraph:
    """The recipe of the Fig. 3 caption: contact layer with power-law degrees
    (exponent 2.5) wired at random; talk layer the same links plus 400 random
    new ones.  The source does not give its smallest and largest degree; here
    2 and sqrt(n), so that a simple graph exists."""
    rng = np.random.default_rng(seed)
    ks = np.arange(2, int(np.sqrt(n)) + 1)
    pk = ks ** -2.5
    deg = rng.choice(ks, size=n, p=pk / pk.sum())
    if deg.sum() % 2:
        deg[0] += 1
    e = np.asarray(ig.Graph.Degree_Sequence(deg.tolist(), method="vl").get_edgelist(), np.int64)
    have = {(int(a), int(b)) for a, b in e} | {(int(b), int(a)) for a, b in e}
    add: list[tuple[int, int]] = []
    while len(add) < extra:
        i, j = (int(v) for v in rng.integers(n, size=2))
        if i != j and (i, j) not in have:
            have.update({(i, j), (j, i)})
            add.append((i, j))
    both = np.vstack([e, np.asarray(add, np.int64)])
    return multilayer([StaticGraph.from_edges(n, both[:, 0], both[:, 1]),
                       StaticGraph.from_edges(n, e[:, 0], e[:, 1])])


@pytest.fixture(scope="module")
def figure_3() -> MultilayerGraph:
    return _figure_3_multiplex(1)


def _eq_2_dense(a: Floats, b: Floats, lam: float, delta: float, beta: float, mu: float, gamma: float,
                start: float, steps: int) -> tuple[float, float]:
    """Eqs. 1 and 2 of the source with explicit products over neighbours."""
    n = a.shape[0]
    ai, as_, us = np.full(n, start), np.zeros(n), np.full(n, 1 - start)
    for _ in range(steps):
        r = np.prod(1 - a * ((ai + as_) * lam)[:, None], axis=0)
        q_a = np.prod(1 - b * (ai * gamma * beta)[:, None], axis=0)
        q_u = np.prod(1 - b * (ai * beta)[:, None], axis=0)
        us, as_, ai = (ai * delta * mu + us * r * q_u + as_ * delta * q_u,
                       ai * (1 - delta) * mu + us * (1 - r) * q_a + as_ * (1 - delta) * q_a,
                       ai * (1 - mu) + us * ((1 - r) * (1 - q_a) + r * (1 - q_u))
                       + as_ * (delta * (1 - q_u) + (1 - delta) * (1 - q_a)))
    return float(np.mean(as_ + ai)), float(np.mean(ai))


def test_markov_chain_equations_are_eqs_1_and_2() -> None:
    """The library's iteration of the source's equations against a dense
    version written out product by product, on a small multiplex."""
    m = _figure_3_multiplex(5, n=60, extra=30)
    a, b = m.layers[0].to_scipy().toarray(), m.layers[1].to_scipy().toarray()
    for lam, beta, gamma in ((0.15, 0.5, 0.0), (0.4, 0.3, 0.5), (0.0, 0.6, 1.0)):
        got = analytic.awareness_epidemic_markov_chain(m, lam, 0.6, beta, 0.4, gamma, steps=40, tol=0.0)
        aware, infected = _eq_2_dense(a, b, lam, 0.6, beta, 0.4, gamma, 0.2, 40)
        assert got["iterations"] == 40
        assert got["aware"] == pytest.approx(aware, abs=1e-12)
        assert got["infected"] == pytest.approx(infected, abs=1e-12)


def test_simulation_agrees_with_the_markov_chain_equations_as_in_figure_3(figure_3: MultilayerGraph) -> None:
    """δ = 0.6, μ = 0.4, λ = 0.15, γ = 0, a fifth of the nodes infected at the
    start (Fig. 3 caption).  The source reports that its equations are within
    about 2% of simulation on average, with the simulation below the
    equations just above the onset (Fig. 3).  Here: within 0.03 for β ≥ 0.5,
    and for β = 0.2 and 0.3 the simulation lies below by less than 0.05.
    (Measured: differences 0.005 to 0.022 for β ≥ 0.5; 0.038 and 0.035 below.)"""
    for beta in (0.2, 0.3, 0.5, 0.8, 1.0):
        theory = analytic.awareness_epidemic_markov_chain(figure_3, 0.15, 0.6, beta, 0.4)
        runs = ensemble("PM-014", figure_3, n=12, initial=200, seed=3, max_steps=400, infect=beta)
        infected = float(runs.scalars["late_mean_infected_fraction"].mean())
        aware = float(runs.scalars["late_mean_aware_fraction"].mean())
        if beta >= 0.5:
            assert abs(infected - theory["infected"]) < 0.03, (beta, infected, theory["infected"])
            assert abs(aware - theory["aware"]) < 0.03, (beta, aware, theory["aware"])
        else:
            assert 0.0 < theory["infected"] - infected < 0.05, (beta, infected, theory["infected"])
            assert 0.0 < theory["aware"] - aware < 0.07, (beta, aware, theory["aware"])


def test_levels_read_from_figure_3(figure_3: MultilayerGraph) -> None:
    """Values read by eye from Fig. 3 of the source (to about 0.02), for a
    network that is another draw of the same recipe: infected fraction 0.56
    and aware fraction 0.82 at β = 1; infected about 0.44 at β = 0.5; aware
    fraction about 0.19 where no infection persists (β = 0.05)."""
    def late(beta: float) -> tuple[float, float]:
        runs = ensemble("PM-014", figure_3, n=12, initial=200, seed=7, max_steps=400, infect=beta)
        return (float(runs.scalars["late_mean_infected_fraction"].mean()),
                float(runs.scalars["late_mean_aware_fraction"].mean()))

    infected, aware = late(1.0)
    assert infected == pytest.approx(0.56, abs=0.03) and aware == pytest.approx(0.82, abs=0.03)
    assert late(0.5)[0] == pytest.approx(0.44, abs=0.03)
    infected, aware = late(0.05)
    assert infected == 0.0 and aware == pytest.approx(0.19, abs=0.03)


def test_onset_of_the_epidemic_is_eq_5(figure_3: MultilayerGraph) -> None:
    """β_c = μ/Λ_max(H).  Below the onset of awareness λ_c = δ/Λ_max(A) it is
    μ/Λ_max(B); above, awareness raises it (the source's meta-critical point).
    The source's own equations (Eq. 2), started from a small infected share,
    lose the infection just below β_c and keep it just above."""
    delta, mu = 0.6, 0.4
    # against dense matrices on a multiplex of 150 nodes
    small = _figure_3_multiplex(5, n=150, extra=60)
    a, b = (layer.to_scipy().toarray() for layer in small.layers)
    top_a, top_b = float(np.linalg.eigvalsh(a)[-1]), float(np.linalg.eigvalsh(b)[-1])
    assert analytic.awareness_onset(small, delta) == pytest.approx(delta / top_a, rel=1e-9)
    for lam in (0.0, 0.5 * delta / top_a):
        assert analytic.awareness_epidemic_threshold(small, lam, delta, mu) == pytest.approx(mu / top_b, rel=1e-6)
    # with γ = 1 awareness does not protect and the onset is that of the contact layer alone
    assert analytic.awareness_epidemic_threshold(small, 0.3, delta, mu, 1.0) == pytest.approx(mu / top_b, rel=1e-9)
    for lam, gamma in ((0.3, 0.0), (0.5, 0.4)):
        p_aware = analytic.awareness_alone_stationary(small, lam, delta)
        assert p_aware.mean() > 0.1
        h = b * (1.0 - (1.0 - gamma) * p_aware)[None, :]   # h_ji = (1 − (1 − γ) p_i^A) b_ji, text below Eq. 4
        top_h = float(np.max(np.linalg.eigvals(h).real))
        assert analytic.awareness_epidemic_threshold(small, lam, delta, mu, gamma) == pytest.approx(mu / top_h,
                                                                                                   rel=1e-6)
        assert mu / top_h > 1.05 * mu / top_b

    # the multiplex of Fig. 3: λ = 0.15 is above the onset of awareness and moves the epidemic's onset
    # (measured: 0.085 against 0.049 without awareness; Fig. 3 shows the infection starting near 0.09)
    assert analytic.awareness_onset(figure_3, delta) < 0.15
    critical = analytic.awareness_epidemic_threshold(figure_3, 0.15, delta, mu)
    assert critical > 1.5 * analytic.awareness_epidemic_threshold(figure_3, 0.0, delta, mu)
    assert critical == pytest.approx(0.09, abs=0.015)
    below = analytic.awareness_epidemic_markov_chain(figure_3, 0.15, delta, 0.9 * critical, mu,
                                                     initial_infected=0.01, steps=20_000)
    above = analytic.awareness_epidemic_markov_chain(figure_3, 0.15, delta, 1.1 * critical, mu,
                                                     initial_infected=0.01, steps=20_000)
    assert below["infected"] < 1e-6 < 1e-3 < above["infected"]


def test_infection_dies_out_below_the_onset_and_persists_above(figure_3: MultilayerGraph) -> None:
    critical = analytic.awareness_epidemic_threshold(figure_3, 0.15, 0.6, 0.4)
    low = ensemble("PM-014", figure_3, n=10, initial=200, seed=5, max_steps=400, infect=0.5 * critical)
    high = ensemble("PM-014", figure_3, n=10, initial=200, seed=5, max_steps=400, infect=3.0 * critical)
    assert np.all(low.scalars["final_aware_infected"] == 0)
    assert np.all(high.scalars["late_mean_infected_fraction"] > 0.1)
    # without any infection awareness alone settles where the fixed point of the talk layer says
    alone = float(np.mean(analytic.awareness_alone_stationary(figure_3, 0.15, 0.6)))
    assert float(low.scalars["late_mean_aware_fraction"].mean()) == pytest.approx(alone, abs=0.03)


def test_a_run_reports_its_states_and_ends_when_all_are_unaware() -> None:
    m = _layers(4, [(0, 1), (1, 2), (2, 3)], [(0, 1), (2, 3)])
    r = simulate("PM-014", m, initial=[0], seed=1, infect=0.0, recover=1.0, inform=0.0, forget=1.0)
    # node 0 forgets and recovers in the first step; nothing can happen after that
    assert r.stop_reason == "absorbed" and r.scalars["steps"] == 1
    assert r.series["unaware susceptible"].tolist() == [3.0, 4.0]
    assert r.series["aware infected"].tolist() == [1.0, 0.0]
    r = simulate("PM-014", m, initial=[0], seed=1, max_steps=50, infect=1.0, recover=0.0)
    # with certain infection and no recovery the infection fills node 0's contact component only
    assert r.node["final_state"].tolist()[:2] == [INFECTED, INFECTED]
    assert INFECTED not in r.node["final_state"].tolist()[2:]
    total = sum(r.series[name] for name in ("unaware susceptible", "aware susceptible", "aware infected"))
    assert np.all(total == 4)
    with pytest.raises(ValueError, match="static substrates"):
        simulate("PM-014", m.layers[0], infect=0.2)
