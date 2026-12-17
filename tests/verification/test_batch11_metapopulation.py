"""Verification of PM-159, the metapopulation reaction-diffusion process,
against Colizza, Pastor-Satorras, Vespignani (2007), read as arXiv
cond-mat/0703129v1.

Two kinds of check: exact ones (a small case whose Markov chain is computed
here independently, and the degree-proportional occupation of a random walk),
and the results the source publishes (the thresholds of the two reaction
types, the dependence of the densities on the degree, and curve heights read
from its Figs. 2 and 3).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import stats

from unde import analytic, ensemble, simulate
from unde.engines.e4_metapop import react_and_move
from unde.substrates import barabasi_albert, metrics
from unde.substrates.static import StaticGraph

#: a triangle 0-1-2 with a fourth node hanging from node 0: degrees 3, 2, 2, 1
_SMALL_EDGES = ((0, 1), (1, 2), (0, 2), (0, 3))


def _small_graph() -> StaticGraph:
    e = np.array(_SMALL_EDGES)
    return StaticGraph.from_edges(4, e[:, 0], e[:, 1])


def _exact_active_count(mu: float, beta: float, per_contact: bool, passive_moves: bool,
                        steps: int) -> np.ndarray:
    """Distribution of the number of B particles after ``steps`` steps for three
    particles on the small graph, the first one B at the start and all placed
    uniformly: the Markov chain over (node, kind) of every particle, built from
    the rule in the source's Methods without using the engine."""
    neighbours: dict[int, list[int]] = {i: [] for i in range(4)}
    for u, v in _SMALL_EDGES:
        neighbours[u].append(v)
        neighbours[v].append(u)
    single = [(node, kind) for node in range(4) for kind in (0, 1)]  # kind 1 is B
    states = list(itertools.product(single, repeat=3))
    index = {s: i for i, s in enumerate(states)}
    transition = np.zeros((len(states), len(states)))
    for s, i in index.items():
        per_particle = []
        for node, kind in s:
            b = sum(1 for other, k in s if other == node and k == 1)
            here = sum(1 for other, _ in s if other == node)
            if kind == 1:
                p_b = 1.0 - mu
            else:
                p_b = 1.0 - (1.0 - (beta / here if per_contact else beta)) ** b
            options: dict[tuple[int, int], float] = {}
            for new_kind, p_kind in ((1, p_b), (0, 1.0 - p_b)):
                if new_kind == 1 or passive_moves:
                    for to in neighbours[node]:
                        options[(to, new_kind)] = p_kind / len(neighbours[node])
                else:
                    options[(node, new_kind)] = p_kind
            per_particle.append(options)
        for combo in itertools.product(*(o.items() for o in per_particle)):
            target = tuple(c[0] for c in combo)
            transition[i, index[target]] += float(np.prod([c[1] for c in combo]))
    assert np.allclose(transition.sum(axis=1), 1.0)
    start = np.zeros(len(states))
    for nodes in itertools.product(range(4), repeat=3):
        start[index[((nodes[0], 1), (nodes[1], 0), (nodes[2], 0))]] = 1.0 / 64.0
    final = start @ np.linalg.matrix_power(transition, steps)
    count = np.zeros(4)
    for s, i in index.items():
        count[sum(k for _, k in s)] += final[i]
    return count


@pytest.mark.parametrize(("reaction", "a_moves"),
                         [("type-I", "yes"), ("type-I", "no"), ("type-II", "yes"), ("type-II", "no")],
                         ids=["type-I-yes", "type-I-no", "type-II-yes", "type-II-no"])
def test_three_particles_on_four_nodes_follow_the_exact_markov_chain(reaction: str, a_moves: str) -> None:
    """Three particles (one B) on a four-node graph, five steps: the number of
    B particles at the end against its exact distribution, computed from the
    full Markov chain of 512 states.  Chi-square test over 20 000 runs.  This
    checks the reaction probabilities, that both reactions use the numbers at
    the start of the step, that reaction comes before diffusion, and who moves."""
    mu, beta, steps, runs = 0.3, 0.6, 5, 20_000
    exact = _exact_active_count(mu, beta, reaction == "type-II", a_moves == "yes", steps)
    assert exact.sum() == pytest.approx(1.0, abs=1e-12)
    e = ensemble("PM-159", _small_graph(), n=runs, seed=21, max_steps=steps, mu=mu, beta=beta,
                 density=0.75, active_share=1 / 3, reaction=reaction, a_moves=a_moves)
    assert set(e.scalars["particles"]) == {3}
    seen = np.bincount(np.round(3 * e.scalars["final_active_share"]).astype(int), minlength=4)
    assert seen.sum() == runs
    assert stats.chisquare(seen, exact * runs).pvalue > 0.01
    # a run that lost its last B particle stopped there, and only such a run stopped early
    gone = e.scalars["final_active_share"] == 0
    assert np.array_equal(gone, e.scalars["extinct"] == 1)
    assert np.all(e.scalars["steps"][~gone] == steps)
    assert seen[0] / runs == pytest.approx(exact[0], abs=4 * np.sqrt(exact[0] * (1 - exact[0]) / runs))


def test_particles_are_conserved_and_settle_in_proportion_to_degree() -> None:
    """Without reactions (µ = β = 0) every particle is a random walker, found on
    a node of degree k with probability k / 2E in the long run (the source's
    'linear in k').  After 300 steps on a connected network that is not
    bipartite the numbers of particles on the nodes are one multinomial draw
    with those probabilities: chi-square test.  The number of particles of each
    kind never changes."""
    g = barabasi_albert(150, 3, seed=5)
    degree = np.asarray(g.out_degree, np.float64)
    r = simulate("PM-159", g, seed=6, mu=0.0, beta=0.0, density=400.0, active_share=0.25, max_steps=300)
    assert r.stop_reason == "step-limit"
    a, b = r.node["passive_particles"], r.node["active_particles"]
    assert a.sum() == 45_000 and b.sum() == 15_000
    assert np.all(r.series["A particles per node"] == 300.0)
    assert np.all(r.series["B particles per node"] == 100.0)
    expected = degree / degree.sum()
    assert stats.chisquare(a, expected * a.sum()).pvalue > 0.01
    assert stats.chisquare(b, expected * b.sum()).pvalue > 0.01
    # A particles that do not move stay where they were put: uniform over the nodes
    r = simulate("PM-159", g, seed=6, mu=0.0, beta=0.0, density=400.0, active_share=0.25,
                 a_moves="no", max_steps=300)
    a = r.node["passive_particles"]
    assert stats.chisquare(a).pvalue > 0.01
    assert stats.chisquare(r.node["active_particles"], expected * 15_000).pvalue > 0.01


def test_step_function_keeps_every_particle() -> None:
    """One call of the step function: the same particles before and after, no
    A created or lost except by the two reactions, and moves only along links."""
    g = _small_graph()
    rng = np.random.default_rng(1)
    position = rng.integers(0, 4, 2000).astype(np.int64)
    active = rng.random(2000) < 0.5
    degree = np.asarray(g.out_degree, np.int64)
    new_position, new_active = react_and_move(position, active, np.asarray(g.indptr, np.int64), g.indices,
                                              degree, 0.3, 0.2, False, False, rng)
    assert new_position.shape == position.shape and new_active.dtype == np.bool_
    linked = g.to_scipy().toarray() > 0
    moved = new_position != position
    assert np.all(linked[position[moved], new_position[moved]])
    # with A at rest, exactly the particles that are B after the reaction have moved
    assert np.array_equal(moved, new_active)


def _network() -> StaticGraph:
    """A network with hubs: 5000 nodes grown by preferential attachment."""
    return barabasi_albert(5000, 2, seed=2)


def test_type_one_thresholds_of_the_source() -> None:
    """Type I reaction, µ/β = 2 as in Fig. 2.  With A at rest B dies out below
    the density µ/β = 2 and persists above it, whatever the network.  With A
    moving B persists at a density below 2, because the network has hubs
    (Eq. 6: ρc = <k>²/<k²> µ/β, here 0.86), and dies out well below Eq. 6."""
    g = _network()
    k1, k2 = metrics.degree_moments(g)
    assert analytic.metapopulation_critical_density(0.5, 0.25) == 2.0
    rho_c = analytic.metapopulation_critical_density(0.5, 0.25, k1, k2)
    assert rho_c == pytest.approx(2.0 * k1 * k1 / k2) and 0.8 < rho_c < 0.9

    def run(density: float, a_moves: str, steps: int = 1000) -> tuple[str, float]:
        r = simulate("PM-159", g, seed=4, density=density, a_moves=a_moves, max_steps=steps)
        return r.stop_reason, float(r.scalars["late_mean_active_share"])

    # A at rest: the threshold is 2
    for density in (1.2, 1.5):
        assert run(density, "no", 5000)[0] == "absorbed"
    why, share = run(3.0, "no")
    assert why == "step-limit" and share > 0.15
    # A moving: active at 1.2 and 1.5, where A at rest was absorbed
    for density in (1.2, 1.5):
        why, share = run(density, "yes")
        assert why == "step-limit" and share > 0.1
    # and absorbed at half the mean-field threshold of Eq. 6
    assert run(0.5 * rho_c, "yes", 5000)[0] == "absorbed"


def test_type_two_threshold_of_the_source() -> None:
    """Type II reaction (Fig. 3, ρ = 20): B dies out for β/µ below 1 and
    persists for β/µ = 1.5, whether A moves or not, and the same at four times
    the density, which would move the threshold of a type I reaction fourfold.

    (The source's statement that the density does not matter is a mean-field
    one.  In the simulation it holds at these densities; at ρ = 5 the
    threshold lies between β/µ = 1.2 and 1.5, which is recorded in the spec
    and not asserted here.)"""
    g = barabasi_albert(2000, 2, seed=2)
    for a_moves in ("no", "yes"):
        for density in (20.0, 80.0):
            r = simulate("PM-159", g, seed=4, reaction="type-II", a_moves=a_moves, density=density,
                         mu=0.5, beta=0.4, max_steps=3000)
            assert r.stop_reason == "absorbed"
            r = simulate("PM-159", g, seed=4, reaction="type-II", a_moves=a_moves, density=density,
                         mu=0.5, beta=0.75, max_steps=600)
            assert r.stop_reason == "step-limit"
            assert float(r.scalars["late_mean_active_share"]) > 0.15


def _per_class(values: np.ndarray, degree: np.ndarray) -> list[tuple[float, float, float]]:
    """(particles, nodes, summed degree) in four classes of degree."""
    out = []
    for low, high in ((2, 2), (3, 4), (5, 9), (10, 10**9)):
        mask = (degree >= low) & (degree <= high)
        out.append((float(values[mask].sum()), float(mask.sum()), float(degree[mask].sum())))
    return out


def test_density_per_degree_class_as_in_figure_2() -> None:
    """Bottom panels of Fig. 2 (type I).  With A at rest and the density just
    above the threshold, the number of A particles per node is the same for
    every degree, while that of B grows in proportion to the degree.  With A
    moving both grow in proportion to the degree.

    One snapshot of 10 000 nodes after 2000 steps, nodes pooled into four
    classes of degree.  A class holding c particles is compared with its
    expected share within 5 sqrt(c): particle numbers scatter like Poisson
    counts, a little more for B because new B particles appear where B
    particles already are."""
    g = barabasi_albert(10_000, 2, seed=2)
    degree = np.asarray(g.out_degree)

    def check(values: np.ndarray, proportional_to_degree: bool) -> None:
        classes = _per_class(values, degree)
        total = sum(c[0] for c in classes)
        weight = sum(c[2] if proportional_to_degree else c[1] for c in classes)
        for count, nodes, k_sum in classes:
            expected = total * (k_sum if proportional_to_degree else nodes) / weight
            assert abs(count - expected) < 5.0 * np.sqrt(expected), (count, expected)

    r = simulate("PM-159", g, seed=3, a_moves="no", density=2.3, max_steps=2000)
    assert r.stop_reason == "step-limit"
    a, b = r.node["passive_particles"], r.node["active_particles"]
    check(a, proportional_to_degree=False)
    check(b, proportional_to_degree=True)
    # flat against proportional is a real difference: the top class has 6 times the mean degree of the bottom one
    classes = _per_class(a, degree)
    assert classes[3][2] / classes[3][1] > 6 * classes[0][2] / classes[0][1]
    # the level of A is a little above µ/β = 2, as in the figure (about 2.3 there)
    assert 2.0 < a.mean() < 2.3

    r = simulate("PM-159", g, seed=3, a_moves="yes", density=3.0, max_steps=2000)
    check(r.node["passive_particles"], proportional_to_degree=True)
    check(r.node["active_particles"], proportional_to_degree=True)


def test_active_shares_read_from_figures_2_and_3() -> None:
    """Heights of the published curves, read from the figures to about ±0.02.
    Fig. 2, type I with A at rest (the curves for all three networks coincide):
    ρB/ρ about 0.22 at ρ = 3 and 0.37 at ρ = 4.  Fig. 3, type II at ρ = 20: about
    0.23 at β/µ = 1.5 and 0.35 at β/µ = 1.9.

    The source does not state µ and β separately; these heights are met with
    the default µ = 0.5 (and not with µ = 0.1 or µ = 1, see the spec).  The
    tolerance of 0.03 is the reading error of the figure plus the difference
    between the source's networks and the one used here.  The mean-field
    values, 1 − µ/(βρ) and 1 − µ/β, lie well above the simulated ones."""
    g = _network()
    for density, published in ((3.0, 0.22), (4.0, 0.37)):
        r = simulate("PM-159", g, seed=4, a_moves="no", density=density, max_steps=1000)
        share = float(r.scalars["late_mean_active_share"])
        assert share == pytest.approx(published, abs=0.03)
        assert share < analytic.metapopulation_mean_field_active_share(0.5, 0.25, density) - 0.08
    small = barabasi_albert(2000, 2, seed=2)
    for ratio, published in ((1.5, 0.23), (1.9, 0.35)):
        r = simulate("PM-159", small, seed=4, reaction="type-II", a_moves="no", density=20.0,
                     beta=0.5 * ratio, max_steps=600)
        share = float(r.scalars["late_mean_active_share"])
        assert share == pytest.approx(published, abs=0.03)
        assert share < analytic.metapopulation_mean_field_active_share(0.5, 0.5 * ratio) - 0.08
    # the figure heights depend on µ at a fixed ratio µ/β: far off with µ = 0.1
    r = simulate("PM-159", g, seed=4, a_moves="no", density=4.0, mu=0.1, beta=0.05, max_steps=1500)
    assert float(r.scalars["late_mean_active_share"]) > 0.37 + 0.06
