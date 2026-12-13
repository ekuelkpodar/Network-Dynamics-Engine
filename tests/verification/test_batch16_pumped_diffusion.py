"""Verification of diffusion with a source and a leak, the registry's
'insulated heat diffusion' (PM-147).

Source: Vandin, Upfal, Raphael, 'Algorithms for Detecting Significantly
Mutated Pathways in Cancer', J. Comput. Biol. 18 (2011), Sec. 2.2:
df/dt = -(L + gamma I) f + b_s, equilibrium f = (L + gamma I)^-1 b_s.

The source's numbers come from its protein network and mutation data, which
are not available here, so no published number is compared.  The checks are:
a case solved by hand, the equilibrium against a dense matrix inverse, the
time course against a numerical integration of the differential equation
with a general solver and against the eigenvectors of the Laplacian matrix,
closed forms on the complete graph and the star, the engine's two ways of
computing (dense eigenvectors for small networks, conjugate gradients and
the action of the matrix exponential for large ones) against each other and
against the dense inverse, and the source's qualitative claim (its Fig. 1)
that two nodes joined through a hub influence each other less than two nodes
joined along a chain.

The source also says that 'in general the influence is not symmetric'.  With
the matrices it defines the influence on an undirected network is symmetric;
a test records that (docs/REGISTRY_ISSUES.md 19.F.3).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import unde
import unde.analytic as an
from unde.engines.e3_pumped import DENSE_LIMIT
from unde.substrates.static import StaticGraph

MODEL = "PM-147"


def _run(graph: StaticGraph, source: int, gamma: float, **stop: float) -> unde.RunResult:
    return unde.simulate(MODEL, graph, params={"gamma": gamma}, seed=1,
                         initial={"mode": "nodes", "nodes": [source]}, **stop)


def _dense_laplacian(graph: StaticGraph) -> np.ndarray:
    a = graph.to_scipy().toarray()
    return np.diag(a.sum(axis=1)) - a


def test_two_nodes_by_hand() -> None:
    # nodes 0 (source) and 1 joined by one link, gamma = 1:
    #   steady state: 2 f0 - f1 = 1 and 2 f1 - f0 = 0, so f0 = 2/3 and f1 = 1/3
    #   in time: the sum s = f0 + f1 obeys s' = 1 - s, the difference d = f0 - f1 obeys d' = 1 - 3 d
    g = unde.graphs.path(2)
    run = _run(g, 0, 1.0)
    assert run.stop_reason == "absorbed" and run.scalars["settled"] == 1
    assert np.allclose(run.node["steady_state"], [2 / 3, 1 / 3], atol=1e-14)
    assert np.allclose(run.node["amount"], [2 / 3, 1 / 3], atol=1e-11)
    t = run.t
    assert t[0] == 0.0 and np.allclose(np.diff(t), 0.25)  # steps of 1 / (4 gamma)
    total, diff = 1 - np.exp(-t), (1 - np.exp(-3 * t)) / 3
    assert np.allclose(run.series["total amount"], total, atol=1e-12)
    assert np.allclose(run.series["amount at the source"], (total + diff) / 2, atol=1e-12)
    # the run ends when the furthest amount is within 1e-12 of its steady value (relative to 2/3)
    assert run.scalars["largest_gap"] <= 1e-12 * 2 / 3
    assert run.series["largest distance from the steady state"][-2] > 1e-12 * 2 / 3


def test_steady_state_is_the_inverse_of_the_leaky_laplacian() -> None:
    graphs = [unde.graphs.erdos_renyi(60, 3.0, seed=4), unde.graphs.barabasi_albert(80, 2, seed=2),
              unde.graphs.lattice([6, 5], periodic=False), unde.graphs.star(9)]
    for g in graphs:
        for gamma in (0.3, 8.0):
            inverse = np.linalg.inv(_dense_laplacian(g) + gamma * np.eye(g.n_nodes))
            assert np.allclose(an.pumped_diffusion_influence(g, gamma), inverse, atol=1e-13)
            for source in (0, g.n_nodes // 2):
                run = _run(g, source, gamma)
                assert run.stop_reason == "absorbed"
                assert np.allclose(run.node["steady_state"], inverse[:, source], atol=1e-13)
                assert np.allclose(run.node["amount"], inverse[:, source], atol=1e-11)
                assert run.scalars["steady_at_source"] == pytest.approx(inverse[source, source])
                # the equilibrium satisfies the equation: inflow = leak + net flow to the neighbours
                b = np.zeros(g.n_nodes)
                b[source] = 1.0
                residual = (_dense_laplacian(g) + gamma * np.eye(g.n_nodes)) @ run.node["steady_state"] - b
                assert np.abs(residual).max() < 1e-12


def test_time_course_matches_the_eigenvector_solution() -> None:
    g = unde.graphs.erdos_renyi(40, 4.0, seed=7)
    gamma, source = 0.8, 5
    for steps in (1, 3, 10, 40):
        run = _run(g, source, gamma, max_steps=steps)
        assert run.stop_reason == "step-limit"
        time = steps / (4 * gamma)
        assert run.scalars["time"] == pytest.approx(time)
        exact = an.pumped_diffusion_amounts(g, gamma, source, time)
        assert np.allclose(run.node["amount"], exact, atol=1e-12)
        assert run.scalars["at_source"] == pytest.approx(exact[source])
    assert np.allclose(an.pumped_diffusion_amounts(g, gamma, source, 1e6),
                       an.pumped_diffusion_influence(g, gamma)[:, source], atol=1e-13)


def test_time_course_matches_a_numerical_integration_of_the_equation() -> None:
    """df/dt = -(L + gamma I) f + b_s from f = 0, integrated with a general
    solver that knows nothing of the engine."""
    g = unde.graphs.barabasi_albert(30, 2, seed=5)
    gamma, source = 2.0, 3
    matrix = _dense_laplacian(g) + gamma * np.eye(g.n_nodes)
    b = np.zeros(g.n_nodes)
    b[source] = 1.0
    run = _run(g, source, gamma, max_steps=12)
    solved = solve_ivp(lambda _, f: b - matrix @ f, (0.0, run.t[-1]), np.zeros(g.n_nodes),
                       t_eval=run.t, rtol=1e-10, atol=1e-13)
    assert solved.success
    assert np.allclose(solved.y[:, -1], run.node["amount"], atol=1e-9)
    assert np.allclose(solved.y.sum(axis=0), run.series["total amount"], atol=1e-9)
    assert np.allclose(solved.y[source], run.series["amount at the source"], atol=1e-9)


def test_complete_graph_closed_form() -> None:
    n, gamma = 7, 1.5
    g = unde.graphs.complete(n)
    # steady state by hand: the source holds (gamma + 1) / (gamma (gamma + n)), every other node
    # 1 / (gamma (gamma + n))
    at_source, elsewhere = an.pumped_diffusion_complete_graph(n, gamma)
    assert at_source == pytest.approx((gamma + 1) / (gamma * (gamma + n)))
    assert elsewhere == pytest.approx(1 / (gamma * (gamma + n)))
    run = _run(g, 2, gamma)
    assert run.node["steady_state"][2] == pytest.approx(at_source)
    assert np.allclose(np.delete(run.node["steady_state"], 2), elsewhere)
    for steps in (2, 9):
        part = _run(g, 2, gamma, max_steps=steps)
        at_source, elsewhere = an.pumped_diffusion_complete_graph(n, gamma, steps / (4 * gamma))
        assert part.node["amount"][2] == pytest.approx(at_source, abs=1e-13)
        assert np.allclose(np.delete(part.node["amount"], 2), elsewhere, atol=1e-13)


def test_total_amount_is_the_same_on_every_network() -> None:
    """Summing the equation over the nodes: d(total)/dt = 1 - gamma total."""
    gamma = 0.5
    for g, source in ((unde.graphs.ring(30), 0), (unde.graphs.star(12), 4),
                      (unde.graphs.erdos_renyi(50, 1.0, seed=3), 10)):  # the last is in several parts
        run = _run(g, source, gamma)
        expected = [an.pumped_diffusion_total(gamma, t) for t in run.t]
        assert np.allclose(run.series["total amount"], expected, atol=1e-12)
        assert run.scalars["steady_total"] == pytest.approx(1 / gamma)
        assert run.scalars["total"] == pytest.approx(1 / gamma, abs=1e-10)
        assert np.all(run.node["steady_state"] >= -1e-15)
        # the amounts rise monotonically at the source
        assert np.all(np.diff(run.series["amount at the source"]) >= -1e-15)
    # nothing reaches a node that no path joins to the source
    apart = StaticGraph.from_edges(4, [0, 2], [1, 3])
    assert np.all(_run(apart, 0, gamma).node["steady_state"][2:] == 0.0)


def test_influence_is_larger_along_a_chain_than_through_a_hub() -> None:
    """Fig. 1 of the source: two nodes two links apart, joined through a
    middle node.  The more other neighbours the middle node has, the less the
    two influence each other."""
    gamma = 8.0
    previous = np.inf
    for leaves in (2, 3, 10, 236):  # 2: a chain of three; 236: the degree of TP53 quoted in the source
        g = unde.graphs.star(leaves + 1)  # node 0 is the centre
        degree = np.diff(g.indptr)
        assert degree[0] == leaves and np.all(degree[1:] == 1)
        run = _run(g, 1, gamma)
        at_source, centre, other = an.pumped_diffusion_star(leaves, gamma)
        assert run.node["steady_state"][1] == pytest.approx(at_source)
        assert run.node["steady_state"][0] == pytest.approx(centre)
        assert np.allclose(run.node["steady_state"][2:], other)
        assert other == pytest.approx(1 / (gamma * (1 + gamma) * (leaves + gamma + 1)))  # by hand
        assert other < previous
        previous = other
    chain = an.pumped_diffusion_star(2, gamma)[2]
    hub = an.pumped_diffusion_star(236, gamma)[2]
    assert chain / hub == pytest.approx((236 + gamma + 1) / (2 + gamma + 1))  # about 22 times
    # and distance matters: along a path the influence falls from node to node
    along = _run(unde.graphs.path(8), 0, gamma).node["steady_state"]
    assert np.all(np.diff(along) < 0)


def test_influence_matrix_is_symmetric_on_an_undirected_network() -> None:
    """The source takes the smaller of i(g_j, g_k) and i(g_k, g_j) because 'in
    general the influence is not symmetric'.  With L = D - A of an undirected
    network, as the source defines it, the two are equal."""
    g = unde.graphs.barabasi_albert(60, 2, seed=9)
    influence = an.pumped_diffusion_influence(g, 8.0)
    assert np.abs(influence - influence.T).max() < 1e-15
    a, b = 3, 41
    assert _run(g, a, 8.0).node["steady_state"][b] == pytest.approx(_run(g, b, 8.0).node["steady_state"][a])


def test_large_networks_use_sparse_methods_with_the_same_result() -> None:
    """Above DENSE_LIMIT nodes the engine solves with conjugate gradients and
    advances with the action of the matrix exponential."""
    g = unde.graphs.barabasi_albert(DENSE_LIMIT + 200, 2, seed=6)
    gamma, source = 3.0, 17
    assert g.n_nodes > DENSE_LIMIT
    inverse = np.linalg.inv(_dense_laplacian(g) + gamma * np.eye(g.n_nodes))
    run = _run(g, source, gamma)
    assert run.stop_reason == "absorbed"
    assert np.allclose(run.node["steady_state"], inverse[:, source], atol=1e-13)
    assert np.allclose(run.node["amount"], inverse[:, source], atol=1e-11)
    expected = [an.pumped_diffusion_total(gamma, t) for t in run.t]
    assert np.allclose(run.series["total amount"], expected, atol=1e-11)
    part = _run(g, source, gamma, max_steps=7)
    exact = an.pumped_diffusion_amounts(g, gamma, source, 7 / (4 * gamma))
    assert np.allclose(part.node["amount"], exact, atol=1e-12)
    # a leak so small that the run would take hours is refused before it starts
    with pytest.raises(ValueError, match="operations"):
        _run(unde.graphs.barabasi_albert(60_000, 3, seed=1), 0, 1e-4)


def test_weights_and_refusals() -> None:
    # a link of weight 2 carries twice the flow: two nodes, gamma = 1: 3 f0 - 2 f1 = 1, 3 f1 - 2 f0 = 0
    heavy = StaticGraph.from_edges(2, [0], [1], [2.0])
    assert np.allclose(_run(heavy, 0, 1.0).node["steady_state"], [3 / 5, 2 / 5])
    g = unde.graphs.ring(10)
    with pytest.raises(ValueError, match="above 0"):
        unde.simulate(MODEL, g, params={"gamma": 0.0}, seed=1)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate(MODEL, StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), seed=1)
    with pytest.raises(ValueError, match="exactly one node"):
        unde.simulate(MODEL, g, seed=1, initial={"mode": "nodes", "nodes": [0, 1]})
    # a random source is one node, drawn afresh for every seed
    sources = {unde.simulate(MODEL, g, seed=s).scalars["source"] for s in range(12)}
    assert len(sources) > 3
    assert unde.models.get(MODEL).param("gamma").default == 8.0
