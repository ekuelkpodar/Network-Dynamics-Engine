"""Verification of the power dispatch cascade (PM-081).

Source: Carreras, Lynch, Dobson, Newman, "Critical points and transitions in an
electric power transmission model for cascading failure blackouts", Chaos 12,
985-994 (2002).  Three kinds of check:

* the dispatch against independent calculations: a maximum flow on trees
  (where the DC power flow is the only possible routing) and, on networks with
  loops, a second formulation of the linear programme (dense, in terms of the
  injections and a transfer matrix, solved by an interior-point method);
* a three-node network worked by hand, round by round;
* the results the source reports for its 382-node tree network: the low-demand
  solution (Figs. 3 and 4, Table I), the transition at the generation limit
  and the one at the line limits (Fig. 5), and the effect of the outage
  probability (Fig. 11).

What depends on which of several equally cheap dispatches the solver returns
(the source says its own results do, at the end of its Sec. IV) is asserted
only loosely and is marked as such.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import kstest

from unde import analytic, ensemble, simulate
from unde.engines.e7_dispatch import (
    TREE_GENERATOR_LIMIT,
    TREE_LINE_LIMIT,
    dispatch,
    line_flows,
    tree_case,
)
from unde.engines.e13_network_solver import edge_list
from unde.substrates import lattice
from unde.substrates.static import StaticGraph


def _random_tree(n: int, rng: np.random.Generator) -> StaticGraph:
    return StaticGraph.from_edges(n, [int(rng.integers(0, k)) for k in range(1, n)], list(range(1, n)))


# ------------------------------------------------- the dispatch, independently
@pytest.mark.parametrize("seed", range(8))
def test_dispatch_serves_the_maximum_flow_on_a_tree(seed: int) -> None:
    """On a tree the power has one route, so the most load that can be served
    is a maximum flow from the generators to the loads through the line limits."""
    rng = np.random.default_rng(seed)
    n = 30
    graph = _random_tree(n, rng)
    eu, ev, b = edge_list(graph)
    capacity = np.where(rng.random(n) < 0.3, rng.uniform(1.0, 10.0, n), 0.0)
    capacity[0] = 5.0
    demand = np.where(rng.random(n) < 0.6, rng.uniform(0.5, 3.0, n), 0.0)
    demand[n - 1] = 2.0
    limit = rng.uniform(0.3, 2.5, eu.size)
    gen, served = dispatch(n, eu, ev, b, limit, np.ones(eu.size, np.bool_), capacity, demand, 100.0)

    net = nx.DiGraph()
    for u, v, cap in zip(eu.tolist(), ev.tolist(), limit.tolist(), strict=True):
        net.add_edge(u, v, capacity=cap)
        net.add_edge(v, u, capacity=cap)
    for i in range(n):
        if capacity[i] > 0:
            net.add_edge("s", i, capacity=float(capacity[i]))
        if demand[i] > 0:
            net.add_edge(i, "t", capacity=float(demand[i]))
    best, _ = nx.maximum_flow(net, "s", "t")
    assert served.sum() == pytest.approx(best, rel=1e-7)
    assert gen.sum() == pytest.approx(served.sum(), rel=1e-7)
    assert 0.0 < best < demand.sum(), "the case must be one in which limits bind"


def _transfer_matrix(n: int, eu: np.ndarray, ev: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Line flows per unit injection (dense; pseudo-inverse of the susceptance matrix)."""
    incidence = np.zeros((eu.size, n))
    incidence[np.arange(eu.size), eu] = 1.0
    incidence[np.arange(eu.size), ev] = -1.0
    laplacian = incidence.T @ (b[:, None] * incidence)
    return np.asarray((b[:, None] * incidence) @ np.linalg.pinv(laplacian))


@pytest.mark.parametrize("seed", range(6))
def test_dispatch_matches_a_second_formulation_on_a_network_with_loops(seed: int) -> None:
    """With loops the flows obey Kirchhoff's voltage law as well.  The same
    least-cost problem written without angles (flows = transfer matrix times
    injections) and solved by an interior-point method serves the same load."""
    rng = np.random.default_rng(100 + seed)
    grid = lattice([4, 4], periodic=False)
    n = grid.n_nodes
    eu0, ev0, _ = edge_list(grid)
    graph = StaticGraph.from_edges(n, eu0, ev0, rng.uniform(0.5, 2.0, eu0.size))
    eu, ev, b = edge_list(graph)
    m = eu.size
    capacity = np.zeros(n)
    capacity[rng.choice(n, 4, replace=False)] = rng.uniform(2.0, 6.0, 4)
    demand = np.where(capacity > 0, 0.0, rng.uniform(0.2, 1.5, n))
    limit = rng.uniform(0.4, 1.5, m)
    gen, served = dispatch(n, eu, ev, b, limit, np.ones(m, np.bool_), capacity, demand, 100.0)

    transfer = _transfer_matrix(n, eu, ev, b)
    flows_of = np.hstack([transfer, -transfer])  # unknowns: generation (n), served (n)
    res = linprog(np.concatenate([np.ones(n), np.full(n, -100.0)]),
                  A_ub=np.vstack([flows_of, -flows_of]), b_ub=np.concatenate([limit, limit]),
                  A_eq=np.concatenate([np.ones(n), -np.ones(n)])[None, :], b_eq=[0.0],
                  bounds=[*((0.0, c) for c in capacity), *((0.0, d) for d in demand)],
                  method="highs-ipm")
    assert res.status == 0
    assert served.sum() == pytest.approx(res.x[n:].sum(), rel=1e-6)
    assert 0.0 < served.sum() < 0.999 * demand.sum(), "line limits must bind in this case"

    # the flows the engine derives from its dispatch: Kirchhoff's laws and the limits
    flow = line_flows(n, eu, ev, b, np.ones(m, np.bool_), gen - served)
    assert flow == pytest.approx(transfer @ (gen - served), abs=1e-6)
    leaving = np.bincount(eu, weights=flow, minlength=n) - np.bincount(ev, weights=flow, minlength=n)
    assert leaving == pytest.approx(gen - served, abs=1e-6)
    assert np.all(np.abs(flow) <= limit * (1 + 1e-6))
    assert np.count_nonzero(np.abs(flow) >= limit * (1 - 1e-6)) >= 1


# ------------------------------------------------------- worked by hand
_TRIANGLE = StaticGraph.from_edges(3, [0, 0, 1], [1, 2, 2])  # lines in order: 0-1, 0-2, 1-2


def _triangle(limits: list[float], **params: float) -> dict[str, object]:
    # generator of limit 10 at node 0, a load of 3 at node 2, nothing at node 1
    return {"capacity": [10.0, 0.0, 0.0], "demand": [0.0, 0.0, 1.0], "level": 0.3, "limit": limits,
            **params}


def test_triangle_worked_by_hand() -> None:
    """Equal lines: of the power sent from node 0 to node 2, 2/3 takes the
    direct line and 1/3 goes round by node 1.

    Limits 5, 1, 5: the direct line limits the served load to 1.5 of 3 (shed
    1/2) and is then at its limit; it goes out, and the whole load is served
    over the other two lines (flow 3 of 5): shed 0.  An outage that ends a
    blackout.
    Limits 2, 1, 2: after the direct line is out the other two carry 2 of 3
    (shed 1/3) and are at their limit; they go out and nothing is served.
    """
    r = simulate("PM-081", _TRIANGLE, _triangle([5.0, 1.0, 5.0]), seed=1)
    assert r.stop_reason == "absorbed"
    assert r.series["load shed"] == pytest.approx([0.5, 0.0, 0.0])
    assert r.series["lines out"].tolist() == [0.0, 1.0, 1.0]
    assert r.series["largest loading"] == pytest.approx([1.0, 0.6, 0.6])
    assert r.events["line_out_round"].tolist() == [-1, 1, -1]
    assert r.events["line_flow"] == pytest.approx([3.0, 0.0, 3.0])
    assert r.scalars["load_shed_before_outages"] == pytest.approx(0.5)
    assert r.scalars["power_served"] == pytest.approx(3.0)
    assert r.node["generation"] == pytest.approx([3.0, 0.0, 0.0])

    r = simulate("PM-081", _TRIANGLE, _triangle([2.0, 1.0, 2.0]), seed=1)
    assert r.series["load shed"] == pytest.approx([0.5, 1.0 / 3.0, 1.0, 1.0])
    assert r.series["lines out"].tolist() == [0.0, 1.0, 3.0, 3.0]
    assert r.events["line_out_round"].tolist() == [2, 1, 2]
    assert r.scalars["outage_rounds"] == 2 and r.scalars["load_shed"] == pytest.approx(1.0)

    # first dispatch in detail: 1.5 served, flows 0.5, 1.0, 0.5
    r = simulate("PM-081", _TRIANGLE, _triangle([5.0, 1.0, 5.0], p1=0.0), seed=1)
    assert r.scalars["lines_out"] == 0 and r.scalars["load_shed"] == pytest.approx(0.5)
    assert r.events["line_flow"] == pytest.approx([0.5, 1.0, 0.5])
    assert r.scalars["overloaded_lines"] == 1

    # the 1% rule: the direct line carries 2/3 of the load; with a limit of 2.02 it carries
    # 2 = 0.9901 of it when all 3 are served: overloaded.  With 2.03 (0.9852) it is not.
    r = simulate("PM-081", _TRIANGLE, _triangle([5.0, 2.02, 5.0]), seed=1)
    assert r.scalars["load_shed_before_outages"] == 0.0 and r.scalars["lines_out"] == 1
    r = simulate("PM-081", _TRIANGLE, _triangle([5.0, 2.03, 5.0]), seed=1)
    assert r.scalars["lines_out"] == 0
    r = simulate("PM-081", _TRIANGLE, _triangle([5.0, 2.02, 5.0], margin=0.0), seed=1)
    assert r.scalars["lines_out"] == 0


def test_outage_probability_on_the_triangle() -> None:
    """With p1 = 1/2 the overloaded direct line is tested once: the run ends
    at the first round without an outage.  Half of the runs end with the
    line in service (shed 1/2), half with it out (shed 0)."""
    runs = ensemble("PM-081", _TRIANGLE, _triangle([5.0, 1.0, 5.0], p1=0.5), n=1600, seed=11)
    out = runs.scalars["lines_out"]
    assert set(np.unique(out).tolist()) == {0, 1}
    assert out.mean() == pytest.approx(0.5, abs=4 * 0.5 / np.sqrt(1600))  # four standard errors
    assert np.all(runs.scalars["load_shed"][out == 1] < 1e-9)
    assert runs.scalars["load_shed"][out == 0] == pytest.approx(0.5)


def test_load_fluctuation_is_uniform_between_two_minus_gamma_and_gamma() -> None:
    """Sec. III: each load is the mean load times a random r, 2 - gamma <= r <= gamma."""
    graph, params = tree_case(7)
    r = simulate("PM-081", graph, {**params, "gamma": 1.9, "level": 0.3}, seed=5)
    loads = np.asarray(params["demand"]) > 0
    factor = r.node["demand"][loads] / (0.3 * 12 * TREE_GENERATOR_LIMIT / loads.sum())
    assert factor.min() >= 0.1 and factor.max() <= 1.9
    assert kstest((factor - 0.1) / 1.8, "uniform").pvalue > 0.001
    assert np.all(r.node["demand"][~loads] == 0.0)
    other = simulate("PM-081", graph, {**params, "gamma": 1.9, "level": 0.3}, seed=6)
    assert not np.array_equal(other.node["demand"], r.node["demand"])


# ------------------------------------------- the source's tree network
@pytest.mark.parametrize("generations", [4, 5, 6, 7])
def test_tree_network_is_the_one_of_figure_1_and_table_1(generations: int) -> None:
    graph, params = tree_case(generations)
    n = 3 * 2 ** generations - 2  # Sec. III
    assert graph.n_nodes == n and graph.n_edges == n - 1
    degree = np.diff(graph.indptr)
    assert np.count_nonzero(degree == 1) == 3 * 2 ** (generations - 1)  # the outermost generation
    assert np.all(degree[degree != 1] == 3)  # "three lines incident on each node"
    capacity, demand = np.asarray(params["capacity"]), np.asarray(params["demand"])
    assert np.count_nonzero(capacity) == 12 and np.count_nonzero(demand) == n - 12
    assert np.all(capacity[capacity > 0] == 2623.9) and np.all(demand[demand > 0] == 74.0)
    assert sorted(set(params["limit"]), reverse=True) == list(TREE_LINE_LIMIT[:generations])
    assert params["level"] == pytest.approx((n - 12) * 74.0 / (12 * 2623.9))


def test_low_demand_solution_of_the_382_node_tree() -> None:
    """Figs. 3 and 4 with the data of Table I: every line outside the ring of
    generators is loaded to 0.601 ("have M_ij = 0.601"), no load is shed, and
    of the 12 generators ten run at their limit, one is reduced and one
    produces practically nothing."""
    graph, params = tree_case(7)
    r = simulate("PM-081", graph, params, seed=1)
    assert r.scalars["load_shed"] == 0.0 and r.scalars["lines_out"] == 0
    assert r.scalars["demand_over_generation_limit"] == pytest.approx(0.8696, abs=5e-5)
    outside = np.asarray(params["limit"]) < TREE_LINE_LIMIT[2] - 1.0  # beyond the generators
    assert np.count_nonzero(outside) == 360 and np.count_nonzero(~outside) == 21
    assert r.events["line_loading"][outside] == pytest.approx(0.601, abs=1e-3)
    assert r.events["line_loading"][~outside].max() < 0.601  # "smaller values" inside
    gen = r.node["generation"][np.asarray(params["capacity"]) > 0]
    assert np.count_nonzero(np.isclose(gen, 2623.9)) == 10
    assert np.count_nonzero(np.isclose(gen, 0.0, atol=1e-6)) == 1
    assert np.sort(gen)[1] == pytest.approx(370 * 74.0 - 10 * 2623.9)  # 1141: 43% of the limit


@pytest.mark.parametrize("generations", [4, 5, 6, 7])
def test_line_flows_of_the_tree_at_low_demand(generations: int) -> None:
    """Sec. III: "the system is analytically soluble".  The flow on a line
    from generation k - 1 to k is the demand of the nodes it feeds.  The
    source's Eq. (4) gives that value for k = 4; for larger k it is printed
    with a factor that halves per generation, which is not the flow."""
    graph, params = tree_case(generations)
    r = simulate("PM-081", graph, params, seed=1)
    total = r.scalars["power_demand"]
    limit = np.asarray(params["limit"])
    for k in range(4, generations + 1):
        lines = limit == TREE_LINE_LIMIT[k - 1]
        assert np.count_nonzero(lines) == 3 * 2 ** (k - 1)
        exact = analytic.dispatch_tree_line_flow(generations, k, total)
        assert np.abs(r.events["line_flow"][lines]) == pytest.approx(exact, rel=1e-7)
        assert exact == pytest.approx(74.0 * (2 ** (generations - k + 1) - 1))
    printed = analytic.dispatch_tree_line_flow_as_printed
    assert printed(generations, 4, total) == pytest.approx(
        analytic.dispatch_tree_line_flow(generations, 4, total))
    if generations > 4:
        assert printed(generations, generations, total) > 1.4 * 74.0  # the outermost line carries 74


def test_first_transition_is_at_the_generation_limit() -> None:
    """Fig. 5: no load is shed up to P_D/P_C = 1; above, "all power above
    P_C is shed" (the shed share is 1 - P_C/P_D, 0.3 just before the second
    transition) and no line goes out."""
    graph, params = tree_case(7)
    for level in (0.3, 0.75, 0.9, 0.999, 1.0, 1.001, 1.04, 1.1, 1.2, 1.3, 1.4, 1.43):
        r = simulate("PM-081", graph, {**params, "level": level}, seed=1)
        expected = analytic.dispatch_shed_at_generation_limit(level)
        assert r.scalars["load_shed"] == pytest.approx(expected, abs=1e-9), level
        assert r.scalars["lines_out"] == 0 and r.scalars["outage_rounds"] == 0
        assert (r.scalars["load_shed"] > 0) == (level > 1.0)
        assert r.scalars["largest_loading"] < 0.99
    assert analytic.dispatch_shed_at_generation_limit(1.43) == pytest.approx(0.30, abs=0.005)


def test_second_transition_is_at_the_line_limits() -> None:
    """Fig. 5: at P_D/P_C = 1.45 "the power flow in some lines reaches the
    line power flow limit", lines go out and the load shed jumps (to about
    0.9 in the figure, with p1 = 1).

    The outermost lines carry the demand of one load and have the limit 123:
    they are at it for P_D/P_C = 1.445 (the source's 1.45) and count as
    overloaded, by the 1% rule, from 1.431.  The size of the jump depends on
    which loads the solver sheds; the bounds asserted for it are loose."""
    graph, params = tree_case(7)
    for margin, at in ((0.01, 1.431), (0.0, 1.445)):
        critical = analytic.dispatch_tree_line_limit_level(7, margin)
        assert critical == pytest.approx(at, abs=5e-4)
        below = simulate("PM-081", graph, {**params, "level": critical - 1e-3, "margin": margin}, seed=1)
        above = simulate("PM-081", graph, {**params, "level": critical + 1e-3, "margin": margin}, seed=1)
        assert below.scalars["lines_out"] == 0
        assert below.scalars["load_shed"] == pytest.approx(1 - 1 / (critical - 1e-3), abs=1e-9)
        assert above.scalars["lines_out"] > 0
        assert above.scalars["load_shed_before_outages"] == pytest.approx(1 - 1 / (critical + 1e-3),
                                                                           abs=1e-9)
        assert 0.8 < above.scalars["load_shed"] < 0.97
    assert analytic.dispatch_tree_line_limit_level(7, 0.0) == pytest.approx(1.45, abs=0.005)
    # above the transition the shed stays high over the range of Fig. 5
    for level in (1.5, 1.6, 1.7):
        r = simulate("PM-081", graph, {**params, "level": level}, seed=1)
        assert 0.8 < r.scalars["load_shed"] < 0.97 and r.scalars["lines_out"] > 100


def test_outage_probability_sets_the_size_of_the_jump() -> None:
    """Fig. 11: with p1 = 0 there is no line outage and the shed continues
    smoothly (0.42 at P_D/P_C = 1.73); with p1 = 0.1 the jump is smaller
    than with p1 = 1 (about 0.62 to 0.75 against about 0.9 in the figure).
    The values for p1 > 0 depend on the solver; the bounds are loose."""
    graph, params = tree_case(7)
    r = simulate("PM-081", graph, {**params, "level": 1.73, "p1": 0.0}, seed=1)
    assert r.scalars["lines_out"] == 0 and r.scalars["overloaded_lines"] > 0
    assert r.scalars["load_shed"] == pytest.approx(1 - 1 / 1.73, abs=1e-9)
    assert r.scalars["load_shed"] == pytest.approx(0.42, abs=0.005)
    for level in (1.5, 1.7):
        none = analytic.dispatch_shed_at_generation_limit(level)
        some = ensemble("PM-081", graph, {**params, "level": level, "p1": 0.1}, n=30, seed=3)
        every = simulate("PM-081", graph, {**params, "level": level, "p1": 1.0}, seed=1)
        mean = float(some.scalars["load_shed"].mean())
        assert none + 0.1 < mean < every.scalars["load_shed"] - 0.1
        assert 0.55 < mean < 0.8
        assert np.all(some.scalars["load_shed"] > none)
