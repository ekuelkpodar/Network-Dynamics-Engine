"""Rate control by congestion prices (PM-200; Kelly, Maulloo and Tan 1998).

Checked against: the right-hand sides worked by hand; a closed form for one
resource; the resting point and the two covariance matrices the source prints
for its four-node network; its Theorems 1 and 3 (the objective functions of
Eqs. 7 and 11 never fall and end at their maximum); the decay rates of
Eqs. 16 and 32; the resting point x = 1, mu = 1 of its random network; and
the proportionally fair rates of a small network worked by hand.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import poisson

import unde
import unde.analytic as an
from unde.engines.e4_ode import SYSTEMS
from unde.engines.e4_ratecontrol import dual_objective, dual_rhs, primal_objective, primal_rhs

SPEC = unde.models.get("PM-200")
FOUR = unde.graphs.ring(8)  # resources 0, 2, 4, 6; route 1 uses 0 and 2, route 3 uses 2 and 4, ...


def _two_links() -> unde.StaticGraph:
    """Resources 0 and 1; route 2 uses resource 0, route 3 resource 1, route 4 both."""
    return unde.StaticGraph.from_edges(5, [2, 3, 4, 4], [0, 1, 0, 1])


def _random_network(n_res: int, n_routes: int, p: float, seed: int) -> tuple[unde.StaticGraph, np.ndarray]:
    """Every route uses every resource with probability p (and at least one)."""
    rng = np.random.default_rng(seed)
    a = rng.random((n_res, n_routes)) < p
    for r in np.flatnonzero(~a.any(axis=0)):
        a[rng.integers(n_res), r] = True
    for j in np.flatnonzero(~a.any(axis=1)):
        a[j, rng.integers(n_routes)] = True
    res, route = np.nonzero(a)
    return unde.StaticGraph.from_edges(n_res + n_routes, res, n_res + route), a.astype(float)


def _context(graph: unde.StaticGraph, system: str, **params: object) -> dict:
    return SYSTEMS[system].prepare(SPEC, graph, SPEC.resolve_params(dict(params)))


def test_right_hand_sides_are_equations_5_6_and_9_10_on_a_worked_case() -> None:
    g = _two_links()
    a, res, routes = an.rate_control_incidence(g)
    assert list(res) == [0, 1] and list(routes) == [2, 3, 4]
    assert np.array_equal(a.toarray(), [[1, 0, 1], [0, 1, 1]])
    # primal, price max(y - C, 0) / eps^2 with C = 1, eps = 0.5: loads 1.3 and 1.6 give prices 1.2 and 2.4
    c = _context(g, "rate-control-primal", price="capacity", epsilon=0.5, gain=0.1, willingness=2.0)
    x = np.array([0.6, 0.9, 0.7])
    expected = 0.1 * np.array([2.0 - 0.6 * 1.2, 2.0 - 0.9 * 2.4, 2.0 - 0.7 * (1.2 + 2.4)])
    assert primal_rhs(0.0, x, c) == pytest.approx(expected, rel=1e-13)
    # Eq. 7: sum w log x minus the integrals (y - C)^2 / (2 eps^2)
    by_hand = 2.0 * math.log(0.6 * 0.9 * 0.7) - (0.3**2 + 0.6**2) / (2 * 0.25)
    assert primal_objective(x, c) == pytest.approx(by_hand, rel=1e-13)
    # dual, q_j = eta x (routes through j) = 2 eta: prices 0.5 and 2 give rates 2, 1 and 3 / 2.5
    w = [0.0, 0.0, 1.0, 2.0, 3.0]
    c = _context(g, "rate-control-dual", gain=0.1, willingness=w)
    mu = np.array([0.5, 2.0])
    assert dual_rhs(0.0, mu, c) == pytest.approx(0.1 * np.array([2.0 + 1.2 - 1.0, 1.0 + 1.2 - 4.0]), rel=1e-13)
    by_hand = math.log(0.5) + 2 * math.log(2.0) + 3 * math.log(2.5) - (0.5**2 + 2.0**2)
    assert dual_objective(mu, c) == pytest.approx(by_hand, rel=1e-13)
    # the sensitivity a: q_j = (a (eta - 1) + 1) n_j
    c = _context(g, "rate-control-dual", gain=0.1, willingness=w, sensitivity=2.0)
    assert dual_rhs(0.0, mu, c) == pytest.approx(0.1 * np.array([3.2 - 0.0, 2.2 - 6.0]), rel=1e-13)


def test_one_resource_with_a_capacity_price_in_closed_form() -> None:
    """Two routes over one resource: at rest x_r = w_r / mu and mu = (x_1 + x_2 - C) / eps^2, so
    eps^2 mu^2 + C mu - (w_1 + w_2) = 0."""
    g = unde.StaticGraph.from_edges(3, [1, 2], [0, 0])
    w1, w2, cap, eps = 0.3, 0.9, 2.0, 0.2
    mu = (-cap + math.sqrt(cap * cap + 4 * eps * eps * (w1 + w2))) / (2 * eps * eps)
    run = unde.simulate(SPEC, g, {"price": "capacity", "capacity": cap, "epsilon": eps, "gain": 1.0,
                                  "willingness": [0.0, w1, w2]}, max_time=400.0)
    assert run.node["rate"][1:] == pytest.approx([w1 / mu, w2 / mu], rel=1e-9)
    assert run.node["load"][0] == pytest.approx(cap + eps * eps * mu, rel=1e-9)
    # the price is (load - C) / eps^2 and the load is only 1.2 per cent above C: an error of the
    # load is 85 times larger in the price
    assert run.node["shadow_price"][0] == pytest.approx(mu, rel=1e-7)
    assert np.isnan(run.node["rate"][0]) and np.isnan(run.node["shadow_price"][1])
    # the rates are in proportion to what is paid
    assert run.node["rate"][2] / run.node["rate"][1] == pytest.approx(w2 / w1, rel=1e-9)
    assert run.scalars["final_charge_gap"] < 1e-7  # it contains the price: the same factor


@pytest.mark.parametrize(("price", "threshold"), [("threshold", 128), ("threshold-shared", 125)])
def test_four_node_network_rests_where_the_source_says(price: str, threshold: int) -> None:
    """'Let w_r = 0.0002, suppose p_j(y) is given by (40), and choose N = 128, tau = 50, so that
    the equilibrium point is x_r = 1.0, mu_j = 0.0001'; the same with (41) and N = 125."""
    run = unde.simulate(SPEC, FOUR, {"price": price, "threshold": threshold}, max_time=1.0e6)
    rate, mu = run.node["rate"][1::2], run.node["shadow_price"][0::2]
    assert np.all(np.round(rate, 1) == 1.0) and np.all(np.round(mu, 4) == 0.0001)
    assert run.scalars["final_charge_gap"] < 1e-9 and run.scalars["objective_never_fell"] == 1

    # the same point from the condition of rest, w = x (p(2 x) + p(2 x)), solved for x alone
    def tail(y: float) -> float:
        scale = 50.0 if price == "threshold" else 50.0 * y
        return float(poisson.sf(threshold, 50.0 * y)) / scale

    x_star = brentq(lambda x: 0.0002 - 2.0 * x * tail(2.0 * x), 0.5, 1.5, xtol=1e-14)
    assert rate == pytest.approx(x_star, rel=1e-8) and mu == pytest.approx(0.0001 / x_star, rel=1e-8)
    # to more digits the point is not exactly (1.0, 0.0001); the price at a load of exactly 2 is lower
    assert x_star == pytest.approx(1.0157 if price == "threshold" else 1.0137, abs=5e-5)
    assert tail(2.0) == pytest.approx(6.06e-5 if price == "threshold" else 6.80e-5, rel=2e-3)
    # the root finder of the analytic module agrees
    a, _, _ = an.rate_control_incidence(FOUR)
    x, prices = an.rate_control_equilibrium(a, 0.0002, kind=price, threshold=threshold, slot=50.0)
    assert x == pytest.approx(x_star, rel=1e-9) and prices == pytest.approx(0.0001 / x_star, rel=1e-9)


def test_printed_covariance_matrices_of_the_four_node_network() -> None:
    """Sigma_1 = kappa eps 10^-2 [[2.4, 0.8, -0.8, 0.8], ...] for joint feedback with Eq. 40 and
    N = 128; Sigma_2 = kappa eps 10^-1 [[1.5, -1.2, 1.1, -1.2], ...] for individual feedback with
    Eq. 41 and N = 125 (Examples section), from Eqs. 19, 22 and 24 at the resting point."""
    a, _, _ = an.rate_control_incidence(FOUR)
    printed = {"joint": (1e-2, [2.4, 0.8, -0.8, 0.8]), "individual": (1e-1, [1.5, -1.2, 1.1, -1.2])}
    for feedback, price, threshold in (("joint", "threshold", 128), ("individual", "threshold-shared", 125)):
        run = unde.simulate(SPEC, FOUR, {"price": price, "threshold": threshold}, max_time=1.0e6)
        x, mu = run.node["rate"][1::2], run.node["shadow_price"][0::2]
        slopes = an.rate_control_price(a @ x, kind=price, threshold=threshold, slot=50.0, derivative=True)
        cov = an.rate_control_covariance(a, x, 0.0002, mu, slopes, feedback=feedback)
        scale, row = printed[feedback]
        expected = np.array([np.roll(row, k) for k in range(4)])
        assert np.array_equal(np.round(cov / scale, 1), expected)
        assert np.allclose(cov, cov.T)
        # routes that share a resource: positively correlated with joint feedback, negatively with individual
        assert (cov[0, 1] > 0) == (feedback == "joint")


def test_objective_of_equation_7_never_falls_and_ends_at_its_maximum() -> None:
    """Theorem 1: Eq. 7 is a Lyapunov function and its maximiser the point all trajectories reach."""
    g, a = _random_network(6, 14, 0.3, seed=3)
    rng = np.random.default_rng(5)
    w = np.concatenate([np.zeros(6), rng.uniform(0.5, 2.0, 14)])
    cap = np.concatenate([rng.uniform(1.0, 3.0, 6), np.zeros(14) + 1.0])
    params = {"price": "capacity", "willingness": w, "capacity": cap, "epsilon": 0.3, "gain": 1.0,
              "resources": 6}
    ends = []
    for seed in (1, 2):
        start = np.random.default_rng(seed).uniform(0.05, 3.0, 14)
        run = unde.simulate(SPEC, g, params, max_time=300.0,
                            initial=unde.InitSpec(mode="values", values=start.tolist()))
        u = run.series["objective"]
        assert np.all(np.diff(u) >= -1e-10) and u[-1] > u[0] + 0.1
        ends.append(run.node["rate"][6:])
    assert ends[0] == pytest.approx(ends[1], rel=1e-7)  # the same point from both starts
    x, mu = an.rate_control_equilibrium(a, w[6:], kind="capacity", capacity=cap[:6], epsilon=0.3)
    assert ends[0] == pytest.approx(x, rel=1e-7)
    # a maximum: Eq. 13 vanishes there, and every nearby point has a lower objective
    c = _context(g, "rate-control-primal", **params)
    assert np.max(np.abs(w[6:] / x - a.T @ mu)) < 1e-9
    best = primal_objective(x, c)
    for _ in range(50):
        assert primal_objective(x * np.exp(rng.normal(0.0, 0.05, 14)), c) < best


def test_approach_to_rest_has_the_rate_of_equation_16() -> None:
    """Near the resting point a deviation along an eigenvector of the matrix of Eq. 15 decays
    like exp(-kappa phi t).  Four-node network: the eigenvalues are w/x, w/x + 2 p' x (twice) and
    w/x + 4 p' x; the deviation that is the same on all routes belongs to the largest, the one
    that alternates around the ring to the smallest."""
    a, _, _ = an.rate_control_incidence(FOUR)
    x, _ = an.rate_control_equilibrium(a, 0.0002, kind="threshold", threshold=128, slot=50.0)
    slope = float(an.rate_control_price(a @ x, kind="threshold", threshold=128, slot=50.0, derivative=True)[0])
    values = np.linalg.eigvalsh(an.rate_control_decay_matrix(a, x, 0.0002, slope))
    by_hand = 0.0002 / x[0] + np.array([0.0, 2.0, 2.0, 4.0]) * slope * x[0]
    assert values == pytest.approx(by_hand, rel=1e-9)
    for pattern, phi, span in (([1, 1, 1, 1], values[3], 4.0e4), ([1, -1, 1, -1], values[0], 1.0e6)):
        start = x * (1.0 + 1e-5 * np.array(pattern))
        run = unde.simulate(SPEC, FOUR, max_time=span, initial=unde.InitSpec(mode="values", values=start.tolist()))
        # the highest rate is the resting rate plus the size of the deviation
        size = run.series["highest_rate"] - x[0]
        keep = (run.t > 0.2 * span) & (run.t < 0.8 * span)
        fitted = -np.polyfit(run.t[keep], np.log(size[keep]), 1)[0]
        assert fitted == pytest.approx(0.01 * phi, rel=2e-3)


def test_dual_algorithm_on_a_random_network_rests_at_one() -> None:
    """Examples, 'A random network': with w_r the number of resources of route r and
    q_j(eta) = eta x (number of routes through j), 'the unique stable point for the system
    (9)-(10) is x_r = 1, mu_j = 1'; the same for q_j = (a (eta - 1) + 1) x (number of routes)."""
    g, a = _random_network(20, 80, 0.1, seed=11)
    w = np.concatenate([np.zeros(20), a.sum(axis=0)])
    for sensitivity in (1.0, 2.0):
        run = unde.simulate(SPEC, g, {"willingness": w, "resources": 20, "gain": 0.005,
                                      "sensitivity": sensitivity, "start": 0.7},
                            variant="dual", max_time=2000.0)
        assert run.node["rate"][20:] == pytest.approx(1.0, abs=1e-8)
        assert run.node["shadow_price"][:20] == pytest.approx(1.0, abs=1e-8)
        assert run.node["load"][:20] == pytest.approx(a.sum(axis=1), rel=1e-8)
        assert run.scalars["final_supply_gap"] < 1e-8
    mu, x = an.rate_control_dual_equilibrium(a, a.sum(axis=0), kind="per-route")
    assert mu == pytest.approx(1.0, abs=1e-9) and x == pytest.approx(1.0, abs=1e-9)


def test_dual_objective_and_rate_of_equations_11_and_32() -> None:
    """Theorem 3: Eq. 11 never falls along a run of the dual algorithm; near the resting point
    the slowest deviation decays at the rate kappa x (smallest eigenvalue of the matrix of Eq. 31)."""
    g, a = _random_network(5, 9, 0.4, seed=2)
    rng = np.random.default_rng(8)
    w = np.concatenate([np.zeros(5), rng.uniform(0.5, 1.5, 9)])
    cap = np.concatenate([rng.uniform(1.0, 2.0, 5), np.ones(9)])
    params = {"willingness": w, "capacity": cap, "epsilon": 0.5, "supply": "capacity", "gain": 0.5,
              "resources": 5}
    start = rng.uniform(0.2, 3.0, 5)
    run = unde.simulate(SPEC, g, params, variant="dual", max_time=400.0,
                        initial=unde.InitSpec(mode="values", values=start.tolist()))
    v = run.series["objective"]
    assert np.all(np.diff(v) >= -1e-10) and v[-1] > v[0]
    mu, x = an.rate_control_dual_equilibrium(a, w[5:], kind="capacity", capacity=cap[:5], epsilon=0.5)
    assert run.node["shadow_price"][:5] == pytest.approx(mu, rel=1e-7)
    assert run.node["rate"][5:] == pytest.approx(x, rel=1e-7)
    slopes = an.rate_control_supply(mu, a.sum(axis=1), kind="capacity", capacity=cap[:5], epsilon=0.5,
                                    what="derivative")
    values, vectors = np.linalg.eigh(an.rate_control_dual_matrix(a, x, w[5:], slopes))
    slow = vectors[:, 0]
    begin = mu + 1e-5 * slow
    span = 6.0 / (0.5 * values[0])
    run = unde.simulate(SPEC, g, params, variant="dual", max_time=span,
                        initial=unde.InitSpec(mode="values", values=begin.tolist()))
    c = _context(g, "rate-control-dual", **params)
    # the excess load is linear in the deviation near rest: its size decays at the same rate
    gap = run.series["supply_gap"]
    keep = (run.t > 0.1 * span) & (run.t < 0.7 * span)
    fitted = -np.polyfit(run.t[keep], np.log(gap[keep]), 1)[0]
    assert fitted == pytest.approx(0.5 * values[0], rel=2e-3)
    assert np.max(np.abs(dual_rhs(0.0, mu, c))) < 1e-9


def test_small_epsilon_approaches_the_proportionally_fair_rates() -> None:
    """Two resources of capacity 1 in a row, one route over both and one over each, every user
    paying 1.  The problem NETWORK (Eqs. 3-4) has mu_1 = mu_2 = 3/2: the long route gets 1/3 and
    the short ones 2/3.  The primal algorithm with the price max(y - C, 0) / eps^2 approaches
    this as eps tends to 0 ('approximates arbitrarily closely the primal problem'), and so does
    the dual algorithm with q = C eta / (eta + eps)."""
    g = _two_links()
    fair = np.array([2 / 3, 2 / 3, 1 / 3])
    errors = []
    for eps in (0.2, 0.05, 0.0125):
        run = unde.simulate(SPEC, g, {"price": "capacity", "epsilon": eps, "willingness": 1.0, "gain": 1.0},
                            max_time=200.0)
        errors.append(float(np.max(np.abs(run.node["rate"][2:] - fair))))
        assert run.scalars["final_charge_gap"] < 1e-8
    assert errors[0] > errors[1] > errors[2] and errors[2] < 2e-4
    # the error is of the order eps^2: 16 times smaller for a 4 times smaller eps
    assert errors[0] / errors[1] == pytest.approx(16.0, rel=0.1)
    dual = unde.simulate(SPEC, g, {"supply": "capacity", "epsilon": 1e-4, "willingness": 1.0, "gain": 1.0},
                         variant="dual", max_time=200.0)
    assert dual.node["rate"][2:] == pytest.approx(fair, abs=1e-4)
    assert dual.node["shadow_price"][:2] == pytest.approx(1.5, abs=1e-3)
    # proportional fairness, Eq. 1: no feasible change raises the sum of proportional changes
    rng = np.random.default_rng(0)
    for _ in range(200):
        other = rng.uniform(0.0, 1.0, 3)
        other *= min(1.0, 1.0 / (other[0] + other[2]), 1.0 / (other[1] + other[2]))
        assert np.sum((other - fair) / fair) <= 1e-12


@pytest.mark.parametrize("kind", ["threshold", "threshold-shared", "threshold-cells", "capacity"])
def test_price_integrals_against_numerical_integration(kind: str) -> None:
    """The cost term of Eq. 7 is the integral of the price; the derivative used for Eq. 15 is the
    derivative of the price."""
    args = {"kind": kind, "threshold": 20, "slot": 8.0, "capacity": 1.7, "epsilon": 0.4}
    for load in (0.5, 2.0, 2.6, 4.0):
        numeric = quad(lambda y: float(an.rate_control_price(y, **args)), 0.0, load, limit=200,
                       points=[1.7] if load > 1.7 else None)[0]
        assert float(an.rate_control_penalty(load, **args)) == pytest.approx(numeric, rel=1e-7, abs=1e-13)
        if kind == "capacity" and abs(load - 1.7) < 1e-3:
            continue
        step = 1e-5
        slope = (float(an.rate_control_price(load + step, **args))
                 - float(an.rate_control_price(load - step, **args))) / (2 * step)
        assert float(an.rate_control_price(load, derivative=True, **args)) == pytest.approx(slope, rel=1e-5,
                                                                                         abs=1e-12)
    # the printed forms: (40) P(X > N) / tau, (41) the same over y, (42) P(X >= N)
    tail = float(poisson.sf(20, 16.0))
    expected = {"threshold": tail / 8.0, "threshold-shared": tail / 16.0,
                "threshold-cells": float(poisson.sf(19, 16.0)), "capacity": 0.3 / 0.16}
    assert float(an.rate_control_price(2.0, **args)) == pytest.approx(expected[kind], rel=1e-12)
