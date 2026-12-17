"""PM-150 AC power flow (Cetinay, Soltan, Kuipers, Zussman, Van Mieghem 2018,
Eqs. 1 to 3) against results that do not come from the engine: the exact
solution for two nodes and its loading limit, the source's Eqs. 2 and 3
written out as plain sums, a general-purpose root finder applied to those
sums, the heat lost in the line resistances, and the DC power flow (the
source's Eq. 4) as the limit of small injections.

The source prints no worked example: its numbers are for IEEE test cases
solved with MATPOWER, which are not shipped."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.optimize import root
from scipy.sparse.csgraph import connected_components

from unde import analytic, simulate
from unde.engines.e13_network_solver import dc_power_flow, edge_list
from unde.engines.e13_power import (
    admittance_matrix,
    injected_power,
    power_jacobians,
    series_admittance,
)
from unde.substrates import erdos_renyi
from unde.substrates.static import StaticGraph

MODEL = "PM-150"
TIGHT = 1e-12


def _run(graph: Any, active: Any, reactive: Any, voltage: Any, ratio: float = 0.0, **kw: Any) -> Any:
    return simulate(MODEL, graph, {"active": active, "reactive": reactive, "voltage": voltage,
                                   "r_over_x": ratio, "tolerance": TIGHT}, **kw)


def _written_out(g: np.ndarray, b: np.ndarray, vm: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P_i and Q_i of the source's Eqs. 2 and 3, term by term."""
    n = vm.size
    p, q = np.zeros(n), np.zeros(n)
    for i in range(n):
        for k in range(n):
            d = th[i] - th[k]
            p[i] += vm[i] * vm[k] * (g[i, k] * math.cos(d) + b[i, k] * math.sin(d))
            q[i] += vm[i] * vm[k] * (g[i, k] * math.sin(d) - b[i, k] * math.cos(d))
    return p, q


def _dense_y(graph: Any, ratio: float) -> np.ndarray:
    """The admittance matrix built line by line from r and x, without the engine's helpers."""
    eu, ev, w = edge_list(graph)
    y = np.zeros((graph.n_nodes, graph.n_nodes), complex)
    for u, v, weight in zip(eu, ev, w, strict=True):
        x = 1.0 / weight
        line = 1.0 / complex(ratio * x, x)
        y[u, v] -= line
        y[v, u] -= line
        y[u, u] += line
        y[v, v] += line
    return y


def _case(seed: int, n: int = 14) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """A connected random network with weights, four voltage-controlled nodes and random powers."""
    rng = np.random.default_rng(seed)
    graph = None
    for attempt in range(100):
        g = erdos_renyi(n, 3.5, seed=seed * 1000 + attempt)
        if connected_components(g.to_scipy(), directed=False)[0] == 1:
            graph = g
            break
    assert graph is not None
    eu, ev, _ = edge_list(graph)
    graph = StaticGraph.from_edges(n, eu, ev, rng.uniform(2.0, 8.0, eu.size))
    voltage = np.zeros(n)
    held = rng.choice(n, 4, replace=False)
    voltage[held] = rng.uniform(0.98, 1.05, 4)
    active = rng.uniform(-0.25, 0.05, n)
    active[held] = rng.uniform(0.1, 0.6, 4)
    reactive = rng.uniform(-0.12, 0.03, n)
    return graph, active, reactive, voltage


# ---------------------------------------------------------------- two nodes, exactly
@pytest.mark.parametrize(("p", "q", "ratio", "v0"), [
    (0.8, 0.0, 0.0, 1.0), (0.8, 0.3, 0.25, 1.0), (0.2, 0.9, 0.1, 1.04), (1.9, 0.0, 0.0, 1.0)],
    ids=["lossless", "resistive", "reactive", "heavy"])
def test_two_nodes_give_the_closed_form(p: float, q: float, ratio: float, v0: float) -> None:
    """A node drawing P + iQ through one line r + ix from a slack node at v0.

    Eq. 1 at the drawing node: V conj(V) = v0 conj(V) - (r + ix)(P - iQ).  With
    V = a + ib the imaginary part gives b = -(xP - rQ)/v0 and the real part
    a^2 - v0 a + b^2 + rP + xQ = 0; the larger root is the operating point.
    Worked here from r and x, independently of the engine and of
    ``unde.analytic``.
    """
    susceptance = 4.0
    x = 1.0 / susceptance
    r = ratio * x
    b_ = -(x * p - r * q) / v0
    a_ = 0.5 * (v0 + math.sqrt(v0 * v0 - 4.0 * (b_ * b_ + r * p + x * q)))
    graph = StaticGraph.from_edges(2, [0], [1], [susceptance])
    run = _run(graph, [0.0, -p], [0.0, -q], [v0, 0.0], ratio)
    assert run.stop_reason == "absorbed" and run.scalars["converged"] == 1
    assert run.node["voltage"][1] == pytest.approx(math.hypot(a_, b_), abs=1e-10)
    assert run.node["angle"][1] == pytest.approx(math.atan2(b_, a_), abs=1e-10)
    assert analytic.power_flow_two_node_voltage(p, q, r, x, v0) == pytest.approx(
        (math.hypot(a_, b_), math.atan2(b_, a_)), abs=1e-14)
    # the slack node supplies the demand plus r |I|^2, with |I|^2 = (P^2 + Q^2) / |V|^2
    loss = r * (p * p + q * q) / (a_ * a_ + b_ * b_)
    assert run.scalars["slack_power"] == pytest.approx(p + loss, abs=1e-10)
    assert run.scalars["total_loss"] == pytest.approx(loss, abs=1e-10)
    assert run.events["loss"][0] == pytest.approx(loss, abs=1e-10)
    # Eq. 7: the flow is the mean of the apparent powers at the two ends; at
    # the receiving end that is |P + iQ|, at the sending end |P + loss + i(Q + x|I|^2)|
    sent = math.hypot(p + loss, q + x * (p * p + q * q) / (a_ * a_ + b_ * b_))
    assert run.events["line_flow"][0] == pytest.approx(0.5 * (sent + math.hypot(p, q)), abs=1e-10)


def test_two_nodes_have_no_solution_beyond_the_loading_limit() -> None:
    """With a lossless line and Q = 0 the quadratic above has real roots only
    for P <= v0^2 / (2x): just below it the engine converges to the larger
    root, just above it it does not converge and says so."""
    susceptance = 4.0
    limit = 1.0 / (2.0 / susceptance)
    assert analytic.power_flow_two_node_limit(1.0 / susceptance) == pytest.approx(limit)
    graph = StaticGraph.from_edges(2, [0], [1], [susceptance])
    below = _run(graph, [0.0, -0.999 * limit], [0.0, 0.0], [1.0, 0.0])
    assert below.stop_reason == "absorbed" and below.scalars["converged"] == 1
    # at 0.999 of the limit: a = (1 + sqrt(1 - 0.999^2)) / 2, b = -0.999 / 2
    a_ = 0.5 * (1.0 + math.sqrt(1.0 - 0.999 ** 2))
    assert below.node["voltage"][1] == pytest.approx(math.hypot(a_, 0.4995), abs=1e-9)
    above = _run(graph, [0.0, -1.02 * limit], [0.0, 0.0], [1.0, 0.0])
    assert above.stop_reason == "step-limit" and above.scalars["converged"] == 0
    assert above.scalars["largest_mismatch"] > 1e-3
    with pytest.raises(ValueError, match="no solution"):
        analytic.power_flow_two_node_voltage(1.02 * limit, 0.0, 0.0, 1.0 / susceptance)


def test_lossless_line_between_two_held_voltages() -> None:
    """Two voltage-controlled nodes and a lossless line: Eq. 2 with G = 0 is
    P = b |V1||V2| sin(theta_12), and Eq. 3 gives Q_i = b (|V_i|^2 - |V1||V2| cos theta_12)."""
    b, v1, v2, p = 3.0, 1.05, 0.97, 1.4
    graph = StaticGraph.from_edges(2, [0], [1], [b])
    run = _run(graph, [p, -p], [0.0, 0.0], [v1, v2])
    theta = math.asin(p / (b * v1 * v2))
    assert list(run.node["final_state"]) == [0, 1]  # node 0 supplies: it is the slack node
    assert run.node["angle"][0] == 0.0
    assert run.node["angle"][1] == pytest.approx(-theta, abs=1e-11)
    assert analytic.power_flow_lossless_line_angle(p, b, v1, v2) == pytest.approx(theta, abs=1e-14)
    assert run.node["reactive_power"] == pytest.approx(
        [b * (v1 * v1 - v1 * v2 * math.cos(theta)), b * (v2 * v2 - v1 * v2 * math.cos(theta))], abs=1e-10)
    assert run.scalars["total_loss"] == pytest.approx(0.0, abs=1e-10)
    # more than b |V1||V2| cannot be carried
    over = _run(graph, [3.2, -3.2], [0.0, 0.0], [v1, v2])
    assert over.scalars["converged"] == 0
    with pytest.raises(ValueError, match="no solution"):
        analytic.power_flow_lossless_line_angle(3.2, b, v1, v2)


# ---------------------------------------------------------------- the equations themselves
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_solution_satisfies_equations_2_and_3_written_out(seed: int) -> None:
    """At the engine's solution the source's Eqs. 2 and 3, summed term by term
    with G and B from a line-by-line admittance matrix, return the given P at
    every node but the slack node and the given Q at every node whose voltage
    is not controlled; held voltages are at their set-points."""
    graph, active, reactive, voltage = _case(seed)
    ratio = 0.3
    run = _run(graph, active, reactive, voltage, ratio)
    assert run.stop_reason == "absorbed" and run.scalars["converged"] == 1
    y = _dense_y(graph, ratio)
    vm, th, kind = run.node["voltage"], run.node["angle"], run.node["final_state"]
    p, q = _written_out(y.real, y.imag, vm, th)
    assert p[kind != 0] == pytest.approx(active[kind != 0], abs=1e-10)
    assert q[kind == 2] == pytest.approx(reactive[kind == 2], abs=1e-10)
    assert vm[kind != 2] == pytest.approx(voltage[kind != 2], abs=1e-14)
    assert np.count_nonzero(kind == 0) == 1 and th[kind == 0][0] == 0.0
    # what the engine reports as fed in is the same sum, at every node
    assert run.node["active_power"] == pytest.approx(p, abs=1e-10)
    assert run.node["reactive_power"] == pytest.approx(q, abs=1e-10)
    # Eq. 1 in complex form
    v = vm * np.exp(1j * th)
    assert (v * np.conj(y @ v)).real == pytest.approx(p, abs=1e-12)


def test_solution_agrees_with_an_independent_root_finder() -> None:
    """The same problem given to scipy's general root finder (Powell's hybrid
    method with a numerical Jacobian), with Eqs. 2 and 3 written out as the
    residual: a different method and a different evaluation of the equations."""
    graph, active, reactive, voltage = _case(7, n=9)
    ratio = 0.2
    run = _run(graph, active, reactive, voltage, ratio)
    assert run.scalars["converged"] == 1
    kind = run.node["final_state"]
    y = _dense_y(graph, ratio)
    free_angle = np.flatnonzero(kind != 0)
    free_mag = np.flatnonzero(kind == 2)

    def residual(x: np.ndarray) -> np.ndarray:
        th = np.zeros(9)
        vm = np.where(voltage > 0, voltage, 1.0)
        th[free_angle] = x[:free_angle.size]
        vm[free_mag] = x[free_angle.size:]
        p, q = _written_out(y.real, y.imag, vm, th)
        return np.concatenate([p[free_angle] - active[free_angle], q[free_mag] - reactive[free_mag]])

    x0 = np.concatenate([np.zeros(free_angle.size), np.ones(free_mag.size)])
    found = root(residual, x0, method="hybr", tol=1e-13)
    assert found.success and np.abs(residual(found.x)).max() < 1e-10
    assert run.node["angle"][free_angle] == pytest.approx(found.x[:free_angle.size], abs=1e-9)
    assert run.node["voltage"][free_mag] == pytest.approx(found.x[free_angle.size:], abs=1e-9)


def test_losses_are_the_heat_in_the_line_resistances() -> None:
    """Energy balance: the active power fed in at all nodes together equals
    the sum over the lines of r |I|^2 with I = (V_i - V_k) / (r + ix); the
    reactive power fed in equals the sum of x |I|^2.  With r = 0 nothing is
    lost and the slack node supplies exactly the imbalance of the given powers."""
    graph, active, reactive, voltage = _case(4)
    eu, ev, w = edge_list(graph)
    x = 1.0 / w
    for ratio in (0.0, 0.15, 0.5):
        run = _run(graph, active, reactive, voltage, ratio)
        assert run.scalars["converged"] == 1
        v = run.node["voltage"] * np.exp(1j * run.node["angle"])
        current2 = np.abs((v[eu] - v[ev]) / (ratio * x + 1j * x)) ** 2
        assert run.events["loss"] == pytest.approx(ratio * x * current2, abs=1e-11)
        assert run.node["active_power"].sum() == pytest.approx(float((ratio * x * current2).sum()), abs=1e-10)
        assert run.node["reactive_power"].sum() == pytest.approx(float((x * current2).sum()), abs=1e-10)
        assert run.scalars["total_loss"] == pytest.approx(float((ratio * x * current2).sum()), abs=1e-10)
        slack = int(np.flatnonzero(run.node["final_state"] == 0)[0])
        others = np.delete(active, slack).sum()
        assert run.scalars["slack_power"] == pytest.approx(run.scalars["total_loss"] - others, abs=1e-10)
        if ratio == 0.0:
            assert run.scalars["total_loss"] == pytest.approx(0.0, abs=1e-10)
        else:
            assert run.scalars["total_loss"] > 1e-4


# ---------------------------------------------------------------- the DC limit (Section 2.2)
def test_small_injections_tend_to_the_dc_power_flow() -> None:
    """The source's three conditions for the DC equations: small angle
    differences, no losses (Y = iB) and |V| = 1.  With lossless lines and
    every voltage held at 1 the last two hold exactly, and Eq. 2 becomes
    P_i = sum_k B_ik sin(theta_ik).  Scaling balanced injections by eps, the
    AC line flows must approach the DC flows of PM-149 (Eq. 4) with an error
    of third order in eps (sin t = t - t^3/6): halving eps divides it by 8."""
    graph, _, _, _ = _case(5, n=12)
    rng = np.random.default_rng(11)
    shape = rng.normal(0.0, 1.0, 12)
    shape -= shape.mean()
    errors = []
    for eps in (0.2, 0.1, 0.05):
        dc = dc_power_flow(graph, eps * shape)
        run = _run(graph, eps * shape, np.zeros(12), np.ones(12))
        assert run.scalars["converged"] == 1
        assert np.array_equal(run.events["line_from"], dc["line_from"])
        assert run.events["active_from"] == pytest.approx(-run.events["active_to"], abs=1e-12)  # lossless
        errors.append(float(np.abs(run.events["active_from"] - dc["line_flow"]).max()))
        assert errors[-1] < 0.05 * float(np.abs(dc["line_flow"]).max())
    assert errors[0] / errors[1] == pytest.approx(8.0, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(8.0, rel=0.05)


# ---------------------------------------------------------------- the pieces
def test_jacobian_matches_finite_differences() -> None:
    """The derivatives used by Newton's method against central differences of Eq. 1."""
    graph, _, _, _ = _case(6, n=8)
    eu, ev, w = edge_list(graph)
    ybus = admittance_matrix(8, eu, ev, series_admittance(w, 0.4))
    assert ybus.toarray() == pytest.approx(_dense_y(graph, 0.4), abs=1e-13)
    rng = np.random.default_rng(3)
    vm, th = rng.uniform(0.9, 1.1, 8), rng.uniform(-0.4, 0.4, 8)
    by_angle, by_magnitude = (m.toarray() for m in power_jacobians(ybus, vm * np.exp(1j * th)))
    h = 1e-6
    for k in range(8):
        e = np.zeros(8)
        e[k] = h
        d_angle = (injected_power(ybus, vm * np.exp(1j * (th + e)))
                   - injected_power(ybus, vm * np.exp(1j * (th - e)))) / (2 * h)
        d_mag = (injected_power(ybus, (vm + e) * np.exp(1j * th))
                 - injected_power(ybus, (vm - e) * np.exp(1j * th))) / (2 * h)
        assert by_angle[:, k] == pytest.approx(d_angle, abs=1e-8)
        assert by_magnitude[:, k] == pytest.approx(d_mag, abs=1e-8)


def test_slack_node_is_the_controlled_node_with_the_largest_output() -> None:
    """Section 3.1: the slack node of a component is its voltage-controlled
    node with the maximum power output; every component has its own, and each
    component is solved on its own."""
    # two separate lines 0-1-2 and 3-4-5
    graph = StaticGraph.from_edges(6, [0, 1, 3, 4], [1, 2, 4, 5], [5.0, 5.0, 2.0, 2.0])
    active = [0.3, -0.5, 0.4, -0.2, 0.0, 0.1]
    voltage = [1.0, 0.0, 1.0, 0.0, 1.02, 1.0]
    run = _run(graph, active, [0.0, -0.1, 0.0, -0.05, 0.0, 0.0], voltage, 0.1)
    assert run.scalars["converged"] == 1 and run.scalars["n_parts"] == 2
    # first part: nodes 0 and 2 are controlled, node 2 has the larger output
    # second part: nodes 4 and 5 are controlled, node 5 has the larger output
    assert list(run.node["final_state"]) == [1, 2, 0, 2, 1, 0]
    assert run.node["angle"][2] == 0.0 and run.node["angle"][5] == 0.0
    # each part balances on its own: its slack node covers its own demand and loss
    part_one = run.node["active_power"][:3].sum()
    part_two = run.node["active_power"][3:].sum()
    assert part_one == pytest.approx(run.events["loss"][:2].sum(), abs=1e-10)
    assert part_two == pytest.approx(run.events["loss"][2:].sum(), abs=1e-10)
    # the second part alone gives the same voltages
    alone = _run(StaticGraph.from_edges(3, [0, 1], [1, 2], [2.0, 2.0]), active[3:], [-0.05, 0.0, 0.0],
                 voltage[3:], 0.1)
    assert alone.node["voltage"] == pytest.approx(run.node["voltage"][3:], abs=1e-12)
    assert alone.node["angle"] == pytest.approx(run.node["angle"][3:], abs=1e-12)
