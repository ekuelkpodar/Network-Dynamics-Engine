"""PM-249 Adaptive flow network (Tero, Kobayashi, Nakagaki 2007) against
results that do not come from the engine: Kirchhoff's equations on a bridge
solved by hand, the source's analysis of the T-shaped and the ring-shaped
graph (Sections 5.1 to 5.3), an independent integration of its Eq. (8), and
the outcomes it reports for its maze (Section 4).

Two tubes between the same pair of nodes are written with a node in the
middle of each (the network format merges parallel links).  The two halves of
a tube carry the same flux, so with equal initial conductivities they stay
equal and behave as the one tube."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.engines.e13_adaptive import adapt, pressure_plan, solve_pressures, tube_fluxes
from unde.engines.e13_network_solver import edge_list, node_balance, solve_potentials
from unde.run.config import InitSpec
from unde.substrates import erdos_renyi
from unde.substrates.static import StaticGraph

MODEL = "PM-249"


def _two_tubes(length_1: float, length_2: float) -> StaticGraph:
    """Source 0 and sink 1 joined by tube 1 (through node 2) and tube 2 (through node 3).
    Link order: (0,2), (0,3), (1,2), (1,3)."""
    return StaticGraph.from_edges(4, [0, 2, 0, 3], [2, 1, 3, 1],
                                  [length_1 / 2, length_1 / 2, length_2 / 2, length_2 / 2])


def _start(d1: float, d2: float) -> InitSpec:
    return InitSpec(mode="nodes", nodes=[0, 1], values=[d1, d2, d1, d2])


def _final(r: object) -> tuple[float, float]:
    d = r.events["conductivity"]  # type: ignore[attr-defined]
    assert d[0] == pytest.approx(d[2], rel=1e-12) and d[1] == pytest.approx(d[3], rel=1e-12)
    return float(d[0]), float(d[1])


def test_fluxes_on_a_bridge_are_kirchhoffs() -> None:
    """A Wheatstone bridge solved by hand in exact fractions.

    Nodes: 0 source, 3 sink, 1 and 2 in between.  Conductances D/L: 0-1: 2,
    0-2: 1, 1-2: 3, 1-3: 1, 2-3: 2.  With p3 = 0 and unit flux in at node 0:

        node 0:  2 (p0 - p1) + (p0 - p2) = 1
        node 1:  2 (p1 - p0) + 3 (p1 - p2) + p1 = 0
        node 2:  (p2 - p0) + 3 (p2 - p1) + 2 p2 = 0

    The last two give p1 = 5 p2 / 4 and p0 = 9 p2 / 4, the first then
    p2 = 4/13: p0 = 9/13, p1 = 5/13, p2 = 4/13 (checked below in fractions).
    One adaptation step then follows the source's scheme.
    """
    p0, p1, p2 = Fraction(9, 13), Fraction(5, 13), Fraction(4, 13)
    assert 2 * (p0 - p1) + (p0 - p2) == 1
    assert 2 * (p1 - p0) + 3 * (p1 - p2) + p1 == 0
    assert (p2 - p0) + 3 * (p2 - p1) + 2 * p2 == 0
    flux = [2 * (p0 - p1), p0 - p2, 3 * (p1 - p2), p1, 2 * p2]  # 8/13, 5/13, 3/13, 5/13, 8/13
    assert flux[3] + flux[4] == 1

    graph = StaticGraph.from_edges(4, [0, 0, 1, 1, 2], [1, 2, 2, 3, 3], [0.5, 2.0, 1.0, 3.0, 0.25])
    eu, ev, length = edge_list(graph)
    assert list(zip(eu.tolist(), ev.tolist(), strict=True)) == [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
    d = np.array([1.0, 2.0, 3.0, 3.0, 0.5])  # D / L = 2, 1, 3, 1, 2
    p, q = tube_fluxes(4, eu, ev, d, length, 0, 3)
    assert p == pytest.approx([9 / 13, 5 / 13, 4 / 13, 0.0], abs=1e-14)
    assert q == pytest.approx([float(f) for f in flux], abs=1e-14)

    # one step of the semi-implicit scheme with mu = 2, dt = 0.5: (D + dt Q^2) / (1 + dt)
    stepped = adapt(d, q, 0.5, "power", 2.0, 0.0)
    assert stepped == pytest.approx([(v + 0.5 * float(f) ** 2) / 1.5 for v, f in zip(d, flux, strict=True)])
    # through the engine: the conductivities after one step, and the fluxes of the new state
    r = simulate(MODEL, graph, {"mu": 2.0, "dt": 0.5},
                 initial=InitSpec(mode="nodes", nodes=[0, 3], values=d.tolist()), max_steps=1, max_time=10.0)
    assert r.events["conductivity"] == pytest.approx(stepped, rel=1e-13)
    assert r.series["pressure difference"][0] == pytest.approx(9 / 13)
    # the saturating response: (1 + a) Q^mu / (1 + a Q^mu)
    sat = adapt(d, q, 0.5, "saturating", 3.0, 15.0)
    f0 = 16 * (8 / 13) ** 3 / (1 + 15 * (8 / 13) ** 3)
    assert sat[0] == pytest.approx((1.0 + 0.5 * f0) / 1.5)
    assert analytic.physarum_flux_response(8 / 13, "saturating", 3.0, 15.0) == pytest.approx(f0)


def test_pressures_agree_with_the_solver_of_the_other_e13_models() -> None:
    """The pressure equations are laid out once per run and refilled at every
    step.  On a random weighted network the result must equal that of the
    general solver used by the power-flow and fuse models, and must satisfy
    Eq. (6) node by node: net outflow +1 at the source, -1 at the sink, 0 elsewhere."""
    graph = erdos_renyi(60, 4.0, seed=5)
    eu, ev, _ = edge_list(graph)
    rng = np.random.default_rng(11)
    length = rng.uniform(0.5, 3.0, eu.size)
    d = rng.uniform(0.01, 2.0, eu.size)
    plan = pressure_plan(graph.n_nodes, eu, ev, length, 3, 17)
    p, q = solve_pressures(plan, d)
    injection = np.zeros(graph.n_nodes)
    injection[3] = 1.0
    reference = solve_potentials(graph.n_nodes, eu, ev, d / length, injection, np.array([17]),
                                 np.zeros(1), "direct")
    joined = np.isfinite(reference)
    assert np.array_equal(joined, np.isfinite(p)) and joined.sum() > 50
    assert p[joined] == pytest.approx(reference[joined], abs=1e-12)
    expected = np.zeros(graph.n_nodes)
    expected[3], expected[17] = 1.0, -1.0
    assert node_balance(graph.n_nodes, eu, ev, q) == pytest.approx(expected, abs=1e-12)
    # the same plan with other conductivities: a tube at exactly 0 carries nothing
    d2 = d.copy()
    d2[::7] = 0.0
    p2, q2 = solve_pressures(plan, d2)
    assert np.all(q2[::7] == 0.0)
    assert node_balance(graph.n_nodes, eu, ev, q2) == pytest.approx(expected, abs=1e-12)
    ref2 = solve_potentials(graph.n_nodes, eu, ev, d2 / length, injection, np.array([17]), np.zeros(1), "direct")
    both = np.isfinite(ref2) & np.isfinite(p2)
    assert p2[both] == pytest.approx(ref2[both], abs=1e-12) and both.sum() > 40


@pytest.mark.parametrize(("response", "mu"), [("power", 0.5), ("power", 1.0), ("power", 2.0),
                                              ("saturating", 3.0)])
def test_t_shaped_graph_loses_its_dead_end_exponentially(response: str, mu: float) -> None:
    """Section 5.1: nodes 1-3-2 in a line with a dead end 3-4.  'Q13 = Q32 = 1
    and Q34 = 0, regardless of the form of the function f(Q).  Thus, D34
    vanishes exponentially, while D13 and D32 converge to f(1) = 1.'

    With the semi-implicit step the dead end is D(0) / (1 + dt)^n exactly, and
    the two live tubes are 1 - (1 - D(0)) / (1 + dt)^n.
    """
    graph = StaticGraph.from_edges(4, [0, 2, 2], [2, 1, 3])  # 0 source, 1 sink, 2 junction, 3 dead end
    dt, steps = 0.05, 400
    r = simulate(MODEL, graph, {"response": response, "mu": mu, "dt": dt},
                 initial=InitSpec(mode="nodes", nodes=[0, 1], values=[0.6, 0.9, 0.8]),
                 max_time=dt * steps)
    assert r.stop_reason == "time-limit" and r.t[-1] == pytest.approx(20.0)
    shrink = (1.0 + dt) ** -steps
    live_0, live_1, dead = r.events["conductivity"]  # links (0,2), (1,2), (2,3)
    assert dead == pytest.approx(0.8 * shrink, rel=1e-10)
    assert live_0 == pytest.approx(1.0 - 0.4 * shrink, rel=1e-12)
    assert live_1 == pytest.approx(1.0 - 0.1 * shrink, rel=1e-12)
    assert r.events["flux"] == pytest.approx([1.0, -1.0, 0.0], abs=1e-12)
    # the step is short enough for the decay to be close to exp(-t)
    assert math.log(dead / 0.8) == pytest.approx(-20.0, rel=0.03)
    assert r.scalars["remaining_tubes"] == 2 and r.scalars["only_shortest_path_remains"] == 1
    assert r.node["final_state"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("mu", [0.5, 0.8, 0.9])
@pytest.mark.parametrize("start", [(0.6, 0.9), (1.0, 0.01), (0.02, 0.7)])
def test_ring_with_mu_below_one_ends_at_the_equilibrium_b(mu: float, start: tuple[float, float]) -> None:
    """Section 5.2, mu < 1: 'both of the tubes invariably survive, whatever the
    initial conditions.  The final state is given by the equilibrium point B',
    whose coordinates the source gives in closed form."""
    r = simulate(MODEL, _two_tubes(1.0, 1.1), {"mu": mu, "dt": 0.05}, initial=_start(*start),
                 max_time=400.0)
    b = analytic.physarum_two_tube_equilibrium(mu, 1.0, 1.1)
    # an equilibrium of the equation is a fixed point of the scheme for any step
    assert _final(r) == pytest.approx(b, rel=1e-8)
    assert b[0] > b[1] and r.scalars["remaining_tubes"] == 4
    assert analytic.physarum_two_tube_winner(mu, 1.0, 1.1, *start) == 0


@pytest.mark.parametrize("start", [(0.6, 0.9), (0.9, 0.6), (0.05, 1.0)])
@pytest.mark.parametrize("lengths", [(1.0, 1.1), (1.1, 1.0)])
def test_ring_with_mu_one_keeps_the_shorter_tube(lengths: tuple[float, float],
                                                 start: tuple[float, float]) -> None:
    """Section 5.2, mu = 1, L1 != L2: 'only the shorter edge survives', 'regardless of initial values'."""
    r = simulate(MODEL, _two_tubes(*lengths), {"mu": 1.0, "dt": 0.1}, initial=_start(*start),
                 max_time=500.0)
    d = _final(r)
    short = 0 if lengths[0] < lengths[1] else 1
    assert d[short] == pytest.approx(1.0, abs=1e-9) and d[1 - short] < 1e-12
    assert r.scalars["only_shortest_path_remains"] == 1
    assert analytic.physarum_two_tube_winner(1.0, *lengths, *start) == short + 1


def test_ring_with_mu_one_and_equal_lengths_keeps_the_initial_ratio() -> None:
    """Section 5.2, mu = 1, L1 = L2: 'the ratio of D1 and D2 remains constant
    along each orbit', and the final state lies on the segment D1 + D2 = 1."""
    r = simulate(MODEL, _two_tubes(1.0, 1.0), {"mu": 1.0, "dt": 0.05}, initial=_start(0.9, 0.3),
                 max_time=60.0)
    d1, d2 = _final(r)
    assert d1 / d2 == pytest.approx(3.0, rel=1e-10) and d1 + d2 == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("mu", [1.2, 2.0])
def test_ring_with_mu_above_one_is_decided_by_the_separatrix(mu: float) -> None:
    """Section 5.2, mu > 1: 'the tube which has a greater value of
    D^(mu-1) / L^mu in the initial state is the one that ultimately survives';
    the separatrix is D1 / D2 = (L1 / L2)^(mu / (mu - 1)) (caption of Fig. 13).
    Starts 3% to either side of it end at A1 = (1, 0) and A2 = (0, 1)."""
    l1, l2 = 1.0, 1.1
    edge = (l1 / l2) ** (mu / (mu - 1.0))  # D1 / D2 on the separatrix
    for factor, winner in ((1.03, 1), (0.97, 2)):
        start = (0.8 * edge * factor, 0.8)
        assert analytic.physarum_two_tube_winner(mu, l1, l2, *start) == winner
        r = simulate(MODEL, _two_tubes(l1, l2), {"mu": mu, "dt": 0.02}, initial=_start(*start),
                     max_time=300.0)
        d = _final(r)
        assert d[winner - 1] == pytest.approx(1.0, abs=1e-9) and d[2 - winner] < 1e-9
    # the equilibrium B lies on the separatrix
    b = analytic.physarum_two_tube_equilibrium(mu, l1, l2)
    assert b[0] / b[1] == pytest.approx(edge, rel=1e-12)


@pytest.mark.parametrize(("response", "mu", "a"), [("power", 0.8, 0.0), ("power", 1.2, 0.0),
                                                   ("saturating", 3.0, 22.0)])
def test_run_converges_to_the_solution_of_equation_8_at_first_order(response: str, mu: float,
                                                                    a: float) -> None:
    """The source's Eq. (8) for two tubes, integrated independently to high
    accuracy.  The semi-implicit scheme is of first order: the error at time 5
    halves when the step halves, and is below 0.01 at the default step 0.05
    (measured 0.0035, 0.0044 and 0.0056 in the three cases)."""
    l1, l2 = 1.0, 1.1

    def rhs(t: float, d: np.ndarray) -> np.ndarray:
        q = d / np.array([l1, l2])
        q = q / q.sum()
        f = q ** mu if response == "power" else (1.0 + a) * q ** mu / (1.0 + a * q ** mu)
        return np.asarray(f - d)

    exact = solve_ivp(rhs, (0.0, 5.0), [0.6, 0.9], rtol=1e-12, atol=1e-14).y[:, -1]
    errors = []
    for dt in (0.1, 0.05, 0.025):
        r = simulate(MODEL, _two_tubes(l1, l2), {"response": response, "mu": mu, "a": a, "dt": dt},
                     initial=_start(0.6, 0.9), max_time=5.0)
        assert r.t[-1] == pytest.approx(5.0)
        errors.append(float(np.abs(np.array(_final(r)) - exact).max()))
    assert errors[1] < 0.01
    for coarse, fine in pairwise(errors):
        assert 1.8 < coarse / fine < 2.2


def test_critical_value_of_the_saturating_response_is_the_sources() -> None:
    """Section 5.3 (caption of Fig. 15): mu = 3, L1 = 1.0, L2 = 1.1, 'the
    critical value of a is numerically obtained as a_c = 24.73'.  The value
    here comes from counting the equilibria of Eq. (8), not from a run.

    The runs: at a = 20 (Fig. 15a) a start on the equal-conductivity line ends
    with one tube; at a = 27 (Fig. 15b) it ends with both (the point C1), while
    a strongly biased start still ends with one.
    """
    ac = analytic.physarum_coexistence_threshold(3.0, 1.0, 1.1)
    assert round(ac, 2) == 24.73
    graph = _two_tubes(1.0, 1.1)

    def end(a: float, start: tuple[float, float]) -> tuple[float, float]:
        r = simulate(MODEL, graph, {"response": "saturating", "mu": 3.0, "a": a, "dt": 0.05},
                     initial=_start(*start), max_time=400.0)
        assert r.scalars["largest_rate_of_change"] < 1e-9
        return _final(r)

    low = end(20.0, (0.7, 0.7))
    assert low[0] == pytest.approx(1.0, abs=1e-8) and low[1] < 1e-8
    both = end(27.0, (0.7, 0.7))
    assert min(both) > 0.3
    # C1 is an equilibrium: D_i = f(Q_i) with Q_1 + Q_2 = 1 and Q_i proportional to D_i / L_i
    q1 = both[0] / 1.0 / (both[0] / 1.0 + both[1] / 1.1)
    assert both[0] == pytest.approx(analytic.physarum_flux_response(q1, "saturating", 3.0, 27.0), abs=1e-8)
    assert both[1] == pytest.approx(analytic.physarum_flux_response(1.0 - q1, "saturating", 3.0, 27.0), abs=1e-8)
    biased = end(27.0, (0.1, 0.9))
    assert biased[1] == pytest.approx(1.0, abs=1e-8) and biased[0] < 1e-8
    # just below and just above the critical value, from the same start
    assert min(end(ac - 0.5, (0.7, 0.7))) < 1e-8
    assert min(end(ac + 0.5, (0.7, 0.7))) > 0.3


# ---------------------------------------------------------------- the maze
#: lengths of the four competing paths of the source's maze (table of Section 4)
ALPHA_1, ALPHA_2, BETA_1, BETA_2 = 15.425, 16.500, 18.164, 19.000


def _maze() -> tuple[StaticGraph, dict[str, list[int]]]:
    """A graph with the structure of the source's Fig. 4(b) and its path lengths.

    The wiring of the source's maze graph (Fig. 2d) is not given in numbers;
    what decides the competition is given: the lengths of the paths alpha 1,
    alpha 2 (two routes between the same pair of junctions) and beta 1, beta 2
    (two routes between another pair), and how many edges each has (alpha 2
    one edge, alpha 1 two, beta 1 two, beta 2 four).  The connecting pieces
    gamma 1 to gamma 3 carry the whole flux whatever their length (here 1, 2,
    1.5), and three dead ends are added.

    Nodes: 0 source, 1 sink, 2-3 the junctions of the alpha pair, 4-5 those of
    the beta pair, 6 the node inside alpha 1, 7 inside beta 1, 8-10 inside
    beta 2, 11 inside alpha 2 (so that the two alpha routes are not one merged
    link; alpha 2 then has two halves that start equal), 12-14 dead ends.
    Returns the graph and, for every path, the positions of its links in the
    link list.
    """
    links = {
        "gamma": [(0, 2, 1.0), (3, 4, 2.0), (5, 1, 1.5)],
        "alpha1": [(2, 6, 7.0), (6, 3, ALPHA_1 - 7.0)],
        "alpha2": [(2, 11, ALPHA_2 / 2), (11, 3, ALPHA_2 / 2)],
        "beta1": [(4, 7, 9.0), (7, 5, BETA_1 - 9.0)],
        "beta2": [(4, 8, 4.0), (8, 9, 5.0), (9, 10, 6.0), (10, 5, BETA_2 - 15.0)],
        "dead": [(2, 12, 3.0), (7, 13, 2.5), (13, 14, 1.0)],
    }
    flat = [link for group in links.values() for link in group]
    graph = StaticGraph.from_edges(15, [u for u, _, _ in flat], [v for _, v, _ in flat],
                                   [w for _, _, w in flat])
    eu, ev, _ = edge_list(graph)
    index = {(int(u), int(v)): k for k, (u, v) in enumerate(zip(eu, ev, strict=True))}
    where = {name: [index[(min(u, v), max(u, v))] for u, v, _ in group] for name, group in links.items()}
    return graph, where


def _maze_run(params: dict[str, object], seed: int, max_time: float,
              values: list[float] | None = None) -> tuple[dict[str, bool], object]:
    graph, where = _maze()
    r = simulate(MODEL, graph, {"dt": 0.05, **params},
                 initial=InitSpec(mode="nodes", nodes=[0, 1], values=values), seed=seed,
                 max_time=max_time)
    d = r.events["conductivity"]
    alive = {}
    for name, idx in where.items():
        state = d[idx] > 1e-3
        assert state.all() or not state.any(), f"path {name} is half gone"
        alive[name] = bool(state.all())
    return alive, r


def test_maze_dead_ends_are_cut_by_time_five() -> None:
    """Section 4: 'In all the simulations, the dead end paths vanish first ...
    Actually dead end cutting is completed by the time t = 5'.  A dead end
    decays as exp(-t) from at most 1: below 0.01 at time 5, while every
    competing path is still there, and the connecting paths approach 1."""
    for params in ({"mu": 1.2}, {"mu": 0.9}, {"mu": 1.0}, {"response": "saturating", "mu": 3.0, "a": 22.0}):
        graph, where = _maze()
        r = simulate(MODEL, graph, {"dt": 0.05, **params}, initial=[0, 1], seed=3, max_time=5.0)
        d = r.events["conductivity"]
        assert d[where["dead"]].max() < 0.01
        assert min(d[where[k]].min() for k in ("alpha1", "alpha2", "beta1", "beta2")) > 0.05
        assert np.abs(d[where["gamma"]] - 1.0).max() < 0.01


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_maze_type_one_outcomes_of_section_4(seed: int) -> None:
    """Section 4.1, from random initial conductivities in [0.5, 1.0].

    mu = 1 (Fig. 9): 'the shortest path always survives'.
    mu < 1 (Figs. 7, 8): 'All of the paths alpha 1, alpha 2, beta 1, and
    beta 2 survive at the end ... the shorter path finally achieves higher
    conductivity', and the difference between beta 1 and beta 2 is smaller
    than that between alpha 1 and alpha 2.
    mu > 1 (Figs. 5, 6): 'one of the paths alpha 1 and alpha 2 and one of the
    paths beta 1 and beta 2 are selected'.
    """
    alive, r = _maze_run({"mu": 1.0}, seed, 1500.0)
    assert alive == {"gamma": True, "alpha1": True, "alpha2": False, "beta1": True, "beta2": False,
                     "dead": False}
    assert r.scalars["only_shortest_path_remains"] == 1  # type: ignore[attr-defined]
    assert r.scalars["remaining_length"] == pytest.approx(ALPHA_1 + BETA_1 + 4.5)  # type: ignore[attr-defined]

    _, where = _maze()
    for mu in (0.9, 0.5):
        alive, r = _maze_run({"mu": mu}, seed, 400.0)
        assert all(alive[k] for k in ("alpha1", "alpha2", "beta1", "beta2")) and not alive["dead"]
        d = r.events["conductivity"]  # type: ignore[attr-defined]
        for short, long, l_short, l_long in (("alpha1", "alpha2", ALPHA_1, ALPHA_2),
                                             ("beta1", "beta2", BETA_1, BETA_2)):
            b = analytic.physarum_two_tube_equilibrium(mu, l_short, l_long)
            assert d[where[short]] == pytest.approx(b[0], rel=1e-6)
            assert d[where[long]] == pytest.approx(b[1], rel=1e-6)
        gap_alpha = d[where["alpha1"][0]] - d[where["alpha2"][0]]
        gap_beta = d[where["beta1"][0]] - d[where["beta2"][0]]
        assert gap_alpha > gap_beta > 0

    for mu in (1.2, 2.0):
        alive, _ = _maze_run({"mu": mu}, seed, 600.0)
        assert alive["alpha1"] != alive["alpha2"] and alive["beta1"] != alive["beta2"]
        assert alive["gamma"] and not alive["dead"]


def test_maze_with_mu_above_one_finds_the_shortest_path_from_a_uniform_start() -> None:
    """Section 4.1, Case I: 'If the initial value of Dij is taken as almost
    uniform, paths alpha 1 and beta 1 always survive ...  However, the path
    beta 2 can remain instead of beta 1 ... if the initial conductivity of the
    path beta 1 is set smaller than the one of beta 2' (Fig. 5c-d: beta 1
    started in [0.25, 0.50])."""
    graph, where = _maze()
    m = graph.n_edges
    alive, r = _maze_run({"mu": 1.2}, 0, 600.0, values=[0.75] * m)
    assert alive["alpha1"] and alive["beta1"] and not alive["alpha2"] and not alive["beta2"]
    assert r.scalars["only_shortest_path_remains"] == 1  # type: ignore[attr-defined]
    biased = np.full(m, 0.75)
    biased[where["beta1"]] = 0.375
    alive, _ = _maze_run({"mu": 1.2}, 0, 600.0, values=biased.tolist())
    assert alive["alpha1"] and alive["beta2"] and not alive["beta1"]


def test_maze_type_two_outcomes_of_figure_10() -> None:
    """Section 4.2 and Fig. 10 (mu = 3): at a = 15 'only one of the competing
    paths remains'; at a = 22 'only one of the pair alpha 1 and alpha 2
    survives, while both of the pair beta 1 and beta 2 remain'; at a = 27 'all
    the competing paths can survive'.

    The critical values for the two pairs, from the equilibria of two tubes
    with the lengths of the table, lie between those three values of a: this
    is an independent explanation of the three panels.  The runs start from
    equal conductivities (a random start within [0.5, 1.0] can leave one tube
    of a pair so far behind that it vanishes even above the critical value,
    as the source notes for Fig. 15b).
    """
    ac_alpha = analytic.physarum_coexistence_threshold(3.0, ALPHA_1, ALPHA_2)
    ac_beta = analytic.physarum_coexistence_threshold(3.0, BETA_1, BETA_2)
    assert 15.0 < ac_beta < 22.0 < ac_alpha < 27.0
    assert (round(ac_alpha, 2), round(ac_beta, 2)) == (22.50, 20.70)
    m = _maze()[0].n_edges
    expected = {15.0: (1, 1), 22.0: (1, 2), 27.0: (2, 2)}
    for a, (n_alpha, n_beta) in expected.items():
        alive, _ = _maze_run({"response": "saturating", "mu": 3.0, "a": a}, 0, 800.0, values=[0.75] * m)
        assert alive["alpha1"] + alive["alpha2"] == n_alpha
        assert alive["beta1"] + alive["beta2"] == n_beta
        assert alive["alpha1"] and alive["beta1"]  # the shorter one of a pair is never the one lost
