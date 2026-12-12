"""Verification of PM-311, lateral inhibition by Delta-Notch signalling,
against Collier, Monk, Maini, Lewis, J. theor. Biol. 183, 429 (1996).

Exact checks: the right-hand side on a small network written out by hand, the
steady states of two cells (Appendix A) found here by root finding, and the
growth rates of small patterns (Appendix B).  Published results: the two-cell
run of Fig. 3, the absence of adjacent low-Notch cells on a line (Fig. 4 and
text), and the pattern of period three on a hexagonal array (Fig. 5a, text).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from unde import analytic, simulate
from unde.engines.e4_ode import SYSTEMS
from unde.run.config import InitSpec
from unde.substrates import complete, path, ring
from unde.substrates.static import StaticGraph

A, B, K, H, V = 0.01, 100.0, 2.0, 2.0, 1.0  # Eq. 5


def f(x: float) -> float:
    return x ** K / (A + x ** K)


def g(x: float) -> float:
    return 1.0 / (1.0 + B * x ** H)


def hexagonal(rows: int, columns: int, periodic: bool = True) -> StaticGraph:
    """An array of hexagonal cells labelled (l, j) as in the source's Fig. 2:
    the neighbours of (l, j) are (l±1, j), (l, j±1), (l+1, j+1) and (l−1, j−1)."""
    edges = set()
    for cell_l in range(rows):
        for cell_j in range(columns):
            for dl, dj in ((1, 0), (0, 1), (1, 1)):
                l2, j2 = cell_l + dl, cell_j + dj
                if periodic:
                    l2, j2 = l2 % rows, j2 % columns
                elif not (l2 < rows and j2 < columns):
                    continue
                u, v = cell_l * columns + cell_j, l2 * columns + j2
                edges.add((min(u, v), max(u, v)))
    e = np.array(sorted(edges))
    return StaticGraph.from_edges(rows * columns, e[:, 0], e[:, 1])


def test_right_hand_side_is_equation_2_on_a_small_network() -> None:
    """Eq. 2 written out for a path of three cells, with the mean over the
    neighbours (contacts = 0) and with two contacts per cell (zero Delta beyond
    both ends), against the function the engine integrates."""
    spec_params = {"a": 0.2, "b": 3.0, "v": 0.7, "k": 1.5, "h": 2.5, "start_low": 0.95,
                   "start_high": 1.0}
    n = np.array([0.3, 0.8, 0.5])
    d = np.array([0.6, 0.1, 0.9])

    def fx(x: float) -> float:
        return x ** 1.5 / (0.2 + x ** 1.5)

    def gx(x: float) -> float:
        return 1.0 / (1.0 + 3.0 * x ** 2.5)

    system = SYSTEMS["lateral-inhibition"]
    from unde import models
    spec = models.get("PM-311")
    for contacts, means in ((0, (d[1], (d[0] + d[2]) / 2, d[1])),
                            (2, (d[1] / 2, (d[0] + d[2]) / 2, d[1] / 2))):
        shared = system.prepare(spec, path(3), {**spec_params, "contacts": contacts})
        ctx, y0 = system.begin(shared, InitSpec(mode="values", values=[*n, *d]), 0)
        assert np.array_equal(y0, np.concatenate([n, d]))
        expected = [fx(m) - x for m, x in zip(means, n, strict=True)]
        expected += [0.7 * (gx(x) - y) for x, y in zip(n, d, strict=True)]
        assert system.rhs(0.0, y0, ctx) == pytest.approx(expected, rel=1e-14)


def test_two_cells_settle_on_the_steady_states_of_appendix_a() -> None:
    """Appendix A: two cells in contact have one homogeneous steady state
    n* = f(g(n*)), and when f'g' < −1 a pair of patterned states (x1, x2) with
    x1 = f(g(x2)), x2 = f(g(x1)).  The roots are found here with a root finder;
    the run must end on them, with the cell that starts lower in Notch ending
    low, and cells that start exactly alike must stay alike."""
    x0 = brentq(lambda x: f(g(x)) - x, 0.0, 1.0, xtol=1e-15)
    low = brentq(lambda x: f(g(f(g(x)))) - x, 1e-6, 0.5 * x0, xtol=1e-15)
    high = f(g(low))
    assert low < x0 < high and f(g(high)) == pytest.approx(low, rel=1e-10)
    assert analytic.lateral_inhibition_homogeneous_state() == pytest.approx((x0, g(x0)), rel=1e-12)
    assert analytic.lateral_inhibition_two_cell_states() == pytest.approx((low, high), rel=1e-9)
    # the feedback is strong enough: Eq. 3
    assert analytic.lateral_inhibition_feedback() < -1.0

    r = simulate("PM-311", complete(2), initial=[0.5, 0.51, 0.5, 0.5], max_time=80.0)
    assert r.node["notch"] == pytest.approx([low, high], rel=1e-8)
    assert r.node["delta"] == pytest.approx([g(low), g(high)], rel=1e-8)
    assert list(r.node["low_notch"]) == [1, 0]
    assert r.scalars["homogeneous_notch"] == pytest.approx(x0, rel=1e-12)

    r = simulate("PM-311", complete(2), initial=[0.9, 0.9, 0.7, 0.7], max_time=80.0)
    assert r.node["notch"] == pytest.approx([x0, x0], rel=1e-8)
    assert r.node["delta"] == pytest.approx([g(x0), g(x0)], rel=1e-8)

    # weak feedback (b = 1: f'g' = -0.02): only the homogeneous state, and unlike cells become alike
    assert analytic.lateral_inhibition_feedback(b=1.0) > -1.0
    assert analytic.lateral_inhibition_two_cell_states(b=1.0) is None
    r = simulate("PM-311", complete(2), b=1.0, initial=[0.2, 0.9, 0.9, 0.1], max_time=80.0)
    n_star = analytic.lateral_inhibition_homogeneous_state(b=1.0)[0]
    assert r.node["notch"] == pytest.approx([n_star, n_star], rel=1e-8)


def _measured_rate(graph: StaticGraph, pattern: np.ndarray, t0: float, t1: float, **params: float) -> float:
    """Growth rate of a small pattern added to the homogeneous state, from the
    range of Notch levels at two times."""
    defaults = {"a": A, "b": B, "k": K, "h": H}
    used = {**defaults, **{k: v for k, v in params.items() if k in defaults}}
    x0, d0 = analytic.lateral_inhibition_homogeneous_state(**used)
    start = [*(x0 + 1e-9 * pattern), *np.full(pattern.size, d0)]
    r = simulate("PM-311", graph, initial=start, max_time=t1, **params)
    spread = r.series["notch_range"]
    i0, i1 = int(np.searchsorted(r.t, t0)), len(r.t) - 1
    return float(math.log(spread[i1] / spread[i0]) / (r.t[i1] - r.t[i0]))


@pytest.mark.parametrize("v", [1.0, 0.3, 4.0])
def test_growth_rate_on_a_ring_is_the_eigenvalue_of_appendix_b(v: float) -> None:
    """Appendix B, point (3): on a line of cells the alternating pattern grows
    fastest, at the rate (1/2)[−(1 + v) + sqrt((1 − v)² − 4 v f'g')].  The
    formula is evaluated here from f and g by hand."""
    x0 = brentq(lambda x: f(g(x)) - x, 0.0, 1.0, xtol=1e-15)
    d0 = g(x0)
    df = A * K * d0 ** (K - 1) / (A + d0 ** K) ** 2
    dg = -B * H * x0 ** (H - 1) / (1 + B * x0 ** H) ** 2
    assert analytic.lateral_inhibition_feedback() == pytest.approx(df * dg, rel=1e-10)
    rate = 0.5 * (-(1 + v) + math.sqrt((1 - v) ** 2 - 4 * v * df * dg))
    assert analytic.lateral_inhibition_growth_rate(v=v) == pytest.approx(rate, rel=1e-10)
    assert rate > 0
    pattern = np.array([1.0, -1.0] * 6)
    assert analytic.lateral_inhibition_network_mode(ring(12)) == pytest.approx(-1.0, abs=1e-12)
    # start measuring after the decaying part of the perturbation is gone; stop while it is small
    measured = _measured_rate(ring(12), pattern, 8.0 / (1 + v), 16.0 / (1 + v) + 8.0, v=v)
    assert measured == pytest.approx(rate, rel=1e-4)


def test_growth_rate_on_a_hexagonal_array_is_the_eigenvalue_of_appendix_b() -> None:
    """Appendix B, hexagonal array: the fastest pattern has period three in
    l + j and grows at (1/2)[−(1 + v) + sqrt((1 − v)² − 2 v f'g')], more slowly
    than on a line."""
    fb = analytic.lateral_inhibition_feedback()
    rate = 0.5 * (-2.0 + math.sqrt(-2.0 * fb))
    assert analytic.lateral_inhibition_growth_rate(mode=-0.5) == pytest.approx(rate, rel=1e-12)
    assert 0 < rate < analytic.lateral_inhibition_growth_rate()
    graph = hexagonal(6, 6)
    assert np.all(graph.out_degree == 6)
    assert analytic.lateral_inhibition_network_mode(graph) == pytest.approx(-0.5, abs=1e-12)
    pattern = np.array([math.cos(2 * math.pi * (cell_l + cell_j) / 3)
                        for cell_l in range(6) for cell_j in range(6)])
    measured = _measured_rate(graph, pattern, 20.0, 80.0)
    assert measured == pytest.approx(rate, rel=1e-4)


def test_homogeneous_state_is_stable_below_the_feedback_threshold() -> None:
    """Eq. 3 and Appendix B: the homogeneous state is unstable on a line when
    f'g' < −1 and on a hexagonal array only when f'g' < −2.  With b = 25 the
    feedback is −1.59: a pattern grows on a ring and decays on the hexagonal
    array; with b = 5 (−0.38) it decays on both."""
    fb = analytic.lateral_inhibition_feedback(b=25.0)
    assert -2.0 < fb < -1.0
    alternating = np.array([1.0, -1.0] * 6)
    three = np.array([math.cos(2 * math.pi * (cell_l + cell_j) / 3)
                      for cell_l in range(6) for cell_j in range(6)])
    on_ring = _measured_rate(ring(12), alternating, 10.0, 30.0, b=25.0)
    assert on_ring == pytest.approx(analytic.lateral_inhibition_growth_rate(b=25.0), rel=1e-4)
    assert on_ring > 0
    on_array = _measured_rate(hexagonal(6, 6), three, 10.0, 30.0, b=25.0)
    assert on_array == pytest.approx(analytic.lateral_inhibition_growth_rate(b=25.0, mode=-0.5), rel=1e-4)
    assert on_array < 0
    assert analytic.lateral_inhibition_feedback(b=5.0) > -1.0
    assert _measured_rate(ring(12), alternating, 5.0, 12.0, b=5.0) < 0
    # the full equations agree: from the source's random start the cells of the array end alike
    r = simulate("PM-311", hexagonal(6, 6), b=25.0, max_time=200.0, seed=1)
    assert r.scalars["final_notch_range"] < 1e-6
    r = simulate("PM-311", ring(12), b=25.0, max_time=200.0, seed=1)
    assert r.scalars["final_notch_range"] > 0.1


def test_two_cells_with_zero_boundary_as_in_figure_3() -> None:
    """Fig. 3: two cells in a line with no Delta beyond the ends, the values of
    Eq. 5, n1(0) = d1(0) = 1 and n2(0) = d2(0) = 0.99.  'The levels of Notch and
    Delta activity in the two cells remain similar until they approach the
    (unstable) homogeneous steady state levels, after which they diverge...
    Cell 1 has a low level of Notch activity ... while Cell 2 has a high level.'
    The end values are those of the patterned steady state, found here by root
    finding with each cell receiving half of the other's Delta."""
    def step(x: float) -> float:
        return f(g(x) / 2.0)

    same = brentq(lambda x: step(x) - x, 0.0, 1.0, xtol=1e-15)
    low = brentq(lambda x: step(step(x)) - x, 1e-6, 0.5 * same, xtol=1e-15)
    high = step(low)
    assert analytic.lateral_inhibition_two_cell_states(contacts=2) == pytest.approx((low, high), rel=1e-9)

    r = simulate("PM-311", path(2), contacts=2, initial=[1.0, 0.99, 1.0, 0.99], max_time=25.0)
    notch, delta = r.node["notch"], r.node["delta"]
    # the figure's axes end at t = 25, by which time the curves are flat
    assert notch == pytest.approx([low, high], abs=2e-4)
    assert delta == pytest.approx([g(low), g(high)], abs=2e-4)
    assert notch[0] < 0.01 and notch[1] > 0.95 and delta[0] > 0.99 and delta[1] < 0.02
    # similar until they come near the homogeneous level (here: within 0.03 of it), then apart:
    # up to that moment the two cells never differ by more than they did at the start
    spread, mean = r.series["notch_range"], r.series["mean_notch"]
    near = int(np.argmax(np.abs(mean - same) < 0.03))
    assert 0.0 < r.t[near] < 5.0
    assert np.all(spread[: near + 1] <= 0.01 + 1e-12)
    assert spread[-1] > 0.95


def test_line_of_70_cells_has_no_adjacent_low_notch_cells() -> None:
    """Fig. 4 and the text on a line of cells: 70 cells, zero Delta beyond the
    ends, nearly equal starts.  'In all the one-dimensional simulations we have
    carried out, we have never seen two neighbouring cells with low levels of
    Notch activity', while two adjacent cells with high Notch do occur as
    defects in the alternating pattern.  Ten random starts."""
    defects = 0
    for seed in range(10):
        r = simulate("PM-311", path(70), contacts=2, max_time=60.0, seed=seed)
        assert r.scalars["late_change"] < 1e-6, "the pattern has settled"
        low = r.node["low_notch"]
        assert r.scalars["final_adjacent_low_notch_pairs"] == 0
        assert not np.any((low[:-1] == 1) & (low[1:] == 1))
        notch = r.node["notch"]
        # two levels only: every cell is clearly low or clearly high
        assert np.all((notch < 0.05) | (notch > 0.9))
        pairs_high = int(np.sum((low[:-1] == 0) & (low[1:] == 0)))
        defects += pairs_high
        # never three high cells in a row: every high cell touches a low one
        assert not np.any((low[:-2] == 0) & (low[1:-1] == 0) & (low[2:] == 0))
        assert 23 <= int(low.sum()) <= 35
    assert defects > 0


def test_hexagonal_array_forms_the_period_three_pattern() -> None:
    """Text and Fig. 5(a): 'On a 6 × 6 array [of hexagonal cells with periodic
    boundary conditions] ... it is the period 3 pattern, illustrated in
    Fig. 5(a), that emerges when the parameters are given by (5) and the levels
    of Notch and Delta activity are all close to one initially', with two
    secondary-fate (high Notch) cells for every primary-fate (low Notch) cell.
    Five random starts."""
    graph = hexagonal(6, 6)
    adjacency = graph.to_scipy().toarray()
    for seed in range(5):
        r = simulate("PM-311", graph, max_time=100.0, seed=seed)
        low = r.node["low_notch"]
        assert int(low.sum()) == 12 and r.scalars["low_notch_share"] == pytest.approx(1 / 3)
        assert r.scalars["final_adjacent_low_notch_pairs"] == 0
        # every low cell is surrounded by six high cells; every high cell touches three low ones
        assert np.all((adjacency @ low)[low == 1] == 0)
        assert np.all((adjacency @ low)[low == 0] == 3)
        # the low cells are those with one value of (l + j) mod 3
        phase = np.array([(cell_l + cell_j) % 3 for cell_l in range(6) for cell_j in range(6)])
        assert len(set(phase[low == 1])) == 1
        assert r.scalars["late_change"] < 1e-6
