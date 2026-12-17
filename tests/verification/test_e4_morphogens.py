"""Verification of the two morphogens that react in cells and diffuse between
them (PM-032) against Turing, 'The chemical basis of morphogenesis', Phil.
Trans. R. Soc. Lond. B 237, 37-72 (1952).

Section, equation, table and page numbers are the source's.  Where a printed
number is not reproduced the test says so and asserts what the equations give;
docs/REGISTRY_ISSUES.md 22.C lists those cases.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import unde.analytic as closed
from unde import simulate
from unde.substrates import lattice, ring
from unde.substrates.static import StaticGraph

MODEL = "PM-032"

# Table 1 (p. 62), cells 0 to 19
FINAL_X = [0.741, 0.761, 0.954, 1.711, 1.707, 0.875, 0.700, 0.699, 0.885, 1.704,
           1.708, 0.944, 0.766, 0.744, 0.756, 0.935, 1.711, 1.706, 0.927, 0.746]
FINAL_Y = [1.463, 1.469, 1.255, 0.000, 0.000, 1.385, 1.622, 1.615, 1.382, 0.000,
           0.000, 1.273, 1.451, 1.442, 1.478, 1.308, 0.000, 0.000, 1.309, 1.487]
FOUR_X = [1.747, 1.685, 1.445, 0.445, 1.685, 1.747, 1.685, 0.445, 0.445, 1.685] * 2
FOUR_Y = [0.000, 0.000, 2.500, 2.500, 0.000] * 4
# Table 2 (p. 65)
TABLE2_X = [7.5, 3.5, 2.5, 2.5, 3.5, 7.5]
TABLE2_Y = [0.0, 8.0, 8.0, 8.0, 8.0, 0.0]
SECOND: dict[str, Any] = {"reactions": "example-2", "mu": 0.25, "nu": 0.0625}


def _lobes(y: np.ndarray) -> int:
    """Groups of neighbouring cells that hold some Y, on a ring."""
    empty = (y <= 0).astype(int)
    return int(np.count_nonzero(empty - np.roll(empty, 1) == 1))


# ------------------------------------------------------------ closed forms
def test_two_cells_of_section_4_drift_apart_exponentially() -> None:
    """Sec. 4: with X = 1 +- 3 xi and Y = 1 +- xi in the two cells, the four
    concentrations keep that form and xi increases at the rate 2 xi."""
    two, xi = StaticGraph.from_edges(2, [0], [1]), 0.02
    sec4: dict[str, Any] = {"reactions": "linear", "a": 5.0, "b": -6.0, "c": 6.0, "d": -7.0,
                            "mu": 0.5, "nu": 4.5}
    run = simulate(MODEL, two, max_time=1.0, initial=[1 + 3 * xi, 1 - 3 * xi, 1 + xi, 1 - xi], **sec4)
    grown = xi * math.exp(2.0)
    assert run.node["X"] == pytest.approx([1 + 3 * grown, 1 - 3 * grown], abs=1e-9)
    assert run.node["Y"] == pytest.approx([1 + grown, 1 - grown], abs=1e-9)
    # the rates the source quotes for xi = 0.02: production 0.18 and 0.22, flow 0.06 and 0.18
    f, g = closed.turing_reaction_rates("linear", 1.06, 1.02, a=5.0, b=-6.0, c=6.0, d=-7.0)
    assert (f, g) == pytest.approx((0.18, 0.22), abs=1e-12)
    assert (0.5 * 0.12, 4.5 * 0.04) == pytest.approx((0.06, 0.18))


def test_values_printed_on_page_64() -> None:
    """The marginal reaction rates of the first example at gamma = 0 and the
    quantities derived from them."""
    assert closed.turing_homogeneous_state("example-1") == pytest.approx((1.0, 1.0), abs=1e-14)
    a, b, c, d = closed.turing_marginal_rates("example-1")
    assert (a, b, c, d) == pytest.approx((-2.0, -1.5625, 2.0, 1.5), abs=1e-13)
    mu, nu = 0.5, 0.25
    assert (d - a) / math.sqrt(-b * c) == pytest.approx(1.980, abs=5e-4)
    assert (mu + nu) / math.sqrt(mu * nu) == pytest.approx(2.121, abs=5e-4)
    instability, u, _ = closed.turing_chemical_wave(a, b, c, d, mu, nu)
    assert instability == pytest.approx(0.0, abs=1e-12)  # 'I = 0'
    # on a ring of N cells U = 4 sin^2(pi s / N): U = 1 at s = N / 6, 's = 3.333' for N = 20
    assert u == pytest.approx(1.0, abs=1e-12)
    assert 20 * math.asin(0.5 * math.sqrt(u)) / math.pi == pytest.approx(3.333, abs=5e-4)
    assert closed.turing_case(a, b, c, d, mu, nu)[0] == "d"
    rates = closed.turing_ring_rates(a, b, c, d, mu, nu, 20)
    assert rates[0] == pytest.approx(-0.25 + 0.25j, abs=1e-12)  # 'p0 = -0.25 +- 0.25i'
    # printed: p2 = -0.0648, p3 = -0.0034, p4 = -0.0118.  Eq. 6.8 gives -0.0663, -0.0035, -0.0120:
    # the printed values agree to 0.0015, not to the four places printed
    assert rates[[2, 3, 4]].real == pytest.approx([-0.0648, -0.0034, -0.0118], abs=1.6e-3)
    assert rates[[2, 3, 4]].real == pytest.approx([-0.0663, -0.0035, -0.0120], abs=5e-5)
    for s in (2, 3, 4):  # the quadratic of Eq. 6.8 solved again, with its coefficients written out
        e = 4 * math.sin(math.pi * s / 20) ** 2
        again = np.roots([1.0, (2 + mu * e) + (-1.5 + nu * e), (2 + mu * e) * (-1.5 + nu * e) + 3.125])
        assert rates[s].real == pytest.approx(again.real.max(), abs=1e-12)
    assert np.all(rates[[2, 3, 4]].imag == 0)
    assert int(np.argmax(rates.real[:11])) == 3  # 'a three-lobed pattern as the commonest'
    assert int(np.argsort(rates.real[:11])[-2]) == 4  # 'the four-lobed pattern is the closest competitor'
    assert (rates[3] - rates[4]).real == pytest.approx(0.0084, abs=2e-4)  # 'p3 - p4 = 0.0084'


@pytest.mark.parametrize("instability", [0.0, 0.3, -0.2])
def test_equation_8_3_and_figure_1(instability: float) -> None:
    """Case (d) of Sec. 8: a = I - 2, b = 2.5, c = -1.25, d = I + 1.5, mu' = 1,
    nu' = 1/2 turn Eq. 6.8 into (p - I)^2 + (1/2 + 3U/2)(p - I) + (U - 1/2)^2 / 2 = 0."""
    u = np.linspace(0.0, 1.2, 25)
    roots = closed.turing_growth_rates(instability - 2, 2.5, -1.25, instability + 1.5, 1.0, 0.5, u)
    q = roots - instability
    residual = q * q + (0.5 + 1.5 * u[:, None]) * q + 0.5 * (u[:, None] - 0.5) ** 2
    assert np.abs(residual).max() < 1e-13
    # 'a solution p = I if U = 1/2', and no faster growth at any other U
    best = closed.turing_growth_rates(instability - 2, 2.5, -1.25, instability + 1.5, 1.0, 0.5, 0.5)
    assert best[0] == pytest.approx(instability, abs=1e-12)
    assert roots[:, 0].real.max() <= instability + 1e-12
    wave = closed.turing_chemical_wave(instability - 2, 2.5, -1.25, instability + 1.5, 1.0, 0.5)
    assert wave == pytest.approx((instability, 0.5, 2 * math.pi / math.sqrt(0.5)), abs=1e-12)
    # caption of Fig. 1: the frequency of oscillation is 'zero for U > 0.071'
    edge = closed.turing_growth_rates(instability - 2, 2.5, -1.25, instability + 1.5, 1.0, 0.5,
                                      [0.0705, 0.0715])
    assert edge[0, 0].imag != 0 and edge[1, 0].imag == 0


def test_case_agrees_with_the_conditions_printed_in_section_9() -> None:
    """The case found from Eq. 9.2 itself against the inequalities of Sec. 9
    ((a), (b), Eqs. 9.4a and 9.4b), for random rates and two diffusing
    morphogens, and against a direct search for the fastest-growing wave."""
    rng = np.random.default_rng(1952)
    grid = np.concatenate([[0.0], np.geomspace(1e-4, 1e4, 4001)])
    seen: dict[str, int] = {}
    for _ in range(400):
        a, b, c, d = rng.uniform(-3, 3, 4)
        nu = rng.uniform(0.05, 1.0)
        mu = nu + rng.uniform(0.05, 2.0)
        case, rate = closed.turing_case(a, b, c, d, mu, nu)
        brute = closed.turing_growth_rates(a, b, c, d, mu, nu, grid)[:, 0].real
        assert rate == pytest.approx(brute.max(), abs=2e-3 * (1 + abs(rate)))
        if b * c >= 0:
            printed, unstable = "a", b * c > a * d or a + d > 0
        else:
            ratio, low, high = (d - a) / math.sqrt(-b * c), 4 * math.sqrt(mu * nu) / (mu + nu), \
                (mu + nu) / math.sqrt(mu * nu)
            if min(abs(ratio - low), abs(ratio - high), abs(ratio + 2)) < 1e-6:
                continue
            if ratio > high or ratio < -2:
                printed, unstable = "a", b * c > a * d or a + d > 0
            elif ratio < low:
                printed, unstable = "b", a + d > 0
            else:
                printed = "d"
                unstable = (d * math.sqrt(mu / nu) - a * math.sqrt(nu / mu)) / math.sqrt(-b * c) > 2
        assert case == printed
        if abs(rate) > 1e-9:
            assert (rate > 0) == unstable
        seen[case] = seen.get(case, 0) + 1
    assert set(seen) == {"a", "b", "d"} and min(seen.values()) >= 10
    # one morphogen that stays in its cell: case (c), with the example of Sec. 8 (nu = 0, mu = 1,
    # d = I, a = I - 1, b = -c = 1).  It is unstable for I > 0; the condition printed in Sec. 9,
    # a + d > 0, would need I > 1/2
    assert closed.turing_case(0.3 - 1, 1.0, -1.0, 0.3, 1.0, 0.0) == ("c", pytest.approx(0.3))
    n, s = 40, np.arange(40)
    printed_root = 0.3 - 0.5 - 2 * np.sin(np.pi * s / n) ** 2 + np.sqrt(
        ((2 * np.sin(np.pi * s / n) ** 2 + 0.5) ** 2 - 1).astype(complex))
    assert closed.turing_ring_rates(0.3 - 1, 1.0, -1.0, 0.3, 1.0, 0.0, n) == pytest.approx(printed_root)
    assert int(np.argmax(printed_root.real)) == n // 2 and printed_root.real.max() > 0


def test_second_example_conditions_of_page_65() -> None:
    """hk = 16, k = 16 - beta; case (d) 'if and only if 4/k + k/4 < 2.75'.  The
    instability condition printed, 8/k + k/8 > sqrt(3) + 1/2 ('k does not lie
    between 4.98 and 12.8'), is not what Eq. 9.4b gives for the printed f and
    g: that is 8/k + k/8 > 5/2, instability for k below 4 only."""
    mu, nu = 0.25, 0.0625
    for k in (1.0, 1.7, 1.75, 3.0, 3.99, 4.01, 4.5, 4.98, 6.0, 9.2, 9.3, 12.0, 12.8, 14.0):
        beta = 16.0 - k
        assert closed.turing_homogeneous_state("example-2", beta=beta) == pytest.approx((16 / k, k))
        f, g = closed.turing_reaction_rates("example-2", 16 / k, k, beta=beta)
        assert abs(f) < 1e-14 and abs(g) < 1e-14
        a, b, c, d = closed.turing_marginal_rates("example-2", beta=beta)
        assert (a, b, c, d) == pytest.approx((-k / 16, -1 / k, k / 16, (16 / k - 1) / 16))
        assert (d - a) / math.sqrt(-b * c) == pytest.approx(4 / k + k / 4 - 0.25)
        case, rate = closed.turing_case(a, b, c, d, mu, nu)
        assert (case == "d") == (4 / k + k / 4 < 2.75)
        assert (rate > 0) == (k < 4)
        if case == "d":
            assert (rate > 0) == (8 / k + k / 8 > 2.5)
    # the ends of case (d): the roots of k^2 - 11 k + 16 = 0 are 1.725 and 9.275 (printed: 9.257)
    assert ((11 - math.sqrt(57)) / 2, (11 + math.sqrt(57)) / 2) == pytest.approx((1.725, 9.275), abs=5e-4)
    # at k = 4 (beta = 12, Table 2) the uniform state is exactly at the edge, with a wave-length
    # of 2 pi cells in continuous tissue and of exactly 6 cells on a ring (4 sin^2(pi / 6) = 1)
    a, b, c, d = closed.turing_marginal_rates("example-2", beta=12.0)
    assert closed.turing_chemical_wave(a, b, c, d, mu, nu) == pytest.approx((0.0, 1.0, 2 * math.pi), abs=1e-12)
    rates = closed.turing_ring_rates(a, b, c, d, mu, nu, 6).real
    assert rates[1] == pytest.approx(0.0, abs=1e-14) and int(np.argmax(rates)) in (1, 5)


# ---------------------------------------------- the equations, independently
def _independent(reactions: str, graph: StaticGraph, y0: np.ndarray, t: float, mu: float, nu: float,
                 **rates: float) -> np.ndarray:
    """Eq. 6.1 written out again with a dense matrix, for a state that stays positive."""
    n = graph.n_nodes
    adjacency = graph.to_scipy().toarray()
    laplace = adjacency - np.diag(adjacency.sum(axis=1))

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        x, v = y[:n], y[n:]
        if reactions == "example-1":
            f = (-7 * x**2 - 50 * x * v + 57 + 55 * rates["gamma"]) / 32
            g = (7 * x**2 + 50 * x * v - 2 * v - 55 - 55 * rates["gamma"]) / 32
        else:
            f, g = (16 - x * v) / 16, (x * v - v - rates["beta"]) / 16
        return np.concatenate([f + mu * laplace @ x, g + nu * laplace @ v])

    sol = solve_ivp(rhs, (0.0, t), y0, method="Radau", rtol=1e-11, atol=1e-13)
    assert sol.success and sol.y.min() > 0
    return np.asarray(sol.y[:, -1])


@pytest.mark.parametrize(("reactions", "extra", "level"), [
    ("example-1", {"gamma": -0.1, "gamma_rate": 0.0}, 1.0),
    ("example-2", {"beta": 12.4, "mu": 0.25, "nu": 0.0625}, 3.8),
], ids=["example-1", "example-2"])
def test_against_an_independent_integration_on_a_grid_of_cells(reactions: str, extra: dict[str, float],
                                                               level: float) -> None:
    grid = lattice([3, 4], periodic=False)
    rng = np.random.default_rng(7)
    y0 = level + 0.2 * rng.uniform(-1, 1, 24)
    run = simulate(MODEL, grid, max_time=6.0, initial=list(y0), reactions=reactions, **extra)
    rates = {key: extra[key] for key in ("gamma", "beta") if key in extra}
    want = _independent(reactions, grid, y0, 6.0, float(extra.get("mu", 0.5)), float(extra.get("nu", 0.25)),
                        **rates)
    got = np.concatenate([run.node["X"], run.node["Y"]])
    assert np.abs(want - y0).max() > 0.05  # the state has moved
    assert got == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize(("lobes", "instability", "reactions"), [
    (3, 0.0, "example-1"), (3, 0.1, "linear"), (4, 0.1, "linear"), (7, 0.05, "linear"), (0, -0.1, "linear"),
])
def test_one_wave_on_the_ring_grows_at_the_rate_of_eq_6_8(lobes: int, instability: float,
                                                          reactions: str) -> None:
    """A departure of the form of Eq. 6.3 with a single s, with X and Y in the
    ratio of Eq. 6.10 for the root p_s, changes by the factor exp(p_s t)."""
    n, mu, nu = 20, 0.5, 0.25
    t = 40.0 if lobes else 6.0  # the uniform departure dies out fast, while oscillating
    a, b, c, d = -2.0 + instability, -1.5625, 2.0, 1.5 + instability
    eigenvalue = 4 * math.sin(math.pi * lobes / n) ** 2
    p = closed.turing_growth_rates(a, b, c, d, mu, nu, eigenvalue)
    if lobes == 0:  # complex pair: follow the real solution through its oscillation
        amplitude, wave = 1e-6, np.ones(n)
        want_x = amplitude * (np.exp(p[0] * t) * 1).real
        y_ratio = (p[0] - a + mu * eigenvalue) / b
        x0, y0 = 1 + amplitude * wave, 1 + amplitude * y_ratio.real * wave
        want_y = amplitude * (np.exp(p[0] * t) * y_ratio).real
    else:
        assert p[0].imag == 0
        amplitude, wave = 1e-6, np.cos(2 * math.pi * lobes * np.arange(n) / n)
        y_ratio = (p[0].real - a + mu * eigenvalue) / b
        x0, y0 = 1 + amplitude * wave, 1 + amplitude * y_ratio * wave
        want_x = amplitude * math.exp(p[0].real * t)
        want_y = want_x * y_ratio
    extra: dict[str, Any] = ({"gamma_rate": 0.0} if reactions == "example-1"
                             else {"reactions": "linear", "a": a, "d": d})
    run = simulate(MODEL, ring(n), max_time=t, initial=[*x0, *y0], **extra)
    # the solver's absolute tolerance is 1e-13; the nonlinear example adds terms of the order
    # of the amplitude squared
    tolerance = 5e-14 if reactions == "linear" else 1e-11
    assert abs(want_x) > 1e-10
    assert run.node["X"] - 1 == pytest.approx(want_x * wave, rel=0, abs=tolerance)
    assert run.node["Y"] - 1 == pytest.approx(want_y * wave, rel=0, abs=tolerance)


# ------------------------------------------------- the equilibria of Sec. 10
def test_table_2_is_an_equilibrium_of_the_second_example() -> None:
    """Table 2: 'a ring of six cells with beta = 12 there is a stable equilibrium'."""
    start = TABLE2_X + TABLE2_Y
    still = simulate(MODEL, ring(6), max_time=500.0, initial=start, beta=12.0, **SECOND)
    assert np.all(still.series["max_rate"] == 0.0)  # every rate is exactly zero in the table's state
    assert list(still.node["X"]) == TABLE2_X and list(still.node["Y"]) == TABLE2_Y
    # the balance cell by cell, by hand: X in cell 1 loses (16 - 28)/16 and gains (7.5 - 7 + 2.5)/4;
    # Y in cell 0 would lose 12/16 and gains only 8/16, so it stays at zero
    assert (16 - 3.5 * 8) / 16 + 0.25 * (7.5 - 2 * 3.5 + 2.5) == 0
    assert (0 * 7.5 - 0 - 12) / 16 + 0.0625 * (8 + 0 - 0) < 0
    # stable: displaced, it comes back
    rng = np.random.default_rng(3)
    pushed = np.maximum(np.array(start) + 0.05 * rng.uniform(-1, 1, 12), 0.0)
    back = simulate(MODEL, ring(6), max_time=2000.0, initial=list(pushed), beta=12.0, **SECOND)
    assert back.node["X"] == pytest.approx(TABLE2_X, abs=1e-8)
    assert back.node["Y"] == pytest.approx(TABLE2_Y, abs=1e-8)


def test_three_lobed_final_pattern_of_table_1() -> None:
    """Table 1, 'final pattern' of the first specimen, at gamma = 0.  Started
    from the printed values the equations settle on an equilibrium with the
    same six empty cells that differs from the print by at most 0.044: the
    printed pattern was recorded with the molecular noise still acting (only
    for the four-lobed one were 'the disturbances ... removed for some time
    before recording')."""
    run = simulate(MODEL, ring(20), max_time=2000.0, initial=FINAL_X + FINAL_Y, gamma_rate=0.0)
    x, y = run.node["X"], run.node["Y"]
    assert run.scalars["final_max_rate"] < 1e-8
    assert np.flatnonzero(y == 0).tolist() == np.flatnonzero(np.array(FINAL_Y) == 0).tolist()
    assert _lobes(y) == 3
    difference = np.abs(np.concatenate([x, y]) - np.array(FINAL_X + FINAL_Y))
    assert 0.040 < difference.max() < 0.045 and difference.mean() < 0.012
    # the equilibrium itself is regular: lobes of 5, 4 and 5 cells, the mirror image of itself
    # about the middle of the lobe of 4 (between cells 6 and 7)
    mirror = (13 - np.arange(20)) % 20
    assert y == pytest.approx(y[mirror], abs=1e-7) and x == pytest.approx(x[mirror], abs=1e-7)
    assert y.max() == pytest.approx(1.6061, abs=1e-4)
    # reactions and diffusion conserve X + Y except for the supply 1/16 and the loss Y/16: mean Y is 1
    assert y.mean() == pytest.approx(1.0, abs=1e-9) and np.mean(FINAL_Y) == pytest.approx(1.0, abs=0.01)


def test_four_lobed_equilibrium_of_table_1() -> None:
    """Table 1, last two columns.  The Y column is reproduced exactly; the X
    column is not (and the printed X values do not balance the printed
    equations).  The equilibrium can be written down by hand: with Y = 0, 0,
    5/2, 5/2, 0 repeated, X in the cells with Y solves 7X^2 + 125X - 80 = 0,
    X in the empty cells next to them is 23/16 more, and X in the middle empty
    cell 1/16 more again."""
    run = simulate(MODEL, ring(20), max_time=2000.0, initial=FOUR_X + FOUR_Y, gamma_rate=0.0)
    x, y = run.node["X"], run.node["Y"]
    assert run.scalars["final_max_rate"] < 1e-8 and _lobes(y) == 4
    assert y == pytest.approx(FOUR_Y, abs=1e-9)
    low = (-125 + math.sqrt(125**2 + 4 * 7 * 80)) / 14
    assert x == pytest.approx([low + 24 / 16, low + 23 / 16, low, low, low + 23 / 16] * 4, abs=1e-9)
    assert (low + 24 / 16, low + 23 / 16, low) == pytest.approx((2.119, 2.056, 0.619), abs=5e-4)
    # the printed X column (1.747, 1.685, 0.445) is a different set of numbers
    assert np.abs(x - np.array(FOUR_X)).max() > 0.3


# ----------------------------------------------------- patterns from near-uniformity
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_default_run_breaks_the_uniform_ring_into_lobes(seed: int) -> None:
    """The source's 'quick cooking' without its noise: gamma rises from -1/4 to
    1/16, falls to 0 and stays.  The ring of 20 cells ends in a stationary
    pattern of three or four lobes of cells rich in Y, separated by cells
    without Y, although the uniform state is stable again at gamma = 0."""
    run = simulate(MODEL, ring(20), max_time=800.0, seed=seed)  # recorded every 4 time units
    assert run.stop_reason == "time-limit"
    gamma, time = run.series["gamma"], run.t
    assert gamma[0] == -0.25 and gamma[-1] == 0.0
    assert time[10] == 40.0 and gamma[10] == gamma.max() == 0.0625
    assert time[12] == 48.0 and gamma[11] == 0.03125 and np.all(gamma[12:] == 0.0)
    y = run.node["Y"]
    assert _lobes(y) in (3, 4) and run.scalars["final_empty_cells"] >= 4
    assert run.scalars["final_max_rate"] < 1e-7
    assert y.mean() == pytest.approx(1.0, abs=1e-8)
    assert run.series["spread_Y"][0] < 0.11 and run.scalars["final_spread_Y"] > 1.4


def test_uniform_state_of_the_second_example_is_stable_above_k_4() -> None:
    """beta = 11.5 (k = 4.5): the source's printed range calls this unstable,
    its Eq. 9.4b and the simulation say stable.  beta = 12.2 (k = 3.8): unstable."""
    calm = simulate(MODEL, ring(24), max_time=1500.0, seed=3, disturbance=0.01, beta=11.5, **SECOND)
    assert calm.scalars["final_spread_Y"] < 1e-9 and calm.scalars["largest_spread_Y"] < 0.03
    assert calm.node["Y"] == pytest.approx(np.full(24, 4.5), abs=1e-9)
    wavy = simulate(MODEL, ring(24), max_time=3000.0, seed=3, disturbance=0.01, beta=12.2, **SECOND)
    assert wavy.scalars["final_spread_Y"] > 5 and wavy.scalars["final_empty_cells"] >= 4
    assert _lobes(wavy.node["Y"]) == 4  # 24 cells, wave-length 6.3 cells


def test_fastest_wave_of_the_linear_theory_appears_first() -> None:
    """From a tiny random displacement the number of lobes that grows out first
    on a ring is the s with the largest root of Eq. 6.8."""
    n, beta = 40, 12.5
    a, b, c, d = closed.turing_marginal_rates("example-2", beta=beta)
    rates = closed.turing_ring_rates(a, b, c, d, 0.25, 0.0625, n).real
    best = int(np.argmax(rates[: n // 2 + 1]))
    run = simulate(MODEL, ring(n), max_time=450.0, seed=11, disturbance=1e-9, beta=beta, **SECOND)
    y = run.node["Y"] - (16.0 - beta)
    assert 1e-7 < np.abs(y).max() < 1e-2  # grown, and still in the linear range
    spectrum = np.abs(np.fft.rfft(y))
    assert int(np.argmax(spectrum)) == best
    assert best in (6, 7) and n / closed.turing_chemical_wave(a, b, c, d, 0.25, 0.0625)[2] == pytest.approx(
        best, abs=0.8)
