"""Verification of PM-091 Elliott-Golub-Jackson (engine E11, cross-holdings).

Source: Elliott, Golub & Jackson, "Financial Networks and Contagion",
American Economic Review 104(10), 3115-3153 (2014), and its online appendix.

Edge u -> v of weight w: v holds the share w of u.  The model is
deterministic once the starting organisation is chosen; exact comparisons use
floating-point tolerances.  The one statistical test says how its bounds were
set.
"""

from __future__ import annotations

import itertools

import numpy as np

from unde import analytic, simulate
from unde.run.results import RunResult
from unde.substrates.generators import directed_random
from unde.substrates.static import StaticGraph

TOL = 1e-9


def _graph(c: np.ndarray) -> StaticGraph:
    """Network of a cross-holdings matrix: C[i, j] > 0 is the edge j -> i."""
    i, j = np.nonzero(c)
    return StaticGraph.from_edges(c.shape[0], j, i, c[i, j], directed=True)


def _run(c: np.ndarray, p: np.ndarray, vbar: np.ndarray, beta: np.ndarray) -> RunResult:
    """The general model: given asset values, thresholds and failure costs, no shock."""
    return simulate("PM-091", _graph(c), holdings="edge-weights", asset_value=p, shock=0.0,
                    threshold_rule="amount", threshold=vbar, failure_cost_rule="amount",
                    failure_cost=beta, initial=[0])


def _dependency(c: np.ndarray) -> np.ndarray:
    """A = C^ (I - C)^-1 written out with dense matrices (Eq. 3)."""
    return np.asarray(np.diag(1.0 - c.sum(axis=0)) @ np.linalg.inv(np.eye(len(c)) - c))


def test_dependency_matrices_of_the_two_examples() -> None:
    """Sec. I.G: two organisations holding half of each other have
    A = [[2/3, 1/3], [1/3, 2/3]].  Online appendix Sec. 1: a three-organisation
    matrix C with A printed to two decimals.  The engine's values for unit
    assets are the row sums of A; A itself is read off by pricing one asset
    at a time."""
    c2 = np.array([[0.0, 0.5], [0.5, 0.0]])
    c3 = np.array([[0.0, 0.75, 0.75], [0.85, 0.0, 0.10], [0.10, 0.0, 0.0]])
    printed3 = np.array([[0.18, 0.13, 0.15], [0.77, 0.83, 0.66], [0.05, 0.04, 0.19]])
    for c, printed, tol in ((c2, np.array([[2, 1], [1, 2]]) / 3.0, 1e-12), (c3, printed3, 0.005)):
        n = len(c)
        got = np.empty((n, n))
        for j in range(n):
            unit = np.zeros(n)
            unit[j] = 1.0
            # thresholds of 0 and no cost: nobody fails, the values are column j of A
            got[:, j] = _run(c, unit, np.zeros(n), np.zeros(n)).node["value"]
        assert np.abs(got - printed).max() <= tol + 1e-12
        np.testing.assert_allclose(got.sum(axis=0), 1.0, atol=1e-12)  # A is column-stochastic
        np.testing.assert_allclose(analytic.cross_holdings_dependency(_graph(c)), got, atol=1e-12)


def test_failure_frontiers_of_figure_1() -> None:
    """Sec. II.B, 'Example continued': with the two-organisation matrix,
    thresholds of 50 and failure costs of 50, organisation i fails on its own
    when 2/3 p_i + 1/3 p_j < 50, and fails once j has failed when
    2/3 p_i + 1/3 (p_j - 50) < 50.  The best-case outcome over a grid of
    prices is compared with these inequalities."""
    c = np.array([[0.0, 0.5], [0.5, 0.0]])
    fifty = np.full(2, 50.0)
    seen = set()
    for p1, p2 in itertools.product(np.arange(2.5, 120.0, 5.0), repeat=2):
        p = np.array([p1, p2])
        alone = np.array([2 * p[i] / 3 + p[1 - i] / 3 < 50 for i in (0, 1)])
        after = np.array([2 * p[i] / 3 + (p[1 - i] - 50) / 3 < 50 for i in (0, 1)])
        expected = alone.copy()
        for i in (0, 1):
            if alone[1 - i] and after[i]:
                expected[i] = True
        r = _run(c, p, fifty, fifty)
        assert np.array_equal(r.node["final_state"] == 1, expected), (p1, p2)
        cascade = bool(expected.all() and not alone.all())
        assert r.scalars["n_rounds"] == (2 if cascade else int(expected.any()))
        seen.add((int(expected.sum()), cascade))
    # the grid covers no failure, one failure, both at once and a cascade (Fig. 1, panel D)
    assert seen == {(0, False), (1, False), (2, False), (2, True)}


#: Sec. V: consolidated foreign claims, December 2011 (row holds the debt of column);
#: France, Germany, Greece, Italy, Portugal, Spain
_CLAIMS = np.array([
    [0, 198304, 39458, 329550, 21817, 115162],
    [174862, 0, 32977, 133954, 30208, 146096],
    [1960, 2663, 0, 444, 51, 292],
    [40311, 227813, 2302, 0, 3188, 26939],
    [6679, 2271, 8077, 2108, 0, 21620],
    [27015, 54178, 1001, 29938, 78005, 0]], dtype=float)
_A_PRINTED = np.array([
    [0.71, 0.13, 0.13, 0.17, 0.07, 0.11],
    [0.18, 0.72, 0.12, 0.11, 0.09, 0.14],
    [0.00, 0.00, 0.67, 0.00, 0.00, 0.00],
    [0.07, 0.12, 0.03, 0.70, 0.03, 0.05],
    [0.01, 0.00, 0.02, 0.00, 0.67, 0.02],
    [0.03, 0.03, 0.02, 0.02, 0.14, 0.68]])


def test_european_dependency_matrix() -> None:
    """Sec. V: with one third of each country's debt held abroad, the claims
    matrix gives the dependency matrix A printed to two decimals.  33 of the 36
    entries agree after rounding; three (Germany-Germany, Germany-Greece,
    Italy-Italy) differ by one unit in the last place, so the bound is 0.011
    rather than the 0.005 of exact rounding.  The printed matrix's Greek column
    adds up to 0.99, so it cannot be exact to the last digit."""
    c = _CLAIMS / (3.0 * _CLAIMS.sum(axis=0))
    got = np.empty((6, 6))
    for j in range(6):
        unit = np.zeros(6)
        unit[j] = 1.0
        got[:, j] = _run(c, unit, np.zeros(6), np.zeros(6)).node["value"]
    diff = np.abs(got - _A_PRINTED)
    assert diff.max() <= 0.011
    assert np.count_nonzero(np.round(got, 2) == _A_PRINTED) == 33
    np.testing.assert_allclose(np.diag(got)[2], 2.0 / 3.0, atol=1e-3)  # Greece holds almost nothing


def test_best_case_equilibrium_by_enumeration() -> None:
    """Independent exact calculation: for small random systems every set Z of
    failed organisations is tried; Z is consistent when exactly the members of
    Z have A (p - beta 1_Z) below their thresholds (Eq. 5).  The engine must
    return the consistent set with the fewest failures, which is contained in
    every other consistent set (Sec. II.B, footnote 28), and its values."""
    rng = np.random.default_rng(91)
    multiple = 0
    cascades = 0
    for _ in range(60):
        n = int(rng.integers(3, 8))
        c = rng.uniform(0.0, 0.5, (n, n)) * (rng.random((n, n)) < 0.5)
        np.fill_diagonal(c, 0.0)
        c *= rng.uniform(0.2, 0.9) / np.maximum(c.sum(axis=0), 1e-9).max()
        a = _dependency(c)
        p = rng.uniform(0.5, 1.5, n)
        vbar = (a @ p) * rng.uniform(0.6, 1.1, n)
        beta = rng.uniform(0.0, 1.0, n)
        consistent = []
        for bits in itertools.product((False, True), repeat=n):
            z = np.array(bits)
            if np.array_equal(a @ (p - beta * z) < vbar, z):
                consistent.append(z)
        assert consistent  # Sec. I.F: a solution always exists
        best = min(consistent, key=lambda z: int(z.sum()))
        assert all(np.all(z[best]) for z in consistent)
        r = _run(c, p, vbar, beta)
        assert np.array_equal(r.node["final_state"] == 1, best)
        np.testing.assert_allclose(r.node["value"], a @ (p - beta * best), rtol=TOL, atol=TOL)
        np.testing.assert_allclose(r.scalars["total_value"], (p - beta * best).sum(), rtol=TOL)
        multiple += len(consistent) > 1
        cascades += r.scalars["n_rounds"] > 1
    assert multiple >= 5 and cascades >= 5  # the cases are not all trivial


def test_hand_worked_chain() -> None:
    """A chain worked by hand.  0 is held 40% by 1, 1 is held 50% by 2; assets
    10 each.  V = (10, 14, 17), v = (6, 7, 17).  Thresholds (7, 6.5, 16.5),
    costs (2, 4, 0).  Wave 1: only 0 fails (6 < 7).  Its cost 2 gives
    V = (8, 13.2, 16.6), v = (4.8, 6.6, 16.6).  Wave 2: nobody new (6.6 >= 6.5,
    16.6 >= 16.5).  With the threshold of 1 raised to 6.7, wave 2 takes 1, whose
    cost 4 gives V = (8, 9.2, 14.6), v = (4.8, 4.6, 14.6), and wave 3 takes 2."""
    c = np.zeros((3, 3))
    c[1, 0], c[2, 1] = 0.4, 0.5
    p = np.full(3, 10.0)
    beta = np.array([2.0, 4.0, 0.0])
    r = _run(c, p, np.array([7.0, 6.5, 16.5]), beta)
    np.testing.assert_allclose(r.node["initial_value"], [6.0, 7.0, 17.0], atol=1e-12)
    np.testing.assert_allclose(r.node["value"], [4.8, 6.6, 16.6], atol=1e-12)
    assert list(r.node["final_state"]) == [1, 0, 0] and r.scalars["n_rounds"] == 1
    r = _run(c, p, np.array([7.0, 6.7, 16.5]), beta)
    np.testing.assert_allclose(r.node["value"], [4.8, 4.6, 14.6], atol=1e-12)
    np.testing.assert_allclose(r.node["failure_round"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(r.series["failed"], [0, 1, 2, 3, 3])
    np.testing.assert_allclose(r.series["total value"], [30.0, 28.0, 24.0, 24.0, 24.0], atol=1e-12)
    assert r.scalars["failure_costs"] == 6.0 and r.stop_reason == "absorbed"


def test_first_failure_is_certain_up_to_half_integration() -> None:
    """Sec. III.B (text after Fig. 4): 'for c <= 0.5 the initial organization
    whose asset price is dropped to 0 always fails (in the range of theta >= 0.8
    considered in the simulations)'.  Checked with the paper's set-up at the
    least favourable corner, c = 0.5 and theta = 0.8, and at c = 0.1."""
    for c, d in itertools.product((0.1, 0.5), (1.0, 3.0, 8.0, 15.0)):
        for k in range(40):
            g = directed_random(100, d, seed=int(1000 * c + 10 * d) + k)
            r = simulate("PM-091", g, integration=c, threshold=0.8, seed=k)
            assert r.scalars["n_start_failed"] == 1


def test_figure_2_diversification_curve() -> None:
    """Fig. 2, panel A (n = 100, c = 0.5, theta = 0.93, random directed
    networks, one asset set to 0): the percentage of organisations failing is
    'less than 20' for expected degree 1.5 or below, large in the middle range
    (the plotted curve peaks at about 72% near degree 2.7 to 3) and has died
    out by degree 10 (plotted at about 0).

    200 networks per degree.  The failed share of one run is between 0.01 and
    1, so the standard error of a mean is at most 0.5 / sqrt(200) = 3.5
    points; values measured when the test was written were 6.9, 71.8 and 1.0
    (300 networks).  The bounds leave at least 3 standard errors: below 20 at
    degree 1, between 58 and 86 at degree 3 (72 +/- 14, the reading of the
    curve being good to a few points), below 5 at degree 10.33."""
    def mean_failed(d: float) -> float:
        runs = [simulate("PM-091", directed_random(100, d, seed=7000 + k), seed=k).scalars["failed_fraction"]
                for k in range(200)]
        return 100.0 * float(np.mean(runs))

    assert mean_failed(1.0) < 20.0
    assert 58.0 < mean_failed(3.0) < 86.0
    assert mean_failed(10.33) < 5.0
