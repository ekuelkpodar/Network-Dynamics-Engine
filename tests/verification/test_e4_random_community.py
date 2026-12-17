"""The random community (PM-161) against its source: R. M. May, 'Will a large
complex system be stable?', Nature 238, 413-414 (1972).

The engine integrates dx/dt = (B - I) x (Eqs. 1-2) for a matrix B it draws.
Two kinds of check.  Exact ones: the run against the matrix exponential of the
matrix it reports to have drawn, computed here with SciPy; the closed form for
two species; the decay without links.  And the source's result: the change
from stable to unstable at alpha = (n C)^(-1/2) (Eqs. 5-6) and the equivalence
alpha_1^2 C_1 = alpha_2^2 C_2 (Eq. 7), with the eigenvalues computed here from
the reported matrix, on directed random networks (every possible link present
with probability C, the source's ensemble).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.linalg import eigvals, expm

from unde import analytic, simulate
from unde.engines.e4_foodwebs import DIVERGED
from unde.models import get
from unde.substrates import StaticGraph, directed_random, ring


def _matrix(run: Any, n: int) -> np.ndarray:
    """A = B - I from the interactions a run lists."""
    a = -np.eye(n)
    a[run.events["affected"], run.events["source"]] = run.events["strength"]
    return a


def _leading(run: Any, n: int) -> float:
    return float(eigvals(_matrix(run, n)).real.max())


def _community(n: int, connectance: float, seed: int) -> StaticGraph:
    """Every one of the n (n - 1) possible effects present with probability C."""
    return directed_random(n, connectance * (n - 1), seed=seed)


def test_run_is_the_matrix_exponential_of_the_drawn_matrix() -> None:
    n = 30
    graph = _community(n, 0.2, 5)
    x0 = np.random.default_rng(1).normal(size=n)
    for strength, horizon in ((0.3, 4.0), (0.3, 60.0), (0.9, 12.0)):
        run = simulate("PM-161", graph, initial=list(x0), max_time=horizon, seed=8, strength=strength)
        assert run.stop_reason == "time-limit"
        a = _matrix(run, n)
        # the listed interactions are the links of the network, k -> j as b_jk
        links = graph.to_scipy().toarray()
        assert np.array_equal(a - np.diag(np.diag(a)) != 0, links.T != 0)
        assert np.all(np.diag(a) == -1.0)
        exact = expm(a * horizon) @ x0
        assert run.node["disturbance"] == pytest.approx(exact, rel=1e-8, abs=1e-9 * np.abs(exact).max())
        for k in (20, 100, 200):
            at = expm(a * float(run.t[k])) @ x0
            assert run.series["log_length"][k] == pytest.approx(math.log(np.linalg.norm(at)), abs=1e-8)
            assert run.series["length"][k] == pytest.approx(np.linalg.norm(at), rel=1e-8)
    # the same seed draws the same matrix whatever the start; another seed another matrix
    again = simulate("PM-161", graph, max_time=1.0, seed=8, strength=0.9)
    other = simulate("PM-161", graph, max_time=1.0, seed=9, strength=0.9)
    assert np.array_equal(again.events["strength"], run.events["strength"])
    assert not np.array_equal(other.events["strength"], run.events["strength"])


def test_two_species_closed_form() -> None:
    """Two species that affect each other with strengths p and q = +-alpha:
    exp(Bt) = cosh(at) I + sinh(at) B / a for pq = a^2 and
    cos(at) I + sin(at) B / a for pq = -a^2 (B^2 = pq I)."""
    pair = StaticGraph.from_edges(2, [0, 1], [1, 0], directed=True)
    alpha, horizon, x0 = 1.5, 6.0, np.array([0.7, -0.2])
    seen = set()
    for seed in range(12):
        run = simulate("PM-161", pair, initial=list(x0), max_time=horizon, seed=seed, strength=alpha,
                       distribution="two-point")
        b = _matrix(run, 2) + np.eye(2)
        p, q = b[0, 1], b[1, 0]
        assert abs(p) == alpha and abs(q) == alpha
        same = p * q > 0
        seen.add(bool(same))
        t = min(horizon, run.scalars["duration"])
        if same:
            # eigenvalues -1 +- alpha: unstable for alpha > 1, grows at the rate alpha - 1
            exact = math.exp(-t) * (math.cosh(alpha * t) * x0 + math.sinh(alpha * t) / alpha * (b @ x0))
            assert run.scalars["leading_eigenvalue"] == pytest.approx(alpha - 1.0)
            assert run.scalars["stable"] == 0.0
        else:
            # eigenvalues -1 +- i alpha: a rotation that shrinks at the rate 1, whatever alpha
            exact = math.exp(-t) * (math.cos(alpha * t) * x0 + math.sin(alpha * t) / alpha * (b @ x0))
            assert run.scalars["leading_eigenvalue"] == pytest.approx(-1.0)
            assert run.scalars["stable"] == 1.0
            assert run.series["log_length"] == pytest.approx(math.log(np.linalg.norm(x0)) - run.t, abs=1e-9)
        assert run.node["disturbance"] == pytest.approx(exact, rel=1e-9)
    assert seen == {True, False}


def test_no_links_every_disturbance_decays_at_rate_one() -> None:
    x0 = [2.0, -1.0, 0.5, 0.0, 3.0]
    alone = StaticGraph.from_edges(5, [], [], directed=True)
    run = simulate("PM-161", alone, initial=x0, max_time=30.0)
    assert run.node["disturbance"] == pytest.approx(np.array(x0) * math.exp(-30.0), rel=1e-10)
    assert run.scalars["leading_eigenvalue"] == -1.0 and run.scalars["connectance"] == 0.0
    # far below the smallest number a float can hold, the logarithm is still exact
    long = simulate("PM-161", alone, initial=x0, max_time=2000.0)
    assert long.stop_reason == "time-limit" and long.series["length"][-1] == 0.0
    assert long.series["log_length"] == pytest.approx(math.log(np.linalg.norm(x0)) - long.t, abs=1e-7)
    assert long.scalars["late_growth_rate"] == pytest.approx(-1.0, abs=1e-9)
    # strength 0 on a network with links is the same thing
    zero = simulate("PM-161", ring(5), initial=x0, max_time=30.0, strength=0.0)
    assert zero.node["disturbance"] == pytest.approx(run.node["disturbance"], rel=1e-10)


@pytest.mark.parametrize(("distribution", "fourth"), [("normal", 3.0), ("uniform", 1.8), ("two-point", 1.0)])
def test_strengths_have_mean_zero_and_mean_square_alpha_squared(distribution: str, fourth: float) -> None:
    """'Equally likely to be positive or negative', mean zero, mean square
    alpha^2.  ``fourth`` is the fourth moment of the distribution in units of
    alpha^4, which gives the sampling error of the mean square."""
    alpha, n = 0.4, 300
    graph = _community(n, 0.2, 2)
    run = simulate("PM-161", graph, max_time=0.5, seed=4, strength=alpha, distribution=distribution)
    b = run.events["strength"]
    m = b.size
    assert m == graph.n_edges == run.scalars["n_interactions"] and m > 17000
    assert run.scalars["connectance"] == pytest.approx(m / (n * (n - 1)))
    assert abs(b.mean()) < 4 * alpha / math.sqrt(m)
    assert abs(np.mean(b > 0) - 0.5) < 4 * 0.5 / math.sqrt(m)
    assert np.mean(b ** 2) == pytest.approx(alpha ** 2, abs=4 * alpha ** 2 * math.sqrt((fourth - 1.0) / m) + 1e-12)
    if distribution == "uniform":
        assert np.abs(b).max() <= alpha * math.sqrt(3.0) and np.abs(b).max() > alpha * 1.7
    if distribution == "two-point":
        assert set(np.unique(b)) == {-alpha, alpha}


def _draws(n: int, connectance: float, complexity: float, seeds: range, **params: Any) -> np.ndarray:
    """Leading eigenvalues of A for communities drawn at a given alpha sqrt(n C)."""
    alpha = complexity * analytic.may_critical_strength(n, connectance)
    out = []
    for seed in seeds:
        run = simulate("PM-161", _community(n, connectance, seed), max_time=0.5, seed=seed, strength=alpha,
                       **params)
        lead = _leading(run, n)
        assert run.scalars["leading_eigenvalue"] == pytest.approx(lead, abs=1e-9)
        assert run.scalars["stable"] == float(lead < 0)
        # the connectance of the drawn network is close to the nominal one
        assert run.scalars["complexity"] == pytest.approx(complexity, rel=0.03)
        out.append(lead)
    return np.array(out)


def test_stability_changes_at_the_strength_of_eqs_5_and_6() -> None:
    """Almost certainly stable for alpha < (nC)^(-1/2), almost certainly
    unstable above.  At n = 400 the change is spread over a few per cent of
    alpha (the 10th and 90th percentiles of the critical alpha sqrt(nC) were
    measured at 0.98 and 1.05), so 0.8 and 1.2 lie well outside it."""
    n, connectance = 400, 0.25
    below = _draws(n, connectance, 0.8, range(12))
    above = _draws(n, connectance, 1.2, range(100, 112))
    assert np.all(below < 0) and np.all(above > 0)
    # the leading eigenvalue of B is alpha sqrt(nC): mean over the draws within 5 per cent
    # (the finite size lowers it by about 1 per cent at n = 400; the mean of 12 draws
    # scatters by under 1 per cent)
    assert (below.mean() + 1.0) / 0.8 == pytest.approx(1.0, abs=0.05)
    assert (above.mean() + 1.0) / 1.2 == pytest.approx(1.0, abs=0.05)
    assert analytic.may_critical_strength(n, connectance) == pytest.approx(0.1)
    assert analytic.may_critical_strength(100) == pytest.approx(0.1)  # Eqs. 3-4: connectance 1
    assert analytic.may_complexity(0.12, n, connectance) == pytest.approx(1.2)


def test_late_growth_rate_of_a_run_is_the_leading_eigenvalue() -> None:
    n = 60
    graph = _community(n, 0.3, 11)
    stable = simulate("PM-161", graph, max_time=2000.0, seed=2, strength=0.15)
    lead = _leading(stable, n)
    assert lead < 0 and stable.stop_reason == "time-limit"
    assert stable.scalars["late_growth_rate"] == pytest.approx(lead, abs=0.005)
    assert stable.series["log_length"][-1] < -400  # far below the accuracy of an absolute tolerance
    # an unstable draw: the disturbance grows at the leading eigenvalue until the run stops it
    unstable = simulate("PM-161", graph, max_time=2000.0, seed=2, strength=0.45)
    lead = _leading(unstable, n)
    assert lead > 0.5 and unstable.stop_reason == "size-limit"
    assert DIVERGED <= unstable.series["length"][-1] < DIVERGED * math.exp(5.0)
    assert unstable.scalars["duration"] < 2000.0
    x0_log = unstable.series["log_length"][0]
    # mean growth rate over the whole run, which includes the transient at the start
    # (measured: 0.694 against 0.686)
    assert (math.log(DIVERGED) - x0_log) / unstable.scalars["duration"] == pytest.approx(lead, rel=0.1)


def test_equal_alpha_squared_c_gives_the_same_stability_as_in_eq_7() -> None:
    """Two ensembles of the same size with alpha_1^2 C_1 = alpha_2^2 C_2 have
    'similar stability character': the same leading eigenvalue on average."""
    n = 400
    dense = _draws(n, 0.5, 0.9, range(200, 212))
    sparse = _draws(n, 0.125, 0.9, range(300, 312))
    alpha_dense = 0.9 * analytic.may_critical_strength(n, 0.5)
    alpha_sparse = analytic.may_equivalent_strength(alpha_dense, 0.5, 0.125)
    assert alpha_sparse == pytest.approx(2.0 * alpha_dense)
    assert alpha_sparse == pytest.approx(0.9 * analytic.may_critical_strength(n, 0.125))
    error = math.sqrt(dense.var(ddof=1) / dense.size + sparse.var(ddof=1) / sparse.size)
    assert abs(dense.mean() - sparse.mean()) < 4 * error
    assert np.all(dense < 0) and np.all(sparse < 0)
    # the same strength without the correction is unstable in the dense ensemble
    assert np.all(_draws(n, 0.5, 1.8, range(400, 404)) > 0)


@pytest.mark.parametrize("distribution", ["uniform", "two-point"])
def test_transition_does_not_depend_on_the_distribution(distribution: str) -> None:
    """The source asks only for mean zero and a given mean square."""
    n, connectance = 400, 0.25
    below = _draws(n, connectance, 0.8, range(500, 508), distribution=distribution)
    above = _draws(n, connectance, 1.2, range(600, 608), distribution=distribution)
    assert np.all(below < 0) and np.all(above > 0)
    assert (below.mean() + 1.0) / 0.8 == pytest.approx(1.0, abs=0.05)


def test_spec_lists_these_tests() -> None:
    spec = get("PM-161")
    names = {name.split("[")[0] for name in globals() if name.startswith("test_")}
    listed = {entry.split("::")[1] for entry in spec.verification}
    assert listed <= names
