"""Log Gaussian Cox process (PM-293): Moller, Syversveen, Waagepetersen,
Scand. J. Statist. 25, 451-482 (1998), Eq. (1), simulated as in their Sec. 6.

Published numbers (the intensity of the simulation study of Sec. 8, the
scales of Fig. 3 that equalise the variance of the number of points), the
closed forms of Theorem 1 (intensity, pair correlation) and of Sec. 2
(variance of the number of points) against many runs, and exact properties
of the construction on the extended grid.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from unde import analytic, models
from unde.engines import engine_for
from unde.engines.e5_cox import LogGaussianCoxEngine, torus_eigenvalues
from unde.run.runner import ensemble, simulate


def test_published_intensity_of_the_simulation_study() -> None:
    # Sec. 8: 'exponential correlation function and parameters mu = 4, sigma^2 = 2, beta = .1 ...
    # the true and estimated intensity are rho = 148.41'.  These are the defaults.
    spec = models.get("PM-293")
    values = {p.name: p.default for p in spec.params}
    assert values == {"mu": 4.0, "sigma2": 2.0, "beta": 0.1, "correlation": "exponential", "grid": 65.0}
    assert round(analytic.lgcp_intensity(4.0, 2.0), 2) == 148.41  # Eq. (3)
    # Sec. 7: a homogeneous Poisson process is the limit sigma -> 0
    assert analytic.lgcp_intensity(3.0, 0.0) == pytest.approx(math.exp(3.0))


def test_correlation_functions_of_table_1() -> None:
    a, beta = 0.3, 0.2
    x = a / beta
    assert analytic.lgcp_correlation("gaussian", a, beta) == pytest.approx(math.exp(-x * x))
    assert analytic.lgcp_correlation("exponential", a, beta) == pytest.approx(math.exp(-x))
    assert analytic.lgcp_correlation("cardinal-sine", a, beta) == pytest.approx(math.sin(x) / x)
    assert analytic.lgcp_correlation("stable", a, beta) == pytest.approx(math.exp(-math.sqrt(x)))
    assert analytic.lgcp_correlation("hyperbolic", a, beta) == pytest.approx(1.0 / (1.0 + x))
    assert analytic.lgcp_correlation("spherical", 0.1, beta) == pytest.approx(0.5 ** 3 / 2 + 1 - 1.5 * 0.5)
    assert analytic.lgcp_correlation("spherical", a, beta) == 0.0
    for name in analytic.LGCP_CORRELATIONS:
        assert analytic.lgcp_correlation(name, 0.0, beta) == 1.0
        # Eq. (4), and g(0) = exp(sigma^2)
        assert analytic.lgcp_pair_correlation(name, 0.0, 2.4, beta) == pytest.approx(math.exp(2.4))
    with pytest.raises(ValueError, match="unknown"):
        analytic.lgcp_correlation("bessel", a, beta)


def test_scales_of_fig_3_equalise_the_variance_of_the_number_of_points() -> None:
    # Fig. 3: 'the beta-values ... are chosen so that the mean and variance of the number of
    # points are equal for all Cox processes in the same row'; the caption lists the scales for
    # the Gaussian, exponential, cardinal sine and stable correlation functions.  With the mean
    # fixed (n = rho = 148) equal variances mean equal values of the integral in the variance
    # formula of Sec. 2.  The scales are printed to three decimals, so each fixes its integral
    # only to an interval; the intervals of two functions of a row must overlap.
    # Of the 18 pairs one is left out: in the first row the intervals of the exponential (0.143)
    # and the cardinal sine (0.094) miss each other by 6e-6, at central values 0.1025 and 0.1009
    # (REGISTRY_ISSUES 23.D.4).  It is not asserted either way.
    names = ("gaussian", "exponential", "cardinal-sine", "stable")
    rows = ((1.0, (0.172, 0.143, 0.094, 0.071)),
            (2.4, (0.110, 0.100, 0.053, 0.049)),
            (2.4, (0.057, 0.050, 0.027, 0.020)))
    left_out = (0, "exponential", "cardinal-sine")
    mu = 0.0  # the comparison does not depend on the mean: use rho^2 as the unit

    def excess(name: str, variance: float, scale: float) -> float:
        rho = analytic.lgcp_intensity(mu, variance)
        return (analytic.lgcp_count_variance(name, mu, variance, scale) - rho) / rho ** 2

    checked = 0
    for row, (variance, scales) in enumerate(rows):
        intervals = {n: (excess(n, variance, s - 0.0005), excess(n, variance, s + 0.0005))
                     for n, s in zip(names, scales, strict=True)}
        for a, b in itertools.combinations(names, 2):
            (low_a, high_a), (low_b, high_b) = intervals[a], intervals[b]
            assert low_a < high_a and low_b < high_b  # the variance grows with the scale (Sec. 2)
            if (row, a, b) != left_out:
                assert max(low_a, low_b) <= min(high_a, high_b)
                checked += 1
    assert checked == 17
    # first row: the variance of the number of points is then about 148 + 148^2 x 0.102
    middle = excess("exponential", 1.0, 0.143)
    assert middle == pytest.approx(0.1025, abs=0.0005)


def test_grid_version_of_the_variance_tends_to_the_formula_of_sec_2() -> None:
    exact = analytic.lgcp_count_variance("exponential", 4.0, 2.0, 0.1)
    coarse = analytic.lgcp_grid_count_variance("exponential", 4.0, 2.0, 0.1, 65)
    fine = analytic.lgcp_grid_count_variance("exponential", 4.0, 2.0, 0.1, 257)
    assert abs(fine - exact) < abs(coarse - exact) < 0.005 * exact
    # one cell: the intensity is one lognormal number, a mixed Poisson count
    rho = analytic.lgcp_intensity(1.0, 0.5)
    assert analytic.lgcp_grid_count_variance("gaussian", 1.0, 0.5, 0.3, 1) == pytest.approx(
        rho + rho ** 2 * (math.exp(0.5) - 1.0))


def test_extended_grid_reproduces_the_correlations_exactly() -> None:
    # Sec. 6.1: on the torus the covariance matrix is block circulant with the eigenvalues given
    # by the discrete Fourier transform; transforming back gives the correlation between any two
    # cells of the original grid, at their distance in the plane
    m = 17
    for name, scale in (("exponential", 0.2), ("gaussian", 0.1), ("stable", 0.05), ("spherical", 0.3)):
        side = 2 * (m - 1)
        eig = torus_eigenvalues(name, scale, m, side)
        assert eig.min() > -1e-9 * eig.max()
        back = np.fft.ifft2(eig).real
        lag = np.arange(m)
        d = np.hypot(lag[:, None], lag[None, :]) / m
        assert np.allclose(back[:m, :m], analytic.lgcp_correlation(name, d, scale), atol=1e-12)
    # the cardinal sine of Table 1 has negative eigenvalues at every extension: Sec. 6.1 does not apply
    for side in (32, 64, 128, 256):
        eig = torus_eigenvalues("cardinal-sine", 0.094, m, side)
        assert eig.min() < -0.01 * eig.max()


def test_mean_and_variance_of_the_number_of_points() -> None:
    # the first row of Fig. 3, exponential column, without conditioning on the number of points
    params = {"mu": math.log(148.0) - 0.5, "sigma2": 1.0, "beta": 0.143}
    out = ensemble("PM-293", None, params, n=6000, seed=1)
    n = out.scalars["n_points"].astype(np.float64)
    assert set(out.stop_reasons) == {"absorbed"}
    assert abs(n.mean() - 148.0) < 4.0 * n.std(ddof=1) / math.sqrt(n.size)  # Eq. (3)
    # variance: exact for the process on the grid, with the standard error from 60 batches
    expected = analytic.lgcp_grid_count_variance("exponential", params["mu"], 1.0, 0.143, 65)
    assert expected == pytest.approx(analytic.lgcp_count_variance("exponential", params["mu"], 1.0, 0.143),
                                     rel=0.01)
    assert expected > 15.0 * 148.0  # far more variable than a Poisson number
    batches = n.reshape(60, 100).var(axis=1, ddof=1)
    assert abs(batches.mean() - expected) < 4.0 * batches.std(ddof=1) / math.sqrt(batches.size)
    # given the surface the number of points is a Poisson number with the reported mean
    given = out.scalars["expected_points"]
    z = (n - given) / np.sqrt(given)
    assert abs(z.mean()) < 4.0 / math.sqrt(z.size)
    assert z.var(ddof=1) == pytest.approx(1.0, abs=4.0 * math.sqrt(2.0 / z.size))
    # the integral of the surface has mean rho and the variance of the formula without its Poisson part
    assert abs(given.mean() - 148.0) < 4.0 * given.std(ddof=1) / math.sqrt(given.size)
    batches = given.reshape(60, 100).var(axis=1, ddof=1)
    assert abs(batches.mean() - (expected - 148.0)) < 4.0 * batches.std(ddof=1) / math.sqrt(batches.size)


@pytest.mark.parametrize(("name", "scale", "extended"), [("exponential", 0.2, 64), ("gaussian", 0.25, 128)])
def test_pair_correlation_between_cells(name: str, scale: float, extended: int) -> None:
    # Theorem 1, Eq. (2) with n = 2 and Eq. (4): for two different cells A and B of the grid,
    # E[N_A N_B] = (rho / M^2)^2 exp(sigma^2 r(d)), and E[N_A (N_A - 1)] = (rho / M^2)^2 exp(sigma^2).
    m, variance, rho = 33, 1.0, 2000.0
    params = {"mu": math.log(rho) - 0.5 * variance, "sigma2": variance, "beta": scale,
              "correlation": name, "grid": m}
    lags = [(1, 0), (0, 3), (5, 5), (24, 0), (0, 30)]  # the last two are beyond half the square
    runs = 500
    same = np.empty(runs)
    cross = np.empty((runs, len(lags)))
    edges = np.linspace(0.0, 1.0, m + 1)
    for k in range(runs):
        run = simulate("PM-293", None, params, seed=100 + k)
        assert run.scalars["extended_grid"] == extended
        counts = np.histogram2d(run.events["x"], run.events["y"], bins=(edges, edges))[0]
        assert counts.sum() == run.scalars["n_points"]
        same[k] = np.mean(counts * (counts - 1.0))
        for j, (dx, dy) in enumerate(lags):
            cross[k, j] = np.mean(counts[:m - dx, :m - dy] * counts[dx:, dy:])
    unit = (rho / m ** 2) ** 2
    assert abs(same.mean() / unit - math.exp(variance)) < 4.0 * same.std(ddof=1) / unit / math.sqrt(runs)
    for j, (dx, dy) in enumerate(lags):
        g = analytic.lgcp_pair_correlation(name, math.hypot(dx, dy) / m, variance, scale)
        error = cross[:, j].std(ddof=1) / unit / math.sqrt(runs)
        assert abs(cross[:, j].mean() / unit - g) < 4.0 * error
    # a grid wrapped at its own side would bring the cells at lag 24 as close as lag 9; the
    # measured value excludes that
    wrapped = analytic.lgcp_pair_correlation(name, 9.0 / m, variance, scale)
    error = cross[:, 3].std(ddof=1) / unit / math.sqrt(runs)
    assert wrapped - cross[:, 3].mean() / unit > 4.0 * error


def test_points_are_uniform_within_a_cell_and_follow_the_surface() -> None:
    run = simulate("PM-293", None, {"mu": 8.0, "sigma2": 1.0, "grid": 17}, seed=2)
    x, y = run.events["x"], run.events["y"]
    assert x.size == run.scalars["n_points"] > 2000
    assert x.min() >= 0.0 and x.max() < 1.0 and y.min() >= 0.0 and y.max() < 1.0
    for coordinate in (x, y):
        assert stats.kstest((coordinate * 17) % 1.0, "uniform").pvalue > 0.01
    # the sweep goes from left to right: the points are recorded column by column
    assert np.all(np.diff(np.floor(x * 17)) >= 0)
    assert np.array_equal(run.t, np.arange(18) / 17)
    assert run.series["points"][-1] == x.size
    assert run.series["expected points"][-1] == pytest.approx(run.scalars["expected_points"])
    # the count in the part swept follows the expected count there
    gap = run.series["points"] - run.series["expected points"]
    assert np.all(np.abs(gap[1:]) < 5.0 * np.sqrt(run.series["expected points"][1:]))


def test_zero_variance_is_a_homogeneous_poisson_process() -> None:
    out = ensemble("PM-293", None, {"mu": 3.0, "sigma2": 0.0}, n=3000, seed=3)
    n = out.scalars["n_points"].astype(np.float64)
    rho = math.exp(3.0)
    assert np.allclose(out.scalars["expected_points"], rho, rtol=1e-12)
    assert abs(n.mean() - rho) < 4.0 * math.sqrt(rho / n.size)
    assert n.var(ddof=1) == pytest.approx(rho, rel=4.0 * math.sqrt(2.0 / n.size) + 4.0 / math.sqrt(rho * n.size))


def test_limits_of_the_method() -> None:
    engine = engine_for("E5", models.get("PM-293").rule)
    assert isinstance(engine, LogGaussianCoxEngine) and not engine.needs_max_time
    # a larger extension is used when the smallest one fails (Sec. 6.1, last paragraph)
    assert simulate("PM-293", None, {}, seed=1).scalars["extended_grid"] == 128
    assert simulate("PM-293", None, {"correlation": "gaussian", "beta": 0.5}, seed=1).scalars["extended_grid"] > 128
    with pytest.raises(ValueError, match="negative eigenvalues"):
        simulate("PM-293", None, {"beta": 50.0}, seed=1)
    with pytest.raises(ValueError, match="correlation must be one of"):
        simulate("PM-293", None, {"correlation": "cardinal-sine"}, seed=1)
    for bad in ({"grid": 1}, {"grid": 20.5}, {"grid": 300}, {"beta": 0.0}, {"sigma2": -1.0}):
        with pytest.raises(ValueError):
            simulate("PM-293", None, bad, seed=1)
    # a surface that would give too many points ends the run before any point is drawn
    huge = simulate("PM-293", None, {"mu": 30.0}, seed=1)
    assert huge.stop_reason == "size-limit" and huge.scalars["n_points"] == 0
    wild = simulate("PM-293", None, {"sigma2": 400.0}, seed=1)
    assert wild.stop_reason == "size-limit" and wild.scalars["n_points"] == 0
    # a limit on the position stops the sweep there
    half = simulate("PM-293", None, {}, seed=1, max_time=0.5)
    assert half.stop_reason == "time-limit" and 0.5 <= half.t[-1] < 0.52
    assert half.events["x"].max() < half.t[-1]
