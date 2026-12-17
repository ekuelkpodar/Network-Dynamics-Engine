"""Verification of the Bouchaud-Mezard wealth model (PM-256) against Bouchaud
and Mezard, 'Wealth condensation in a simple model of economy',
arXiv:cond-mat/0002374v1 (2000), and of the stochastic integrator it runs on
against the exactly solvable case.  Equation numbers are that paper's.

The model is Eq. (2), dW_i/dt = eta_i(t) W_i + sum_j J_ij W_j - sum_j J_ji W_i,
with eta_i a Gaussian white noise of mean m and variance 2 sigma^2, in the
Stratonovich sense.  Without exchange each W_i is a geometric Brownian motion
with the exact solution W_i(t) = W_i(0) exp(m t + sqrt(2) sigma B_i(t)), B_i
a standard Brownian motion."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats
from scipy.linalg import expm

from unde import analytic, simulate
from unde.engines.sde import heun_stratonovich
from unde.substrates import complete, erdos_renyi
from unde.substrates.static import StaticGraph

Vec = NDArray[np.float64]


def test_heun_scheme_on_geometric_brownian_motion() -> None:
    """The integrator alone, on dy/dt = (m + sqrt(2) sigma xi(t)) y in the
    Stratonovich sense, against the exact solution on the same Brownian paths.

    The integrator draws ``rng.standard_normal(size)`` once per step; the test
    redraws the same numbers from the same seed, adds them up to the Brownian
    path B(1) and evaluates y(1) = exp(m + sqrt(2) sigma B(1)) for 20 000
    independent paths.  Asserted: the mean absolute error at t = 1 halves when
    the step halves (first order in the step, the pathwise order of the Heun
    scheme for this kind of noise; measured ratios 1.94, 1.98, 1.97, 2.04), and
    is below 1e-3 at 400 steps (measured 8.6e-4).

    Read in the Ito sense the same equation has the solution
    exp((m - sigma^2) t + sqrt(2) sigma B(t)), which differs from the
    Stratonovich one by the factor exp(-sigma^2) = 0.78 at t = 1.  The
    scheme's result is asserted to stay at a mean absolute distance above 0.3
    from it (measured 0.38) at every step length.
    """
    m, sigma, paths = 0.3, 0.5, 20_000
    amplitude = math.sqrt(2.0) * sigma

    def drift(t: float, y: Vec, c: dict[str, object]) -> Vec:
        return m * y

    def noise(t: float, y: Vec, c: dict[str, object]) -> Vec:
        return amplitude * y

    errors = []
    for n in (25, 50, 100, 200, 400):
        y = heun_stratonovich(drift, noise, np.ones(paths), 0.0, 1.0, n, np.random.default_rng(7), {})
        rng = np.random.default_rng(7)
        brownian = np.zeros(paths)
        for _ in range(n):
            brownian += math.sqrt(1.0 / n) * rng.standard_normal(paths)
        exact = np.exp(m + amplitude * brownian)
        errors.append(float(np.abs(y - exact).mean()))
        ito = np.exp(m - sigma * sigma + amplitude * brownian)
        assert np.abs(y - ito).mean() > 0.3
    ratios = [errors[i] / errors[i + 1] for i in range(4)]
    assert all(1.85 < r < 2.15 for r in ratios), ratios
    assert errors[-1] < 1e-3


def test_wealth_without_exchange_is_lognormal() -> None:
    """The model through the engine with J = 0: every node is an independent
    geometric Brownian motion, so ln W_i(t) is normal with mean m t and
    variance 2 sigma^2 t (Stratonovich; the Ito reading would give the mean
    (m - sigma^2) t).

    10 000 nodes, m = 0.3, sigma = 0.5, t = 2, step 0.01.  Asserted: the mean
    of ln W within 4 standard errors of 0.6 (standard error sqrt(1/10000) =
    0.01; the Ito value 0.1 is 50 standard errors away; the bias of the
    scheme at this step is 0.002); the variance within 4 standard errors of 1
    (standard error sqrt(2/10000) = 0.014); and a Kolmogorov-Smirnov test of
    normality that does not reject at the 0.1 % level.
    """
    n, m, sigma, t = 10_000, 0.3, 0.5, 2.0
    g = erdos_renyi(n, 2.0, seed=1)
    r = simulate("PM-256", g, J=0.0, sigma=sigma, m=m, dt=0.01, max_time=t, seed=11)
    logs = np.log(r.node["wealth"])
    variance = 2.0 * sigma * sigma * t
    assert abs(logs.mean() - m * t) < 4 * math.sqrt(variance / n)
    assert abs(logs.var(ddof=1) - variance) < 4 * variance * math.sqrt(2.0 / n)
    assert stats.kstest(logs, stats.norm(m * t, math.sqrt(variance)).cdf).pvalue > 1e-3
    # another seed gives other returns; the same seed the same
    again = simulate("PM-256", g, J=0.0, sigma=sigma, m=m, dt=0.01, max_time=t, seed=11)
    other = simulate("PM-256", g, J=0.0, sigma=sigma, m=m, dt=0.01, max_time=t, seed=12)
    assert np.array_equal(again.node["wealth"], r.node["wealth"])
    assert not np.array_equal(other.node["wealth"], r.node["wealth"])


def test_wealth_average_grows_as_eq_4() -> None:
    """Eq. (4): the average wealth grows as exp((m + sigma^2) t).

    With all pairs exchanging at rate J/N (Eq. 3) the expected average wealth
    obeys this exactly for any N: the exchange terms cancel in the sum and the
    Stratonovich noise contributes sigma^2 to the drift.  40 realisations with
    N = 500, J = 1, sigma = 0.5, m = 0.1 up to t = 4: the mean over
    realisations of W(t) / exp((m + sigma^2) t) is asserted to be within 4 of
    its standard errors of 1, at t = 2 and at t = 4, with the standard error
    estimated from the 40 values and required to be below 2 % (measured about
    0.7 %).  The Ito reading, exp(m t), would give 0.37 at t = 4.
    """
    g = complete(500)
    m, sigma = 0.1, 0.5
    rate = analytic.wealth_growth_rate(m, sigma)
    assert rate == pytest.approx(0.35)
    runs = [simulate("PM-256", g, J=1.0, sigma=sigma, m=m, normalisation="size", dt=0.01,
                     max_time=4.0, seed=100 + k) for k in range(40)]
    for row in (100, 200):
        t = float(runs[0].t[row])
        ratio = np.array([r.series["mean_wealth"][row] for r in runs]) / math.exp(rate * t)
        error = float(ratio.std(ddof=1) / math.sqrt(ratio.size))
        assert error < 0.02
        assert abs(ratio.mean() - 1.0) < 4 * error
    assert runs[0].series["mean_wealth"][0] == 1.0


def test_wealth_shares_follow_eq_7() -> None:
    """Eq. (7): with all pairs exchanging, the normalised wealths w_i = W_i / W
    settle on the density Z exp(-(mu - 1)/w) / w^(1 + mu) with mu = 1 + J/sigma^2,
    an inverse-gamma law of shape mu and scale mu - 1.

    N = 3000, J = 1, sigma^2 = 0.5 (mu = 3), run to t = 12, twelve times the
    relaxation time 1/((mu - 1) sigma^2) of Eq. (14).  For each of three
    seeds: a Kolmogorov-Smirnov test against the law of Eq. (7) written with
    SciPy's inverse gamma does not reject at the 1 % level (measured p-values
    over eight seeds: 0.13 to 0.73), and the mean of 1/w, which under Eq. (7)
    is mu/(mu - 1) = 1.5 with standard deviation sqrt(mu)/(mu - 1), is within
    4 standard errors (0.016 each).  The same data are rejected for mu = 2.5
    and mu = 3.5, so the test resolves the exponent.  ``analytic``'s density
    is checked against SciPy's.
    """
    n, mu = 3000, 3.0
    g = complete(n)
    assert analytic.wealth_tail_exponent(1.0, math.sqrt(0.5)) == pytest.approx(mu)
    assert analytic.wealth_relaxation_time(1.0, math.sqrt(0.5)) == pytest.approx(1.0)
    law = stats.invgamma(mu, scale=mu - 1.0)
    grid = np.linspace(0.05, 20.0, 400)
    assert analytic.wealth_share_density(grid, mu) == pytest.approx(law.pdf(grid), rel=1e-10)
    assert law.mean() == pytest.approx(1.0)
    for seed in (0, 1, 2):
        r = simulate("PM-256", g, J=1.0, sigma=math.sqrt(0.5), normalisation="size", dt=0.01,
                     max_time=12.0, seed=seed)
        w = r.node["relative_wealth"]
        assert w.mean() == pytest.approx(1.0, abs=1e-12)
        assert stats.kstest(w, law.cdf).pvalue > 0.01
        assert abs((1.0 / w).mean() - mu / (mu - 1.0)) < 4 * math.sqrt(mu) / (mu - 1.0) / math.sqrt(n)
        for wrong in (2.5, 3.5):
            assert stats.kstest(w, stats.invgamma(wrong, scale=wrong - 1.0).cdf).pvalue < 1e-4


def test_wealth_exchange_without_noise_matches_matrix_exponential() -> None:
    """The exchange terms of Eq. (2) on a network, with sigma = 0: the equation
    is then linear and deterministic, dW/dt = (m + k (A - D)) W for symmetric
    rates J_ij = k A_ij (A the weighted adjacency matrix, D its row sums), with
    the exact solution W(t) = exp(m t) expm(t k (A - D)) W(0).

    A weighted random graph of 14 nodes, unequal starting wealths, the three
    normalisations (k = J, J/N, J/<degree>).  Asserted at t = 4: every node's
    wealth agrees with the matrix exponential; the total grows as exp(m t)
    (exchange conserves wealth); the error falls by a factor 4 when the step
    is halved (second order: without noise the scheme is Heun's method), and
    is below 1e-6 of the wealth at step 0.0025.  The three steps divide the
    recording interval of 0.02 exactly, so they are the steps actually taken.
    """
    rng = np.random.default_rng(3)
    n = 14
    base = erdos_renyi(n, 4.0, seed=5).to_scipy().tocoo()
    keep = base.row < base.col
    g = StaticGraph.from_edges(n, base.row[keep], base.col[keep], rng.uniform(0.5, 2.0, int(keep.sum())))
    a = g.to_scipy().toarray()
    start = rng.uniform(0.2, 3.0, n)
    m, rate, t = 0.2, 0.8, 4.0
    for norm, k in (("none", rate), ("size", rate / n), ("mean-degree", rate * n / (2.0 * g.n_edges))):
        exact = math.exp(m * t) * expm(t * k * (a - np.diag(a.sum(axis=1)))) @ start
        errors = []
        for dt in (0.01, 0.005, 0.0025):
            r = simulate("PM-256", g, J=rate, sigma=0.0, m=m, normalisation=norm, dt=dt,
                         initial=start.tolist(), max_time=t)
            errors.append(float(np.abs(r.node["wealth"] / exact - 1.0).max()))
            assert r.series["mean_wealth"][-1] == pytest.approx(start.mean() * math.exp(m * t), rel=1e-4)
        assert errors[-1] < 1e-6
        assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.05)
        assert errors[1] / errors[2] == pytest.approx(4.0, rel=0.05)


def test_wealth_condenses_when_exchange_is_weak() -> None:
    """Fig. 3 and p. 7, in kind only: on a random graph with 4 neighbours on
    average and rate J/4 per link, wealth condenses (tail exponent below 1, Y2
    of Eq. (10) finite) when J/sigma^2 is small, and does not when it is large;
    the source puts the change near J/sigma^2 = 0.3.

    N = 1000, sigma = 1, four seeds each, Y2 averaged over the second half of
    a run to t = 200.  Asserted: at J/sigma^2 = 0.01 the mean Y2 is above 0.2
    (measured 0.3 to 0.5 per run); at J/sigma^2 = 4 it is below 0.01 (measured
    0.002), and it falls when N is quadrupled, as it must when no node holds a
    finite share.  The exponents of Fig. 3 themselves are not asserted (see
    REGISTRY_ISSUES 11.C.3).
    """
    g = erdos_renyi(1000, 4.0, seed=1)
    weak = [simulate("PM-256", g, J=0.01, sigma=1.0, dt=0.02, max_time=200.0, seed=s).scalars["late_mean_Y2"]
            for s in range(4)]
    strong = [simulate("PM-256", g, J=4.0, sigma=1.0, dt=0.02, max_time=200.0, seed=s).scalars["late_mean_Y2"]
              for s in range(4)]
    assert np.mean(weak) > 0.2 and min(weak) > 0.1
    assert max(strong) < 0.01
    big = erdos_renyi(4000, 4.0, seed=1)
    larger = [simulate("PM-256", big, J=4.0, sigma=1.0, dt=0.02, max_time=100.0, seed=s).scalars["late_mean_Y2"]
              for s in range(2)]
    assert max(larger) < 0.5 * min(strong)
