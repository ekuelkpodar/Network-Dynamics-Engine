"""Verification of the extreme-event toolkit against known answers.

Every estimator is run on synthetic data whose true answer is known in closed
form (a planted exponent, an exact quantile, an exact hitting probability) and
must recover it within its own stated uncertainty.  Tolerances are 4 standard
errors unless a test says otherwise; random seeds are fixed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

import unde
from unde import extremes as ex
from unde.engines import ENGINES
from unde.run.config import InitSpec, StopSpec


# ------------------------------------------------------------------ tails
def test_ccdf_is_exact() -> None:
    x, p = ex.ccdf([3, 1, 1, 2, 5])
    assert x.tolist() == [1, 2, 3, 5]
    assert p.tolist() == pytest.approx([1.0, 0.6, 0.4, 0.2])


def test_continuous_exponent_recovered() -> None:
    rng = np.random.default_rng(1)
    x = ex.sample_power_law(2.5, 1.0, 20_000, rng)
    fit = ex.fit_power_law(x, xmin=1.0)
    assert not fit.discrete
    assert abs(fit.alpha - 2.5) < 4 * fit.alpha_se
    assert fit.alpha_se == pytest.approx(1.5 / math.sqrt(20_000), rel=0.05)


def test_discrete_exponent_recovered_on_numpy_zipf() -> None:
    """NumPy's Zipf sampler is an independent, exact source of discrete
    power-law data (xmin = 1)."""
    rng = np.random.default_rng(2)
    x = rng.zipf(2.3, 30_000)
    fit = ex.fit_power_law(x, xmin=1)
    assert fit.discrete
    assert abs(fit.alpha - 2.3) < 4 * fit.alpha_se
    # conditioning on x >= 5 leaves a discrete power law with the same exponent
    fit5 = ex.fit_power_law(x, xmin=5)
    assert abs(fit5.alpha - 2.3) < 4 * fit5.alpha_se


def test_discrete_sampler_matches_zeta_probabilities() -> None:
    rng = np.random.default_rng(3)
    from scipy.special import zeta

    alpha, xmin, n = 2.6, 3, 200_000
    x = ex.sample_power_law(alpha, xmin, n, rng, discrete=True)
    assert x.min() == xmin
    ks = np.arange(xmin, xmin + 12)
    expected = n * ks ** -alpha / zeta(alpha, xmin)
    observed = np.array([(x == k).sum() for k in ks])
    rest_o, rest_e = n - observed.sum(), n - expected.sum()
    chi2 = ((observed - expected) ** 2 / expected).sum() + (rest_o - rest_e) ** 2 / rest_e
    assert chi2 < stats.chi2.ppf(0.999, df=12)


def test_planted_xmin_and_exponent_recovered() -> None:
    """Body: uniform on [1, 10); tail: power law from 10 with exponent 2.7."""
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.uniform(1, 10, 14_000), ex.sample_power_law(2.7, 10.0, 6_000, rng)])
    fit = ex.fit_power_law(x, n_boot=100, seed=5)
    assert 8.0 < fit.xmin < 14.0
    assert abs(fit.alpha - 2.7) < 0.1
    assert fit.alpha_ci is not None and fit.alpha_ci[0] < 2.7 < fit.alpha_ci[1]
    assert fit.xmin_ci is not None and fit.xmin_ci[0] <= 10.0 <= fit.xmin_ci[1] + 2.0
    assert fit.p_value is not None and fit.p_value > 0.1  # a true power law is not rejected


def test_goodness_of_fit_rejects_non_power_laws() -> None:
    """With the start of the tail stated, exponential and lognormal samples are
    rejected.  With the start left free the method is allowed to retreat to a
    far tail too short to tell the difference (Clauset et al. discuss this):
    then it is not rejected, but the fit itself shows the retreat, as a steep
    exponent on a few per cent of the data.  Both behaviours are checked."""
    rng = np.random.default_rng(6)
    expo = rng.exponential(3.0, 5_000) + 1.0
    assert ex.fit_power_law(expo, xmin=1.0, n_boot=100, seed=7).p_value < 0.1  # type: ignore[operator]
    logn = rng.lognormal(0.0, 1.0, 20_000)
    fixed = ex.fit_power_law(logn, xmin=float(np.median(logn)), n_boot=100, seed=8)
    assert fixed.p_value < 0.1  # type: ignore[operator]
    free = ex.fit_power_law(expo)
    assert free.n_tail < 0.05 * free.n and free.alpha > 4


def test_likelihood_ratio_picks_the_generating_family() -> None:
    rng = np.random.default_rng(9)
    pl = ex.sample_power_law(2.4, 1.0, 5_000, rng)
    fit = ex.fit_power_law(pl, xmin=1.0)
    c = ex.compare(pl, fit, "exponential")
    assert c.favours == "power law" and c.loglik_ratio > 0
    assert ex.compare(pl, fit, "lognormal").favours != "lognormal"

    expo = rng.exponential(2.0, 5_000) + 1.0
    fit = ex.fit_power_law(expo, xmin=1.0)
    c = ex.compare(expo, fit, "exponential")
    assert c.favours == "exponential"
    assert c.params["rate"] == pytest.approx(0.5, rel=0.06)

    logn = rng.lognormal(1.0, 0.8, 5_000)
    fit = ex.fit_power_law(logn, xmin=float(np.quantile(logn, 0.5)))
    c = ex.compare(logn, fit, "lognormal")
    assert c.favours == "lognormal"

    # discrete data: geometric tail against a discrete power law
    geo = rng.geometric(0.2, 5_000)
    fit = ex.fit_power_law(geo, xmin=1)
    c = ex.compare(geo, fit, "exponential")
    assert c.favours == "exponential"
    assert c.params["rate"] == pytest.approx(-math.log(0.8), rel=0.06)


# ------------------------------------------------------------------ return levels
def test_gpd_parameters_and_return_level_recovered() -> None:
    xi, sigma, n = 0.25, 2.0, 50_000
    x = stats.genpareto.rvs(xi, scale=sigma, size=n, random_state=np.random.default_rng(10))
    fit = ex.fit_gpd(x, threshold=1.0)
    # exceedances of u from a GPD are GPD with the same shape and scale sigma + xi*u
    assert abs(fit.xi - xi) < 4 * fit.xi_se
    assert abs(fit.sigma - (sigma + xi * 1.0)) < 4 * math.sqrt(fit.cov[1, 1])
    m = 10_000
    exact = stats.genpareto.ppf(1 - 1 / m, xi, scale=sigma)
    est, lo, hi = fit.return_level(m)
    assert lo < exact < hi
    assert abs(est - exact) / exact < 0.1
    assert fit.exceedance_probability(exact) == pytest.approx(1 / m, rel=0.25)


def test_gpd_exponential_tail_has_zero_shape() -> None:
    x = np.random.default_rng(11).exponential(2.0, 40_000)
    fit = ex.fit_gpd(x)  # default threshold: 90th percentile
    assert abs(fit.xi) < 4 * fit.xi_se
    assert fit.sigma == pytest.approx(2.0, rel=0.1)


def test_gpd_interval_coverage() -> None:
    """Over 300 independent samples the 95 % delta interval for the 1-in-1000
    level (10 times beyond the threshold's own return period... a modest
    extrapolation from 2000 points) should contain the truth about 95 % of
    the time.  Accept 88 % to 99 %."""
    xi, m = 0.2, 1_000
    exact = stats.genpareto.ppf(1 - 1 / m, xi)
    rng = np.random.default_rng(12)
    covered = 0
    for _ in range(300):
        x = stats.genpareto.rvs(xi, size=2_000, random_state=rng)
        _, lo, hi = ex.fit_gpd(x).return_level(m)
        covered += lo < exact < hi
    assert 0.88 <= covered / 300 <= 0.99


def test_gpd_bootstrap_interval_contains_truth_and_is_asymmetric() -> None:
    xi, m = 0.3, 5_000
    exact = stats.genpareto.ppf(1 - 1 / m, xi)
    x = stats.genpareto.rvs(xi, size=5_000, random_state=np.random.default_rng(13))
    est, lo, hi = ex.fit_gpd(x).return_level(m, method="bootstrap", n_boot=300, seed=1)
    assert lo < exact < hi
    assert hi - est > est - lo  # heavy tail: more room above than below


def test_gev_parameters_and_return_level_recovered() -> None:
    mu, sigma, xi = 3.0, 1.5, 0.2
    z = stats.genextreme.rvs(-xi, loc=mu, scale=sigma, size=5_000,
                             random_state=np.random.default_rng(14))
    fit = ex.fit_gev(z)
    se = np.sqrt(np.diag(fit.cov))
    assert abs(fit.mu - mu) < 4 * se[0]
    assert abs(fit.sigma - sigma) < 4 * se[1]
    assert abs(fit.xi - xi) < 4 * se[2]
    exact = stats.genextreme.ppf(1 - 1 / 100, -xi, loc=mu, scale=sigma)
    est, lo, hi = fit.return_level(100)
    assert lo < exact < hi and abs(est - exact) / exact < 0.05


def test_block_maxima_of_exponentials_are_gumbel() -> None:
    """Maxima of blocks of k unit exponentials tend to Gumbel(ln k, 1)."""
    x = np.random.default_rng(15).exponential(1.0, 1_000 * 2_000)
    fit = ex.fit_gev(ex.block_maxima(x, 1_000))
    se = np.sqrt(np.diag(fit.cov))
    assert abs(fit.xi) < 4 * se[2]
    assert fit.mu == pytest.approx(math.log(1_000), abs=4 * se[0])
    assert fit.sigma == pytest.approx(1.0, abs=4 * se[1])


def test_mean_excess_slope() -> None:
    """For a GPD the mean excess over u is (sigma + xi*u) / (1 - xi)."""
    xi, sigma = 0.2, 1.0
    x = stats.genpareto.rvs(xi, scale=sigma, size=200_000, random_state=np.random.default_rng(16))
    u, me, se = ex.mean_excess(x, 20)
    assert np.all(np.abs(me - (sigma + xi * u) / (1 - xi)) < 5 * se)


# ------------------------------------------------------------------ early warning
def _ar1(phi: np.ndarray | float, n: int, rng: np.random.Generator) -> np.ndarray:
    phis = np.broadcast_to(phi, n)
    x = np.zeros(n)
    e = rng.normal(size=n)
    for i in range(1, n):
        x[i] = phis[i] * x[i - 1] + e[i]
    return x


def test_rolling_indicators_recover_ar1_statistics() -> None:
    x = _ar1(0.6, 40_000, np.random.default_rng(17))
    ind = ex.rolling_indicators(x, 20_000)
    assert ind["autocorrelation"].mean() == pytest.approx(0.6, abs=0.02)
    assert ind["variance"].mean() == pytest.approx(1 / (1 - 0.36), rel=0.05)
    assert abs(ind["skewness"].mean()) < 0.05
    # one window computed directly
    w = x[100:20_100]
    assert ind["variance"][100] == pytest.approx(w.var(ddof=1))
    assert ind["autocorrelation"][100] == pytest.approx(np.corrcoef(w[:-1], w[1:])[0, 1])
    assert ind["skewness"][100] == pytest.approx(stats.skew(w))


def test_slowing_down_is_detected() -> None:
    """AR(1) coefficient ramps from 0.1 to 0.97: the textbook signature."""
    n = 2_000
    x = _ar1(np.linspace(0.1, 0.97, n), n, np.random.default_rng(18))
    ew = ex.early_warning(x, n_surrogates=200, seed=1)
    assert ew.tau["autocorrelation"] > 0.5 and ew.tau["variance"] > 0.5
    assert ew.p_value["autocorrelation"] < 0.05 and ew.p_value["variance"] < 0.05
    assert ew.index[0] == ew.window - 1 and ew.index[-1] == n - 1


def test_detrending_removes_a_slow_trend() -> None:
    rng = np.random.default_rng(19)
    n = 2_000
    noise = _ar1(0.3, n, rng)
    x = noise + 50 * np.sin(np.linspace(0, 3, n))
    raw = ex.early_warning(x, bandwidth=None)
    det = ex.early_warning(x, bandwidth=0.05)
    assert raw.indicators["autocorrelation"].mean() > 0.95  # the trend dominates
    assert det.indicators["autocorrelation"].mean() == pytest.approx(0.3, abs=0.08)


def test_no_false_alarm_rate_on_stationary_series() -> None:
    """On stationary AR(1) series the surrogate test should raise a 5 % alarm
    about 5 % of the time.  80 series; accept up to 12.5 % (10 alarms: the
    chance of more with a true 5 % rate is below 1 %)."""
    rng = np.random.default_rng(20)
    alarms = 0
    for k in range(80):
        x = _ar1(0.5, 400, rng)
        ew = ex.early_warning(x, n_surrogates=100, seed=k)
        alarms += ew.p_value["autocorrelation"] < 0.05
    assert alarms <= 10


# ------------------------------------------------------------------ basin stability
def test_wilson_interval_known_values() -> None:
    lo, hi = ex.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = ex.wilson_interval(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)


def test_basin_stability_of_a_bistable_system() -> None:
    """dx/dt = x - x^3 has attractors at -1 and +1 separated at 0.  For x(0)
    uniform on [-1, 2] the basin stability of +1 is exactly 2/3."""

    def run(x0: float) -> float:
        x = x0
        for _ in range(2_000):
            x += 0.01 * (x - x ** 3)
        return x

    bs = ex.basin_stability(run, lambda rng: rng.uniform(-1, 2), lambda x: x > 0.9,
                            n=3_000, seed=1)
    assert abs(bs.estimate - 2 / 3) < 4 * bs.standard_error
    assert bs.interval[0] < 2 / 3 < bs.interval[1]
    assert bs.standard_error == pytest.approx(math.sqrt(2 / 9 / 3_000), rel=0.05)


def test_basin_stability_of_threshold_cascade_on_complete_graph() -> None:
    """On a complete graph of 101 nodes with threshold 0.295 every inactive
    node sees k/100 active neighbours, so the cascade is total exactly when
    k >= 30 seeds are active and does not move otherwise."""
    g = unde.graphs.complete(101)
    kw = dict(params={"phi": 0.295}, scalar="cascade_size", threshold=1.0, n=50, seed=3)
    assert ex.model_basin_stability("PM-020", g, initial_count=29, **kw).estimate == 0.0  # type: ignore[arg-type]
    assert ex.model_basin_stability("PM-020", g, initial_count=30, **kw).estimate == 1.0  # type: ignore[arg-type]
    bs = ex.model_basin_stability("PM-020", g, {"phi": 0.295}, initial_count=(1, 60),
                                  threshold=1.0, n=2_000, seed=4)
    assert abs(bs.estimate - 31 / 60) < 4 * bs.standard_error
    assert "between 1 and 60" in bs.description


# ------------------------------------------------------------------ splitting
def _hit_before_zero(start: int, level: int, ratio: list[float]) -> float:
    """Birth-death chain: probability of reaching ``level`` before 0 from
    ``start``, where ratio[j] = (down rate)/(up rate) in state j."""
    rho = [1.0]
    for j in range(1, level):
        rho.append(rho[-1] * ratio[j])
    return sum(rho[:start]) / sum(rho)


def test_splitting_on_gamblers_ruin() -> None:
    """Random walk, up with probability 0.3: P(reach 12 before 0 from 1) is
    (1 - r) / (1 - r^12) with r = 7/3, about 5.1e-5."""
    exact = (1 - 7 / 3) / (1 - (7 / 3) ** 12)

    def start(seed: int) -> dict[str, object]:
        return {"x": 1, "rng": np.random.default_rng(seed)}

    def run_to(s: dict[str, object], level: float) -> bool:
        rng: np.random.Generator = s["rng"]  # type: ignore[assignment]
        x: int = s["x"]  # type: ignore[assignment]
        while 0 < x < level:
            x += 1 if rng.random() < 0.3 else -1
        s["x"] = x
        return x >= level

    def clone(s: dict[str, object], seed: int) -> dict[str, object]:
        return {"x": s["x"], "rng": np.random.default_rng(seed)}

    res = ex.multilevel_splitting(start, run_to, clone, [2, 4, 6, 8, 10, 12], n=400, repeats=12,
                                  seed=5)
    assert abs(res.probability - exact) < 4 * res.standard_error
    assert res.relative_error < 0.25
    assert res.n_trajectories <= 6 * 400 * 12  # brute force would need ~ 100/p = 2e6 runs


SIS = dict(beta=0.02, mu=1.0)
N_SIS = 30
RATIO = [0.0] + [SIS["mu"] / (SIS["beta"] * (N_SIS - j)) for j in range(1, N_SIS)]


def test_clone_continues_with_the_same_law() -> None:
    """SIS on a complete graph is a birth-death chain in the number infected.
    Clones of a state with 5 infected must reach 9 before extinction with the
    exact probability."""
    engine = ENGINES["E1"]
    g = unde.graphs.complete(N_SIS)
    compiled = engine.compile(unde.models.get("SIS"), g, dict(SIS))
    stop = StopSpec(max_steps=10**7)
    for seed in range(1000):
        s = engine.initialise(compiled, InitSpec(count=1), seed)
        if engine.advance(s, stop, level=("I", 5)) == "level":  # type: ignore[call-arg]
            break
    assert int(s.arrays["counts"][1]) == 5
    hits = 0
    trials = 4_000
    for k in range(trials):
        c = engine.clone(s, 10_000 + k)  # type: ignore[attr-defined]
        hits += engine.advance(c, stop, level=("I", 9)) == "level"  # type: ignore[call-arg]
    exact = _hit_before_zero(5, 9, RATIO)
    assert abs(hits / trials - exact) < 4 * math.sqrt(exact * (1 - exact) / trials)


def test_splitting_matches_exact_rare_probability_for_sis() -> None:
    exact = _hit_before_zero(1, 14, RATIO)
    assert 1e-6 < exact < 1e-4  # genuinely rare
    g = unde.graphs.complete(N_SIS)
    res = ex.model_rare_event("SIS", g, SIS, target=14, n=500, repeats=12, seed=6)
    assert abs(res.probability - exact) < 4 * res.standard_error
    assert res.relative_error < 0.25


def test_splitting_matches_brute_force_on_a_moderately_rare_event() -> None:
    """Same quantity two ways on a sparse random graph, where no formula is
    available: the peak number infected in an SIR outbreak reaching a level."""
    g = unde.graphs.erdos_renyi(400, 6.0, seed=7)
    params = dict(beta=0.18, gamma=1.0)
    target = 25
    ens = unde.ensemble("SIR", g, params, n=200_000, initial=1, seed=8)
    brute = ex.proportion(ens.scalars["peak_I"] >= target)
    assert 2e-4 < brute.estimate < 2e-2, brute.estimate
    res = ex.model_rare_event("SIR", g, params, target=target, n=600, repeats=12, seed=9)
    err = math.hypot(res.standard_error, brute.standard_error)
    assert abs(res.probability - brute.estimate) < 4 * err
    assert res.n_trajectories < 200_000 / 3


def test_splitting_reports_where_it_stalled() -> None:
    """Levels too far apart for the effort: the estimate is 0 and says why."""
    g = unde.graphs.complete(N_SIS)
    res = ex.model_rare_event("SIS", g, SIS, target=25, levels=[25], n=50, repeats=2, seed=1)
    assert res.probability == 0.0 and res.stalled_at == 25
    ok = ex.model_rare_event("SIS", g, SIS, target=5, n=200, repeats=3, seed=1)
    assert ok.probability > 0 and ok.stalled_at is None


def test_splitting_rejects_other_engines() -> None:
    with pytest.raises(ValueError, match="engine E1"):
        ex.model_rare_event("PM-020", unde.graphs.complete(20), target=10)


def test_discrete_sampler_terminates_for_very_heavy_tails() -> None:
    """With an exponent close to 1 a large sample contains draws above 2**53,
    where neighbouring floating-point numbers are 2 or more apart.  The
    bisection used to loop for ever there (found while fitting sandpile
    avalanche sizes, exponent 1.27).  The sample must come back, with the
    survival function of the law: P(X >= 10) = zeta(a, 10) / zeta(a, 1)."""
    from scipy import special

    rng = np.random.default_rng(0)
    x = ex.sample_power_law(1.27, 1.0, 40_000, rng, discrete=True)
    assert x.size == 40_000 and x.min() == 1.0 and x.max() > 2.0**53
    p10 = float(special.zeta(1.27, 10) / special.zeta(1.27, 1))
    se = np.sqrt(p10 * (1 - p10) / x.size)
    assert abs(np.mean(x >= 10) - p10) < 4 * se
