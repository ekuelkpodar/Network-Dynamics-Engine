"""Verification of PM-164 Renewal-equation epidemic (delayed-offspring rule of
engine E5 with a gamma generation time).

Source: Fraser, 'Estimating individual and household reproduction numbers in
an emerging epidemic', PLoS ONE 2(8), e758 (2007).  Someone infected a time
tau ago infects others at rate beta(t, tau) = R(t) w(tau) (Eq. 6), so the mean
incidence obeys the renewal equation I(t) = integral of beta(t, tau)
I(t - tau) d tau (Eq. 1).

Checks: a number published in the source (R = 1.74 for r = 0.20 per day), the
renewal equation solved numerically by a separate routine, the growth rate of
Eq. 12, the exact distribution of outbreak sizes below the threshold, and the
source's Eqs. 8, 9 and 10.
"""

from __future__ import annotations

from math import exp, lgamma, log, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import integrate, stats

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

MODEL = "PM-164"
MEAN, SD = 2.85, 0.93  # the source's generation time for influenza, in days
SHAPE, SCALE = (MEAN / SD) ** 2, SD * SD / MEAN


def _counts(params: dict[str, Any], runs: int, max_time: float | None = None) -> NDArray[np.int64]:
    """Number of infections in each of ``runs`` realisations (seeds 0, 1, ...),
    which all end by themselves or at the time limit."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(params))
    out = np.empty(runs, np.int64)
    for s in range(runs):
        state = engine.initialise(compiled, InitSpec(), s)
        assert engine.advance(state, StopSpec(max_time=max_time)) in ("absorbed", "time-limit")
        out[s] = state.data["n"]
    return out


def test_published_reproduction_number_for_the_1918_growth_rate() -> None:
    """Results: with the gamma generation time (mean 2.85 days, standard
    deviation 0.93 days) and the growth rate r = 0.20 per day, 'the estimated
    individual reproduction number is R = 1.74'.  Eq. 12 is integrated
    numerically here, separately from the closed form in the package."""
    laplace, _ = integrate.quad(lambda s: stats.gamma.pdf(s, SHAPE, scale=SCALE) * exp(-0.20 * s), 0, np.inf)
    assert round(1.0 / laplace, 2) == 1.74
    r_closed = analytic.renewal_reproduction_number(0.20, MEAN, SD)
    assert abs(r_closed - 1.0 / laplace) < 1e-9
    assert abs(analytic.renewal_growth_rate(r_closed, MEAN, SD) - 0.20) < 1e-12
    # the model's default is the published value
    assert models.get(MODEL).param("R").default == 1.74


def _renewal_mean_count(rate: float, horizon: float, dt: float = 0.005) -> float:
    """Expected number of infections up to ``horizon`` from one index case:
    the solution of m(t) = 1 + R integral_0^t w(s) m(t - s) ds, by the
    trapezoidal rule on a grid (w(0) = 0 for a gamma shape above 1)."""
    n = round(horizon / dt)
    w = stats.gamma.pdf(np.arange(n + 1) * dt, SHAPE, scale=SCALE)
    m = np.ones(n + 1)
    for i in range(1, n + 1):
        # trapezoid over s = 0 .. i dt; the s = 0 term has w(0) = 0
        m[i] = 1.0 + rate * dt * (float(np.dot(w[1:i], m[i - 1:0:-1])) + 0.5 * w[i] * m[0])
    return float(m[n])


def test_mean_cumulative_incidence_solves_the_renewal_equation() -> None:
    """The mean number of infections by time T from one index case equals the
    solution of the integrated renewal equation (Eq. 1 with beta = R w)."""
    horizon, runs = 12.0, 4000
    expected = _renewal_mean_count(1.74, horizon)
    counts = _counts({}, runs, max_time=horizon).astype(np.float64)
    error = counts.std(ddof=1) / sqrt(runs)
    assert abs(counts.mean() - expected) < 4.0 * error, (counts.mean(), expected, error)
    assert error < 0.05 * expected  # the comparison is informative


def test_growth_rate_of_simulated_incidence_matches_eq_12() -> None:
    """Started from many cases, daily incidence grows as exp(r t) with the r
    that Eq. 12 pairs with R (0.2 per day for the default R, as in the
    source's Fig. 4, where the regression of simulated incidence gave 0.19)."""
    r_expected = analytic.renewal_growth_rate(1.74, MEAN, SD)
    slopes = []
    for seed in range(8):
        run = simulate(MODEL, None, {"seeds": 100}, seed=seed, max_time=32.0, max_steps=2_000_000)
        assert run.stop_reason == "time-limit"
        daily = np.histogram(run.events["t"], bins=np.arange(0.0, 33.0))[0]
        days = np.arange(15, 32)  # after the synchronised first generations have mixed
        slopes.append(stats.linregress(days + 0.5, np.log(daily[days])).slope)
    mean, error = float(np.mean(slopes)), float(np.std(slopes, ddof=1) / sqrt(len(slopes)))
    assert abs(mean - r_expected) < 4.0 * error, (mean, r_expected, error)
    assert abs(mean - 0.20) < 0.01


def _borel(n: int, rate: float) -> float:
    """P(an outbreak from one case has n cases in total) when each case has a
    Poisson(rate) number of direct successors (the Borel distribution)."""
    return exp(-rate * n + (n - 1) * log(rate * n) - lgamma(n + 1))


def test_outbreak_sizes_below_threshold_follow_the_exact_distribution() -> None:
    """With R < 1 every outbreak ends.  Each case has a Poisson(R) number of
    direct successors whatever the delays, so the total size from one index
    case has the Borel distribution with mean 1 / (1 - R)."""
    rate, runs = 0.6, 6000
    sizes = _counts({"R": rate}, runs)
    assert simulate(MODEL, None, {"R": rate}, seed=1).stop_reason == "absorbed"
    probs = np.array([_borel(n, rate) for n in range(1, 8)])
    observed = np.array([np.count_nonzero(sizes == n) for n in range(1, 8)] + [np.count_nonzero(sizes > 7)])
    expected = runs * np.append(probs, 1.0 - probs.sum())
    assert stats.chisquare(observed, expected).pvalue > 1e-3
    error = sizes.std(ddof=1) / sqrt(runs)
    assert abs(sizes.mean() - 1.0 / (1.0 - rate)) < 4.0 * error


def test_case_reproduction_number_across_a_step_change() -> None:
    """When transmission is cut at time t_I, someone infected at t < t_I
    infects R_c(t) = integral of R(t + s) w(s) ds people on average (Eq. 8):
    part of their infectious period falls before the cut and part after.  The
    direct successors of the index case (infected at 0) are counted."""
    rate, factor, cut = 3.0, 0.2, 3.0
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    params = spec.resolve_params({"R": rate, "change_factor": factor, "change_time": cut})
    compiled = engine.compile(spec, NoGraph(), params)
    runs = 20000
    early = np.empty(runs)
    late = np.empty(runs)
    for s in range(runs):
        state = engine.initialise(compiled, InitSpec(), s)
        when = np.asarray(state.data["queue"])
        early[s] = np.count_nonzero(when < cut)
        late[s] = when.size - early[s]
    before = stats.gamma.cdf(cut, SHAPE, scale=SCALE)
    # Eq. 8 by numerical integration, separately from the closed form
    eq8 = (rate * integrate.quad(lambda s: stats.gamma.pdf(s, SHAPE, scale=SCALE), 0, cut)[0]
           + rate * factor * integrate.quad(lambda s: stats.gamma.pdf(s, SHAPE, scale=SCALE), cut, np.inf)[0])
    assert abs(analytic.renewal_case_reproduction_number(0.0, rate, factor, cut, MEAN, SD) - eq8) < 1e-7
    for counts, mean in ((early, rate * before), (late, rate * factor * (1.0 - before))):
        # Poisson counts: variance equal to the mean
        assert abs(counts.mean() - mean) < 4.0 * sqrt(mean / runs)
        assert abs(counts.var(ddof=1) - mean) < 0.05 * mean + 0.01
    assert abs((early + late).mean() - eq8) < 4.0 * sqrt(eq8 / runs)
    # after the cut the case and instantaneous numbers agree
    assert analytic.renewal_case_reproduction_number(cut, rate, factor, cut, MEAN, SD) == rate * factor


def test_estimators_of_eqs_9_and_10_on_exponential_incidence() -> None:
    """Eq. 9: R(t_i) = I_i / sum_j w_j I_(i-j); Eq. 10: R_c(t_i) = sum_j
    I_(i+j) w_j / sum_k I_(i+j-k) w_k.  A hand-computed case, and incidence
    growing as exp(r i), for which both equal 1 / sum_j w_j exp(-r j) (the
    discrete form of Eq. 12) once the history is long enough."""
    r9 = analytic.instantaneous_reproduction_numbers([1.0, 2.0, 4.0], [0.0, 1.0])
    assert np.isnan(r9[0]) and r9[1:].tolist() == [2.0, 2.0]
    r10 = analytic.case_reproduction_numbers([1.0, 2.0, 4.0], [0.0, 1.0])
    assert r10[:2].tolist() == [2.0, 2.0] and np.isnan(r10[2])
    # I = (3, 1, 2), w = (0.5, 0.25, 0.25): R_2 = 2 / (0.5*2 + 0.25*1 + 0.25*3) = 1
    assert analytic.instantaneous_reproduction_numbers([3.0, 1.0, 2.0], [0.5, 0.25, 0.25])[2] == 1.0

    w = np.array([0.0, 0.1, 0.4, 0.3, 0.2])
    r = 0.15
    incidence = np.exp(r * np.arange(40))
    expected = 1.0 / float(np.dot(w, np.exp(-r * np.arange(w.size))))
    inst = analytic.instantaneous_reproduction_numbers(incidence, w)
    assert np.allclose(inst[w.size - 1:], expected, rtol=1e-12)
    case = analytic.case_reproduction_numbers(incidence, w)
    assert np.allclose(case[w.size - 1:incidence.size - w.size + 1], expected, rtol=1e-12)
    assert np.isnan(case[incidence.size - w.size + 1:]).all()


def test_eq_9_recovers_the_step_change_from_simulated_incidence() -> None:
    """The instantaneous reproduction number estimated by Eq. 9 from simulated
    incidence switches from R to R times the factor at the change time, as the
    source describes for an abrupt reduction of transmission.  Incidence is
    counted in intervals of 0.1 day and w_j is the mass of the generation time
    between j - 1/2 and j + 1/2 intervals (the source does not prescribe a
    discretisation).  Counting in intervals leaves an error of its own, about
    0.6% here, so 1% is allowed on top of the sampling error."""
    width, cut, factor = 0.1, 20.0, 0.5
    edges = (np.arange(0, 121) + 0.5) * width
    cdf = stats.gamma.cdf(np.concatenate([[0.0], edges]), SHAPE, scale=SCALE)
    weights = np.diff(cdf)  # w_0 .. w_120, summing to 1 up to the tail beyond 12 days
    assert abs(weights.sum() - 1.0) < 1e-6
    before, after = [], []
    for seed in range(6):
        run = simulate(MODEL, None, {"seeds": 200, "change_factor": factor, "change_time": cut},
                       seed=seed, max_time=35.0, max_steps=2_000_000)
        incidence = np.histogram(run.events["t"], bins=np.arange(0.0, 35.0 + width / 2, width))[0]
        pressure = np.convolve(incidence, weights)[: incidence.size]
        # pooled over a window: total incidence over total infection pressure (a ratio of sums of Eq. 9)
        early = slice(round(13.0 / width), round(cut / width))
        late = slice(round((cut + 0.5) / width), round(35.0 / width))
        before.append(incidence[early].sum() / pressure[early].sum())
        after.append(incidence[late].sum() / pressure[late].sum())
        # and the estimator of Eq. 9 itself agrees with that pooling where it is defined
        single = analytic.instantaneous_reproduction_numbers(incidence, weights)
        assert np.allclose(single[early] * pressure[early], incidence[early])
    for values, expected in ((before, 1.74), (after, 1.74 * factor)):
        mean, error = float(np.mean(values)), float(np.std(values, ddof=1) / sqrt(len(values)))
        assert abs(mean - expected) < 4.0 * error + 0.01 * expected, (mean, expected, error)


def test_stops_and_limits() -> None:
    """A run stopped at a time limit continues without change of law, a
    growing epidemic stops at the step limit, and the queue of waiting
    infections cannot grow without bound."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params({"seeds": 20}))
    whole = engine.initialise(compiled, InitSpec(), 11)
    assert engine.advance(whole, StopSpec(max_time=15.0)) == "time-limit"
    parts = engine.initialise(compiled, InitSpec(), 11)
    for limit in (4.0, 9.5, 15.0):
        assert engine.advance(parts, StopSpec(max_time=limit)) == "time-limit"
    # the waiting times are drawn when their cause happens, so the event times are identical
    assert whole.data["times"] == parts.data["times"] and whole.time == parts.time == 15.0

    grown = simulate(MODEL, None, {"seeds": 50}, seed=1, max_steps=3000)
    assert grown.stop_reason == "step-limit" and grown.scalars["n_events"] == 3050

    huge = simulate(MODEL, None, {"R": 1e9}, seed=1)
    assert huge.stop_reason == "size-limit" and huge.scalars["n_events"] == 1
