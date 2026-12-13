"""Verification of PM-196 Long-term citation impact model (ageing-attachment
rule of engine E5).

Source: Wang, Song, Barabási, 'Quantifying long-term scientific impact',
Science 342, 127 (2013), read as arXiv:1306.3293v2 (main text and figures).
Cumulative citations follow c(t) = m (exp(lambda Phi((ln t - mu) / sigma)) - 1)
(Eq. 3), which is the solution of dc/dt = lambda (c + m) P(t) with P the
log-normal density of Eq. 1; the model is the counting process with that rate.

Checks: numbers printed in the source (ultimate impacts, the bound c < 8.5,
the curve of Fig. 1E), the mean of the simulated counts against Eq. 3, and the
exact distribution of the counts.
"""

from __future__ import annotations

from math import exp, log, sqrt
from typing import Any

import numpy as np
from scipy import stats
from scipy.special import ndtr

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

MODEL = "PM-196"
FIT = {"fitness": 2.87, "immediacy": 7.38, "longevity": 1.2, "m": 30.0}  # the paper of Fig. 1D-E


def _runs(params: dict[str, Any], runs: int, stops: tuple[float | None, ...] = (None,)) -> list[SteppedState]:
    """Realisations with seeds 0, 1, ..., each advanced through the time limits in turn."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(params))
    out = []
    for s in range(runs):
        state = engine.initialise(compiled, InitSpec(), s)
        for limit in stops:
            why = engine.advance(state, StopSpec(max_time=limit))
            assert why == ("absorbed" if limit is None else "time-limit") or why == "absorbed"
        out.append(state)
    return out


def test_published_ultimate_impacts_follow_from_eq_6() -> None:
    """Eq. 6: c_infinity = m (exp(lambda) - 1) with m = 30.  The source prints
    51.5 for lambda = 1, the bound 8.5 for lambda = 0.25, and for the journal
    fitness values 2.4 and 3.33 (printed to two or three figures) 300 and 812."""
    assert models.get(MODEL).param("m").default == 30.0
    assert abs(analytic.citation_ultimate_impact(1.0) - 51.5) < 0.05
    assert round(analytic.citation_ultimate_impact(0.25), 1) == 8.5
    # the printed fitness is rounded, so the printed impact must lie in the range the rounding allows
    assert analytic.citation_ultimate_impact(2.35) < 300.0 < analytic.citation_ultimate_impact(2.45)
    assert analytic.citation_ultimate_impact(3.325) < 812.0 < analytic.citation_ultimate_impact(3.335)
    assert abs(analytic.citation_ultimate_impact(2.4) / 300.0 - 1.0) < 0.003
    # Eq. 6 is the limit of Eq. 3, whatever mu and sigma
    for mu, sigma in ((7.38, 1.2), (2.0, 0.3)):
        assert abs(float(analytic.citation_curve(1e60, 1.3, mu, sigma, 30.0))
                   - analytic.citation_ultimate_impact(1.3)) < 1e-9
    assert abs(analytic.citation_impact_time(7.38) - exp(7.38)) < 1e-9


def test_curve_of_fig_1e_reaches_about_420_citations_in_30_years() -> None:
    """Fig. 1E shows the fit of Eq. 3 with lambda = 2.87, mu = 7.38,
    sigma = 1.2: the curve passes about 225 citations at 10 years and reaches
    about 420 at 30 years (read from the figure, to about 15 citations), with
    time counted in days."""
    year = 365.25
    by_hand = 30.0 * (exp(2.87 * float(ndtr((log(30 * year) - 7.38) / 1.2))) - 1.0)
    at_30 = float(analytic.citation_curve(30 * year, **{k: v for k, v in FIT.items() if k != "m"}))
    assert abs(at_30 - by_hand) < 1e-9
    assert abs(at_30 - 420.0) < 15.0
    at_10 = float(analytic.citation_curve(10 * year, 2.87, 7.38, 1.2, 30.0))
    assert abs(at_10 - 225.0) < 15.0
    assert float(analytic.citation_curve(0.0, 2.87, 7.38, 1.2, 30.0)) == 0.0


def test_mean_citations_follow_eq_3() -> None:
    """The mean count of the simulated process at several ages is Eq. 3; the
    standard error comes from the exact variance m (e^x - 1) e^x of the count,
    x = lambda Phi."""
    runs = 3000
    ages = (500.0, 1600.0, 5000.0, 20000.0)
    states = _runs(FIT, runs)
    for age in ages:
        counts = np.array([np.searchsorted(s.data["times"], age, side="right") for s in states], np.float64)
        expected = float(analytic.citation_curve(age, **{k: v for k, v in FIT.items() if k != "m"}))
        x = 2.87 * float(ndtr((log(age) - 7.38) / 1.2))
        error = sqrt(30.0 * (exp(x) - 1.0) * exp(x) / runs)
        assert abs(counts.mean() - expected) < 4.0 * error, (age, counts.mean(), expected, error)
    final = np.array([s.data["n"] for s in states], np.float64)
    assert abs(final.mean() - analytic.citation_ultimate_impact(2.87)) < 4.0 * sqrt(30.0 * 16.64 * 17.64 / runs)


def test_counts_follow_the_exact_distribution() -> None:
    """On the clock u = Phi((ln t - mu) / sigma) the rate is lambda (c + m),
    a linear birth process with immigration, so the count at any age is
    negative binomial with m 'successes' and success probability
    exp(-lambda u).  In particular a paper is never cited with probability
    exp(-lambda m)."""
    params = {"fitness": 0.8, "immediacy": 1.0, "longevity": 0.7, "m": 2.5}
    runs = 20000
    states = _runs(params, runs)
    for age in (2.0, 5.0, None):
        if age is None:
            counts = np.array([s.data["n"] for s in states])
            u = 1.0
        else:
            counts = np.array([np.searchsorted(s.data["times"], age, side="right") for s in states])
            u = float(ndtr((log(age) - 1.0) / 0.7))
        top = 12
        reference = stats.nbinom.pmf(np.arange(top), 2.5, exp(-0.8 * u))
        mine = analytic.ageing_attachment_count_pmf(np.arange(top), 1e300 if age is None else age,
                                                    0.8, 1.0, 0.7, 2.5)
        assert np.allclose(mine, reference, rtol=1e-10)
        observed = np.append(np.bincount(counts, minlength=top)[:top], np.count_nonzero(counts >= top))
        expected = runs * np.append(reference, 1.0 - reference.sum())
        assert stats.chisquare(observed, expected).pvalue > 1e-3, age
    never = np.mean([s.data["n"] == 0 for s in states])
    assert abs(never - exp(-0.8 * 2.5)) < 4.0 * sqrt(exp(-2.0) * (1 - exp(-2.0)) / runs)


def test_rescaled_histories_collapse_onto_the_normal_curve() -> None:
    """Eq. 5: with the rescaled time (ln t - mu) / sigma and the rescaled count
    ln(1 + c / m) / lambda, every paper follows the cumulative normal curve.
    Three very different papers; the mean count over runs is rescaled."""
    runs = 3000
    for lam, mu, sigma in ((1.0, 7.0, 1.0), (2.0, 9.0, 1.0), (1.0, 7.0, 0.5)):  # the curves of Fig. 1G
        states = _runs({"fitness": lam, "immediacy": mu, "longevity": sigma, "m": 30.0}, runs)
        for rescaled_time in (-1.0, 0.0, 1.0):
            age = exp(mu + sigma * rescaled_time)
            counts = np.array([np.searchsorted(s.data["times"], age, side="right") for s in states], np.float64)
            x = lam * float(ndtr(rescaled_time))
            error = sqrt(30.0 * (exp(x) - 1.0) * exp(x) / runs)  # of the mean count
            rescaled = log(1.0 + counts.mean() / 30.0) / lam
            # error of the rescaled mean by the delta method
            assert abs(rescaled - float(ndtr(rescaled_time))) < 4.0 * error / (lam * (30.0 + counts.mean()))


def test_run_can_stop_at_a_time_limit_and_continue() -> None:
    """Stopping at time limits and continuing does not change the law of the
    final count, and the reported quantities are consistent."""
    runs = 3000
    paused = _runs(FIT, runs, stops=(800.0, 3000.0, None))
    final = np.array([s.data["n"] for s in paused], np.float64)
    assert abs(final.mean() - analytic.citation_ultimate_impact(2.87)) < 4.0 * sqrt(30.0 * 16.64 * 17.64 / runs)
    whole = np.array([s.data["n"] for s in _runs(FIT, runs)], np.float64)
    assert stats.ks_2samp(final, whole).pvalue > 1e-3

    run = simulate(MODEL, None, {}, seed=2, max_time=1600.0)
    assert run.stop_reason == "time-limit" and run.t[-1] == 1600.0
    assert run.scalars["citations"] == run.events["t"].size and (np.diff(run.events["t"]) > 0).all()
    assert abs(run.scalars["expected_citations"] - float(analytic.citation_curve(1600.0, 2.87, 7.38, 1.2))) < 1e-9
    assert abs(run.scalars["ultimate_impact"] - 30.0 * (exp(2.87) - 1.0)) < 1e-9
    done = simulate(MODEL, None, {}, seed=2)
    assert done.stop_reason == "absorbed" and done.scalars["citations"] >= run.scalars["citations"]
    capped = simulate(MODEL, None, {"fitness": 30.0}, seed=2, max_steps=5000)
    assert capped.stop_reason == "step-limit" and capped.scalars["citations"] == 5000
    assert simulate(MODEL, None, {"fitness": 0.0}, seed=2).scalars["citations"] == 0
