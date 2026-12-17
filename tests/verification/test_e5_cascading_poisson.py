"""Verification of PM-228 Cascading Poisson activity model (cascading-poisson
rule of engine E5).

Source: Malmgren, Stouffer, Motter, Amaral, 'A Poissonian explanation for
heavy tails in e-mail communication', Proc. Natl. Acad. Sci. USA 105, 18153
(2008), read as arXiv:0901.0585v1.  Primary events come from a Poisson process
with the weekly-periodic rate rho(t) = N_w p_d(t) p_w(t) (Eq. 1); each starts
an active interval of N_a further events at rate rho_a, during which the
primary process is switched off.

The source's own results are fits to e-mail records that are not available, so
the checks here are exact properties of the process it defines.
"""

from __future__ import annotations

from math import sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.e5_activity import CascadingPoissonEngine, next_periodic_event, weekly_rate
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

Floats = NDArray[np.float64]

MODEL = "PM-228"
WEEK = 168.0
FLAT = {"weekly": [1.0] * 7, "daily": [1.0]}


def _bursts(t: Floats, primary: NDArray[np.bool_]) -> tuple[NDArray[np.int64], Floats, Floats]:
    """Sizes of the completed active intervals (further events after each
    primary event), the gaps inside them, and the time each one lasted."""
    starts = np.flatnonzero(primary)
    sizes = np.diff(starts) - 1
    inside = ~primary[1:]
    gaps = np.diff(t)[inside]
    lasted = t[starts[1:] - 1] - t[starts[:-1]]
    return sizes.astype(np.int64), gaps[: int(sizes.sum())], lasted


def test_primary_events_alone_are_a_poisson_process_with_the_weekly_profile() -> None:
    """With no further events (N_a = 0 always) the process is the primary
    process alone: the number of events in each division of the week is
    Poisson with mean N_w p_w p_d per week (Eq. 1), and the weekly totals are
    Poisson with mean N_w."""
    weekly = np.array([1.0, 4.0, 3.0, 5.0, 2.0, 4.0, 0.0])
    daily = np.concatenate([np.zeros(14), np.arange(1.0, 21.0), np.zeros(14)])  # 48 half hours
    n_w, weeks = 40.0, 500
    r = simulate(MODEL, None, {"per_week": n_w, "weekly": weekly.tolist(), "daily": daily.tolist(),
                               "burst_sizes": [1.0]}, seed=3, max_time=weeks * WEEK)
    t = r.events["t"]
    assert r.events["primary"].all() and r.stop_reason == "time-limit"
    division = np.floor(np.mod(t, WEEK) / 0.5).astype(np.int64)
    counts = np.bincount(division, minlength=7 * 48).astype(np.float64)
    expected = weeks * n_w * np.outer(weekly / weekly.sum(), daily / daily.sum()).ravel()
    assert np.all(counts[expected == 0] == 0)
    live = expected > 0
    chi2 = float(((counts - expected)[live] ** 2 / expected[live]).sum())
    dof = int(live.sum())
    assert abs(chi2 - dof) < 4 * sqrt(2 * dof), (chi2, dof)
    per_week = np.bincount(np.floor(t / WEEK).astype(np.int64), minlength=weeks)
    assert abs(per_week.mean() - n_w) < 4 * sqrt(n_w / weeks)
    # a Poisson count has variance equal to its mean; the ratio has standard error sqrt(2 / (weeks - 1))
    assert abs(per_week.var(ddof=1) / per_week.mean() - 1.0) < 4 * sqrt(2.0 / (weeks - 1))


def test_next_event_sampler_inverts_the_integrated_rate() -> None:
    """The time returned for a unit-exponential draw e is the time at which
    the rate, integrated from the present, reaches e.  The integral is redone
    here by summing rate x overlap over the divisions of the weeks crossed."""
    rng = np.random.default_rng(7)
    weekly = rng.random(7)
    weekly[2] = 0.0
    daily = rng.random(24)
    daily[:6] = 0.0
    rate, width = weekly_rate(31.0, weekly, daily)
    assert width == 1.0 and abs(float(rate.sum()) * width - 31.0) < 1e-12
    cum = np.concatenate([[0.0], np.cumsum(rate * width)])

    def integral(t0: float, t1: float) -> float:
        edges = np.arange(np.floor(t0 / width), np.ceil(t1 / width) + 1) * width
        lo, hi = np.maximum(edges[:-1], t0), np.minimum(edges[1:], t1)
        b = np.mod(np.round(edges[:-1] / width).astype(np.int64), rate.size)
        return float(np.sum(rate[b] * np.clip(hi - lo, 0.0, None)))

    for _ in range(400):
        t0 = float(rng.uniform(0.0, 5 * WEEK))
        e = float(rng.exponential(rng.choice([0.01, 1.0, 40.0, 200.0])))
        t1 = next_periodic_event(t0, cum, rate, width, e)
        assert t1 > t0
        assert abs(integral(t0, t1) - e) < 1e-8 * max(1.0, e)
        # the event falls where the rate is positive
        assert rate[int(np.mod(t1, WEEK) / width) % rate.size] > 0.0


def test_burst_sizes_and_gaps_follow_their_distributions() -> None:
    """The number of further events of an active interval follows p(N_a) and
    the gaps between them are exponential with rate rho_a (the source's
    secondary process), here with the default parameters of the model."""
    spec = models.get(MODEL)
    rho_a = float(spec.param("burst_rate").default)  # type: ignore[arg-type]
    p = np.array([0.1, 0.3, 0.0, 0.4, 0.2])
    r = simulate(MODEL, None, {"burst_sizes": p.tolist()}, seed=13, max_time=1500 * WEEK)
    sizes, gaps, _ = _bursts(r.events["t"], r.events["primary"])
    counts = np.bincount(sizes, minlength=p.size).astype(np.float64)
    assert counts.size == p.size and counts[2] == 0
    live = p > 0
    chi2 = float(((counts - sizes.size * p)[live] ** 2 / (sizes.size * p[live])).sum())
    assert chi2 < stats.chi2.ppf(0.999, int(live.sum()) - 1), chi2
    assert gaps.size > 20_000
    assert stats.kstest(gaps, "expon", args=(0.0, 1.0 / rho_a)).pvalue > 0.001
    assert abs(gaps.mean() * rho_a - 1.0) < 4 / sqrt(gaps.size)


def _busy_run(seed: int, hours: float) -> tuple[Any, dict[str, Any]]:
    """A flat profile with frequent, long active intervals, so that a large
    share of the time is spent inside them."""
    params = {"per_week": 2.0 * WEEK, "burst_rate": 3.0, "burst_sizes": [0.2, 0.3, 0.5], **FLAT}
    return simulate(MODEL, None, params, seed=seed, max_time=hours), params


def test_event_rate_matches_renewal_formula() -> None:
    """With flat profiles the process renews at the end of each active
    interval, and the long-run event rate is (1 + m) / (1 / lam + m / rho_a)
    (renewal reward theorem), well below the lam (1 + m) that would hold if
    the primary process kept running during active intervals."""
    hours, blocks = 30_000.0, 60
    r, p = _busy_run(19, hours)
    exact = analytic.cascading_poisson_event_rate(p["per_week"], p["burst_rate"], p["burst_sizes"])
    lam, m = 2.0, 1.3
    assert abs(exact - (1 + m) / (1 / lam + m / 3.0)) < 1e-12
    per_block = np.histogram(r.events["t"], bins=blocks, range=(0.0, hours))[0] / (hours / blocks)
    se = per_block.std(ddof=1) / sqrt(blocks)
    assert abs(per_block.mean() - exact) < 4 * se
    assert lam * (1 + m) - exact > 100 * se  # the switched-off primary process matters here
    assert abs(r.scalars["events_per_week"] - per_block.mean() * WEEK) < 1e-6 * WEEK


def test_interval_distribution_matches_exact_mixture() -> None:
    """With flat profiles the gaps between successive events are a mixture of
    two exponentials: rate rho_a with weight m / (1 + m) (inside an active
    interval) and rate lam with weight 1 / (1 + m) (waiting for a primary event)."""
    r, p = _busy_run(23, 30_000.0)
    gaps = np.diff(r.events["t"])

    def cdf(x: Any) -> Any:
        return analytic.cascading_poisson_interval_cdf(x, p["per_week"], p["burst_rate"], p["burst_sizes"])

    m = 1.3
    assert abs(float(cdf(0.7)) - (m * (1 - np.exp(-2.1)) + (1 - np.exp(-1.4))) / (1 + m)) < 1e-12
    assert stats.kstest(gaps, cdf).pvalue > 0.001
    assert abs(gaps.mean() - (m / 3.0 + 1 / 2.0) / (1 + m)) < 4 * gaps.std(ddof=1) / sqrt(gaps.size)


def test_no_primary_event_starts_inside_an_active_interval_or_outside_the_profile() -> None:
    """Active intervals do not overlap: primary events arrive at rate lam per
    hour of time spent outside active intervals, not per hour of total time.
    And with the default profile (weekdays, 9:00 to 17:00) no active interval
    starts at night or at the weekend, though its further events may run on."""
    hours = 30_000.0
    r, _ = _busy_run(29, hours)
    t, primary = r.events["t"], r.events["primary"]
    _, _, lasted = _bursts(t, primary)
    starts = np.flatnonzero(primary)
    n = starts.size - 1  # primary events after the first, each preceded by a wait outside an interval
    idle = float(t[starts[-1]] - t[starts[0]] - lasted.sum())
    assert abs(n / idle - 2.0) < 4 * 2.0 / sqrt(n)  # n exponential waits of rate 2: relative error 1 / sqrt(n)
    assert n / (t[starts[-1]] - t[starts[0]]) < 1.2

    r = simulate(MODEL, None, {"burst_rate": 0.5}, seed=31, max_time=400 * WEEK)
    t, primary = r.events["t"], r.events["primary"]
    day, hour = np.floor(np.mod(t, WEEK) / 24.0), np.mod(t, 24.0)
    working = (day >= 1) & (day <= 5) & (hour >= 9.0) & (hour < 17.0)
    assert working[primary].all()
    assert not working[~primary].all()  # slow further events do run past 17:00

    # N_w is the number of active intervals per week only if no time is spent inside them (the
    # source's footnote to Eq. 1).  With the defaults a working hour starts 15 / 40 of them and an
    # interval lasts 0.8 / 3.8 hours on average, during which none can start: at most 15 a week,
    # and at least the renewal value 1 / (40 / 15 + 0.8 / 3.8) per working hour (an interval that
    # runs past 17:00 costs less than its length)
    weeks = 1000
    per_week = simulate(MODEL, None, seed=37, max_time=weeks * WEEK).scalars["n_active_intervals"] / weeks
    renewal = 40.0 / (40.0 / 15.0 + 0.8 / 3.8)
    assert 13.8 < renewal < 14.0
    assert renewal - 4 * sqrt(15.0 / weeks) < per_week < 15.0 - 4 * sqrt(15.0 / weeks)


def test_run_continued_past_a_time_limit_has_the_same_law() -> None:
    """Stopping at a time limit and continuing gives the same process as an
    uninterrupted run: the counts of events up to the final time agree in mean
    and variance over many runs."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    assert isinstance(engine, CascadingPoissonEngine)
    params = spec.resolve_params({"per_week": 2.0 * WEEK, "burst_rate": 3.0, "burst_sizes": [0.2, 0.3, 0.5],
                                  **FLAT})
    compiled = engine.compile(spec, NoGraph(), params)
    whole, split = [], []
    for seed in range(1500):
        a = engine.initialise(compiled, InitSpec(), seed)
        assert engine.advance(a, StopSpec(max_time=20.0)) == "time-limit"
        whole.append(engine.scalars(a)["n_events"])
        b = engine.initialise(compiled, InitSpec(), 10_000 + seed)
        for limit in (0.4, 3.0, 3.1, 11.0, 20.0):
            assert engine.advance(b, StopSpec(max_time=limit)) == "time-limit"
            assert b.time == limit
        split.append(engine.scalars(b)["n_events"])
    w, s = np.asarray(whole, np.float64), np.asarray(split, np.float64)
    assert abs(w.mean() - s.mean()) < 4 * sqrt((w.var() + s.var()) / w.size)
    # ratio of two independent sample variances of nearly normal counts: standard error sqrt(4 / n)
    assert abs(w.var() / s.var() - 1.0) < 4 * sqrt(4.0 / w.size), (w.var(), s.var())
