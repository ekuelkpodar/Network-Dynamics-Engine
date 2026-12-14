"""Epidemic-type aftershock model (PM-098): Ogata, J. Amer. Statist. Assoc.
83, 9-27 (1988), Eq. (17) with the response function of Eq. (14).

The printed parameter estimates, the conditional intensity written out
independently here, the time-change property of the source's Sec. 3.3 (the
transformed shock times form a Poisson process of rate 1), the expected
number of shocks from a renewal equation, and the magnitude-frequency law.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import integrate, stats

from unde import analytic, models
from unde.engines import engine_for
from unde.engines.e5_marked import MarkedHawkesEngine
from unde.run.runner import ensemble, simulate

DAYS = 35064.0  # 1 January 1885 to 31 December 1980, the span of the source's data


def _intensity(t: float, times: np.ndarray, mags: np.ndarray, mu: float, k: float, c: float, p: float,
               beta: float, ref: float) -> float:
    """Eq. (17) with Eq. (14), term by term."""
    total = mu
    for ti, mi in zip(times, mags, strict=True):
        if ti < t:
            total += k * math.exp(beta * (mi - ref)) / (t - ti + c) ** p
    return total


def _compensator(t: float, times: np.ndarray, mags: np.ndarray, mu: float, k: float, c: float, p: float,
                 beta: float, ref: float) -> float:
    """Eq. (25): the integral of the intensity from 0 to t, term by term."""
    total = mu * t
    for ti, mi in zip(times, mags, strict=True):
        if ti < t:
            lag = t - ti
            if p == 1.0:
                part = math.log((lag + c) / c)
            else:
                part = ((lag + c) ** (1.0 - p) - c ** (1.0 - p)) / (1.0 - p)
            total += k * math.exp(beta * (mi - ref)) * part
    return total


def test_defaults_are_the_estimates_of_table_3() -> None:
    spec = models.get("PM-098")
    values = {p.name: p.default for p in spec.params}
    # Table 3, 'Estimated Parameters of the Best Model (M_r = 6.0)'
    assert values == {"mu": 0.00536, "K": 0.017284, "c": 0.01959, "p": 1.0, "beta": 1.61385,
                      "b": 1.0, "M_r": 6.0}
    # b is not printed.  Sec. 4 gives counts among the 483 shocks of the data: 47 with M >= 7.0,
    # 19 with M >= 7.4 and 6 with M >= 7.7.  The law 10^(-b (M - 6)) with b = 1 gives these
    # shares within the scatter of a count of that size.
    for magnitude, count in ((7.0, 47), (7.4, 19), (7.7, 6)):
        share = 10.0 ** -(magnitude - 6.0)
        assert abs(count - 483 * share) < 2.5 * math.sqrt(483 * share * (1.0 - share))


def test_intensity_and_its_integral() -> None:
    times = np.array([1.0, 2.5, 2.6, 7.0])
    mags = np.array([6.0, 7.2, 6.1, 8.0])
    for p in (1.0, 1.3, 0.8):
        args = (0.2, 0.05, 0.1, p, 1.5, 6.0)
        for t in (0.5, 2.55, 6.9, 12.0):
            assert analytic.etas_intensity(t, times, mags, *args) == pytest.approx(
                _intensity(t, times, mags, *args), rel=1e-12)
            assert analytic.etas_compensator(t, times, mags, *args) == pytest.approx(
                _compensator(t, times, mags, *args), rel=1e-12)
        # the compensator is the integral of the intensity (integrated piece by piece)
        edges = [0.0, 1.0, 2.5, 2.6, 7.0, 12.0]
        numeric = 0.0
        for a, b in itertools.pairwise(edges):
            numeric += integrate.quad(lambda s, args=args: _intensity(s, times, mags, *args), a, b,
                                      epsabs=1e-12, epsrel=1e-12)[0]
        assert analytic.etas_compensator(12.0, times, mags, *args) == pytest.approx(numeric, rel=1e-9)
    # one shock of the reference magnitude: the rise just after it is K / c^p (Eq. 14 at t = 0)
    assert analytic.etas_intensity(1.0 + 1e-12, [1.0], [6.0], 0.0, 0.05, 0.1, 1.3, 1.5, 6.0) == pytest.approx(
        0.05 / 0.1 ** 1.3, rel=1e-9)
    # one unit of magnitude multiplies it by exp(beta) (Eq. 16)
    ratio = (analytic.etas_intensity(3.0, [1.0], [7.0], 0.0, 0.05, 0.1, 1.3, 1.5, 6.0)
             / analytic.etas_intensity(3.0, [1.0], [6.0], 0.0, 0.05, 0.1, 1.3, 1.5, 6.0))
    assert ratio == pytest.approx(math.exp(1.5), rel=1e-12)


def test_reported_intensity_is_that_of_eq_17() -> None:
    run = simulate("PM-098", None, {}, max_time=20000.0, seed=4)
    ev = run.events
    assert ev["t"].size > 100 and np.all(np.diff(ev["t"]) > 0)
    args = (0.00536, 0.017284, 0.01959, 1.0, 1.61385, 6.0)
    # at the end of the run, and at every recorded step
    assert run.series["intensity"][-1] == pytest.approx(
        _intensity(20000.0, ev["t"], ev["magnitude"], *args), rel=1e-9)
    for i in (50, len(run.t) // 2, len(run.t) - 2):
        # a step ends at a candidate's time; if it became a shock the intensity is that just after it
        at = float(np.nextafter(run.t[i], np.inf))
        assert run.series["intensity"][i] == pytest.approx(
            _intensity(at, ev["t"], ev["magnitude"], *args), rel=1e-6)
    assert run.scalars["n_events"] == ev["t"].size == run.series["events"][-1]
    assert run.scalars["n_background"] == np.count_nonzero(ev["parent"] < 0)
    assert np.all(ev["parent"] < np.arange(ev["t"].size))  # a cause comes before its effect


@pytest.mark.parametrize(("params", "until", "seed"), [
    ({}, DAYS, 11),
    ({"p": 1.3, "K": 0.03, "c": 0.05, "mu": 0.02}, 20000.0, 12),
    ({"p": 0.9, "K": 0.004, "beta": 1.0, "mu": 0.05}, 8000.0, 13),
])
def test_transformed_times_form_a_poisson_process_of_rate_one(params: dict[str, float], until: float,
                                                              seed: int) -> None:
    # Sec. 3.3: with tau = Lambda(t) of Eq. (25), the transformed shock times are a stationary
    # Poisson process of rate 1, so Y_k = tau_k - tau_{k-1} are independent exponentials with
    # mean 1 and U_k = 1 - exp(-Y_k) are uniform (Eq. 26).
    spec = models.get("PM-098")
    full = spec.resolve_params(params)
    args = tuple(float(full[k]) for k in ("mu", "K", "c", "p", "beta", "M_r"))  # type: ignore[arg-type]
    run = simulate("PM-098", None, params, max_time=until, seed=seed)
    assert run.stop_reason == "time-limit"
    t, m = run.events["t"], run.events["magnitude"]
    assert t.size > 300
    tau = np.array([_compensator(float(x), t, m, *args) for x in t])
    gaps = np.diff(np.concatenate([[0.0], tau]))
    assert stats.kstest(1.0 - np.exp(-gaps), "uniform").pvalue > 0.01
    assert abs(gaps.mean() - 1.0) < 4.0 / math.sqrt(gaps.size)
    # no serial dependence between neighbouring intervals (the source's Fig. 11)
    u = 1.0 - np.exp(-gaps)
    assert abs(float(np.corrcoef(u[:-1], u[1:])[0, 1])) < 4.0 / math.sqrt(u.size)
    # the number of shocks minus the integral of the intensity over the run has mean 0 and
    # variance equal to the expected integral
    total = _compensator(until, t, m, *args)
    assert abs(t.size - total) < 4.0 * math.sqrt(total)


def test_expected_number_of_shocks() -> None:
    # a magnitude effect well below b ln 10, so that the number of shocks has a finite variance
    params = {"mu": 0.05, "K": 0.02, "c": 0.1, "p": 1.2, "beta": 0.8, "b": 1.0}
    until = 400.0
    expected = analytic.etas_expected_events(until, 0.05, 0.02, 0.1, 1.2, 0.8, 1.0, n=4000)
    assert expected == pytest.approx(
        analytic.etas_expected_events(until, 0.05, 0.02, 0.1, 1.2, 0.8, 1.0, n=8000), rel=2e-4)
    out = ensemble("PM-098", None, params, n=3000, max_time=until, seed=3)
    n = out.scalars["n_events"]
    assert expected > 1.2 * 0.05 * until  # aftershocks are a sizeable part
    assert abs(n.mean() - expected) < 4.0 * n.std(ddof=1) / math.sqrt(n.size)
    background = out.scalars["n_background"]
    assert abs(background.mean() - 0.05 * until) < 4.0 * math.sqrt(0.05 * until / n.size)
    assert background.var(ddof=1) == pytest.approx(0.05 * until, rel=0.12)  # a Poisson number
    # p = 1, the source's case
    slow = {"mu": 0.05, "K": 0.01, "c": 0.02, "p": 1.0, "beta": 0.8, "b": 1.0}
    expected = analytic.etas_expected_events(until, 0.05, 0.01, 0.02, 1.0, 0.8, 1.0, n=8000)
    n = ensemble("PM-098", None, slow, n=3000, max_time=until, seed=5).scalars["n_events"]
    assert abs(n.mean() - expected) < 4.0 * n.std(ddof=1) / math.sqrt(n.size)


def test_renewal_equation_against_closed_forms() -> None:
    # no aftershocks: a Poisson process
    assert analytic.etas_expected_events(50.0, 0.3, 0.0, 0.1, 1.2, 1.0, 1.0) == pytest.approx(15.0, rel=1e-12)
    # to first order in K: mu T + mu E[exp(beta (M - M_r))] times the integral over the run of
    # the expected number of direct aftershocks of a background shock at s
    mu, k, c, p, beta, b, until = 0.3, 1e-5, 0.1, 1.2, 1.0, 1.0, 50.0
    first = integrate.quad(lambda s: float(analytic.omori_integral(until - s, k, c, p)), 0.0, until,
                           epsabs=1e-14)[0]
    mean = analytic.etas_mean_productivity(beta, b)
    assert mean == pytest.approx(math.log(10.0) / (math.log(10.0) - 1.0), rel=1e-12)
    got = analytic.etas_expected_events(until, mu, k, c, p, beta, b, n=8000)
    assert got - mu * until == pytest.approx(mu * mean * first, rel=2e-3)
    # Omori integral: Eq. (1) integrated, checked by quadrature, for p below, at and above 1
    for p in (0.7, 1.0, 1.6):
        numeric = integrate.quad(lambda s, p=p: 2.0 / (s + 0.3) ** p, 0.0, 9.0, epsabs=1e-13)[0]
        assert analytic.omori_integral(9.0, 2.0, 0.3, p) == pytest.approx(numeric, rel=1e-10)
    # all time: finite only for p > 1
    assert analytic.etas_branching_ratio(0.02, 0.1, 1.2, 0.8, 1.0) == pytest.approx(
        0.02 * 0.1 ** -0.2 / 0.2 * math.log(10.0) / (math.log(10.0) - 0.8), rel=1e-12)
    assert math.isinf(analytic.etas_branching_ratio(0.017284, 0.01959, 1.0, 1.61385, 1.0))
    assert math.isinf(analytic.etas_mean_productivity(2.4, 1.0))


def test_magnitudes_follow_the_frequency_law() -> None:
    # Eqs. (2)-(3): the share of shocks above M is 10^(-b (M - M_r)), whatever happened before
    run = simulate("PM-098", None, {"b": 0.9, "mu": 0.05}, max_time=30000.0, seed=6)
    t, m = run.events["t"], run.events["magnitude"]
    assert t.size > 1500 and m.min() >= 6.0
    rate = 0.9 * math.log(10.0)
    assert stats.kstest(m - 6.0, "expon", args=(0.0, 1.0 / rate)).pvalue > 0.01
    assert run.scalars["mean_magnitude"] == pytest.approx(float(m.mean()))
    assert run.scalars["largest_magnitude"] == float(m.max()) == run.series["largest magnitude"][-1]
    # magnitudes of background shocks and of aftershocks have the same distribution, and a
    # magnitude does not depend on the time since the previous shock
    aftershock = run.events["parent"] >= 0
    assert stats.ks_2samp(m[aftershock], m[~aftershock]).pvalue > 0.01
    assert abs(stats.spearmanr(np.diff(t), m[1:]).statistic) < 4.0 / math.sqrt(t.size)


def test_larger_shocks_have_more_aftershocks() -> None:
    # Eq. (16): the number of direct aftershocks of a shock of magnitude M within a time w is a
    # Poisson number with mean K exp(beta (M - M_r)) times the integral of Eq. (14) over (0, w)
    params = {"mu": 0.05, "K": 0.02, "c": 0.1, "p": 1.2, "beta": 1.2}
    until, window = 40000.0, 500.0
    run = simulate("PM-098", None, params, max_time=until, seed=8, max_steps=2_000_000)
    assert run.stop_reason == "time-limit"
    t, m, parent = run.events["t"], run.events["magnitude"], run.events["parent"]
    child = parent >= 0
    within = child & (t - t[np.where(child, parent, 0)] <= window)
    direct = np.bincount(parent[within], minlength=t.size)
    early = t < until - window
    base = float(analytic.omori_integral(window, 0.02, 0.1, 1.2))
    for low, high in ((6.0, 6.5), (6.5, 7.0), (7.0, 8.0)):
        sel = early & (m >= low) & (m < high)
        expected = base * np.exp(1.2 * (m[sel] - 6.0))
        assert sel.sum() > 50
        assert abs(direct[sel].sum() - expected.sum()) < 4.0 * math.sqrt(expected.sum())


def test_limits_end_a_run() -> None:
    engine = engine_for("E5", models.get("PM-098").rule)
    assert isinstance(engine, MarkedHawkesEngine) and engine.needs_max_time
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-098", None, {}, seed=1)
    # more than one aftershock per shock over all time: the shocks multiply
    wild = {"K": 0.5, "c": 0.1, "p": 1.5, "beta": 0.5}
    assert analytic.etas_branching_ratio(0.5, 0.1, 1.5, 0.5, 1.0) > 1.0
    assert simulate("PM-098", None, wild, max_time=1e9, max_steps=3000, seed=1).stop_reason == "step-limit"
    saved = engine.event_limit
    try:
        engine.event_limit = 2000
        capped = simulate("PM-098", None, wild, max_time=1e9, seed=1)
    finally:
        engine.event_limit = saved
    assert capped.stop_reason == "size-limit" and capped.scalars["n_events"] == 2000
    for name in ("mu", "c", "p", "b"):
        with pytest.raises(ValueError, match=name):
            simulate("PM-098", None, {name: 0.0}, max_time=10.0, seed=1)
    empty = simulate("PM-098", None, {"mu": 1e-9}, max_time=10.0, seed=1)
    assert empty.scalars["n_events"] == 0 and empty.stop_reason == "time-limit"
