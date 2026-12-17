"""Spatio-temporal self-exciting point process (PM-096): Reinhart, Statist.
Sci. 33, 299-318 (2018), Eq. (2) with the triggering function of Sec. 4.2.

The published cluster size of Fig. 2, closed forms, the time-rescaling
property of the stated intensity, and an independent simulation by thinning
(the source's Algorithm 4) written out here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from unde import analytic
from unde.run.runner import ensemble, simulate


def test_cluster_size_of_fig_2() -> None:
    # Fig. 2: 'a self-exciting process with average total cluster size of 4'; Sec. 2.1: the
    # expected cluster size is 1 / (1 - m).  The default m is 0.75.
    assert analytic.hawkes_cluster_size(0.75) == 4.0
    # Background events of the first 30 time units and all their descendants up to time 60:
    # the delays have mean 1, so hardly any descendant is later than that.
    run = simulate("PM-096", None, {"mu": 40.0}, max_time=60.0, seed=3, max_steps=2_000_000)
    ev = run.events
    root = np.arange(ev["t"].size)
    for i in range(root.size):  # parents come before their offspring
        if ev["parent"][i] >= 0:
            root[i] = root[ev["parent"][i]]
    early = np.flatnonzero((ev["parent"] < 0) & (ev["t"] < 30.0))
    sizes = np.bincount(root, minlength=root.size)[early]
    assert early.size > 1000
    assert abs(sizes.mean() - 4.0) < 4.0 * sizes.std(ddof=1) / math.sqrt(sizes.size)
    # generation sizes follow a geometric progression: the mean number of direct offspring is m
    direct = np.bincount(ev["parent"][ev["parent"] >= 0], minlength=root.size)[ev["t"] < 30.0]
    assert abs(direct.mean() - 0.75) < 4.0 * direct.std(ddof=1) / math.sqrt(direct.size)
    # a Poisson number: variance equal to the mean
    assert direct.var(ddof=1) == pytest.approx(0.75, rel=0.08)


def test_triggering_function_integrates_to_the_mean_offspring() -> None:
    # Eq. (3): m is the integral of g over space and time
    m, omega, sigma = 0.6, 1.7, 0.3
    radial = integrate.quad(lambda r: 2.0 * math.pi * r * float(
        analytic.spatial_hawkes_kernel(r, 0.0, 1.0, m, omega, sigma)), 0.0, 20.0 * sigma)[0]
    in_time = integrate.quad(lambda t: float(analytic.spatial_hawkes_kernel(0.0, 0.0, t, m, omega, sigma)),
                             0.0, 60.0 * omega)[0]
    at_origin = float(analytic.spatial_hawkes_kernel(0.0, 0.0, 1.0, m, omega, sigma))
    # separable: integral = (space integral at t = 1) x (time integral at s = 0) / g(0, 1)
    assert radial * in_time / at_origin == pytest.approx(m, rel=1e-7)
    assert float(analytic.spatial_hawkes_kernel(0.1, 0.2, -1.0, m, omega, sigma)) == 0.0
    # the intensity of Eq. (2): background inside the region plus one term per earlier event
    lam = analytic.spatial_hawkes_intensity(0.5, 0.5, 2.0, [0.5, 0.9], [0.5, 0.5], [1.0, 3.0],
                                            5.0, m, omega, sigma, 1.0, 1.0)
    assert lam == pytest.approx(5.0 + m / (2 * math.pi * omega * sigma ** 2) * math.exp(-1.0 / omega))
    assert analytic.spatial_hawkes_intensity(1.5, 0.5, 0.5, [], [], [], 5.0, m, omega, sigma, 1.0, 1.0) == 0.0


def test_expected_number_of_events() -> None:
    # started empty, the expected rate is rate [1 - m exp(-(1 - m) t / ω)] / (1 - m); its integral
    # is checked against the mean count of many runs, and by numerical integration
    params = {"mu": 20.0, "m": 0.6, "omega": 0.5, "width": 2.0, "height": 0.5}
    until = 4.0
    expected = analytic.spatial_hawkes_expected_events(until, 20.0, 0.6, 0.5)
    numeric = integrate.quad(lambda t: 20.0 * (1 - 0.6 * math.exp(-0.4 * t / 0.5)) / 0.4, 0.0, until)[0]
    assert expected == pytest.approx(numeric, rel=1e-10)
    out = ensemble("PM-096", None, params, n=600, max_time=until, seed=2)
    n = out.scalars["n_events"]
    assert abs(n.mean() - expected) < 4.0 * n.std(ddof=1) / math.sqrt(n.size)
    background = out.scalars["n_background"]
    assert abs(background.mean() - 20.0 * until) < 4.0 * background.std(ddof=1) / math.sqrt(n.size)
    # clustering makes the count more variable than a Poisson count
    assert n.var(ddof=1) > 2.0 * n.mean()
    # the critical case m = 1 is the limit of the formula
    assert analytic.spatial_hawkes_expected_events(3.0, 2.0, 1.0, 0.5) == pytest.approx(
        analytic.spatial_hawkes_expected_events(3.0, 2.0, 1.0 - 1e-7, 0.5), rel=1e-5)


def test_event_times_have_the_stated_intensity() -> None:
    # Integrated over the plane, Eq. (2) gives the rate of events in time
    # rate + sum_i (m / ω) exp(-(t - t_i) / ω).  If the simulated times have this conditional
    # intensity, the increments of the integrated intensity between events are independent
    # exponential variables with mean 1.  The engine does not use this rate to draw events.
    params = {"mu": 30.0, "m": 0.75, "omega": 0.8}
    run = simulate("PM-096", None, params, max_time=60.0, seed=8)
    t = run.events["t"]
    assert t.size > 4000 and np.all(np.diff(t) >= 0)
    gaps = np.diff(analytic.spatial_hawkes_rescaled_times(t, 30.0, 0.75, 0.8), prepend=0.0)
    assert stats.kstest(gaps, "expon").pvalue > 1e-3
    assert abs(np.corrcoef(gaps[:-1], gaps[1:])[0, 1]) < 4.0 / math.sqrt(gaps.size)
    # the wrong parameters are rejected by the same test
    wrong = np.diff(analytic.spatial_hawkes_rescaled_times(t, 30.0, 0.3, 0.8), prepend=0.0)
    assert stats.kstest(wrong, "expon").pvalue < 1e-6
    # the series 'rate' is that rate at the moment of each event (just after it)
    k = 500
    lam = 30.0 + 0.75 / 0.8 * np.exp(-(t[k] - t[:k + 1]) / 0.8).sum()
    assert run.series["rate"][k + 1] == pytest.approx(lam, rel=1e-9)


def test_offspring_follow_the_triggering_function() -> None:
    # normalised, g is the density of an offspring's delay (exponential, mean ω) and displacement
    # (Gaussian, standard deviation σ in each coordinate)
    params = {"mu": 30.0, "m": 0.75, "omega": 0.8, "sigma": 0.05}
    run = simulate("PM-096", None, params, max_time=40.0, seed=4)
    ev = run.events
    child = np.flatnonzero(ev["parent"] >= 0)
    parent = ev["parent"][child]
    assert np.all(ev["generation"][child] == ev["generation"][parent] + 1)
    assert np.all(ev["generation"][ev["parent"] < 0] == 0)
    # delays of the offspring of events early enough for the time limit not to cut them
    early = ev["t"][parent] < 30.0
    delay = (ev["t"][child] - ev["t"][parent])[early]
    assert stats.kstest(delay, stats.expon(0.0, 0.8).cdf).pvalue > 1e-3
    dx, dy = ev["x"][child] - ev["x"][parent], ev["y"][child] - ev["y"][parent]
    assert stats.kstest(dx, stats.norm(0.0, 0.05).cdf).pvalue > 1e-3
    assert stats.kstest(dy, stats.norm(0.0, 0.05).cdf).pvalue > 1e-3
    assert abs(np.corrcoef(dx, dy)[0, 1]) < 4.0 / math.sqrt(dx.size)
    # background events are uniform over the region, and only they are confined to it
    first = ev["parent"] < 0
    assert stats.kstest(ev["x"][first], "uniform").pvalue > 1e-3
    assert stats.kstest(ev["y"][first], "uniform").pvalue > 1e-3
    inside = (ev["x"] >= 0) & (ev["x"] <= 1) & (ev["y"] >= 0) & (ev["y"] <= 1)
    assert inside[first].all() and not inside.all()
    assert run.scalars["n_inside"] == int(inside.sum())


def _by_thinning(rng: np.random.Generator, until: float, mu: float, m: float, omega: float,
                 sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The source's Algorithm 4 on the whole plane: the next time is found by
    thinning with the intensity integrated over space, lambda_X(t) = nu_0 +
    sum_j nu_j(t), nu_j(t) = (m / omega) exp(-(t - t_j) / omega); the event is
    then given to the background (probability nu_0 / lambda_X) or to an earlier
    event j (probability nu_j / lambda_X) and placed accordingly.  The region
    is the unit square; offspring outside it are kept (no step 9)."""
    ts: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    t = 0.0
    while True:
        past = np.asarray(ts)
        bound = mu + (m / omega) * np.exp(-(t - past) / omega).sum()  # the intensity only decays
        t += rng.exponential(1.0 / bound)
        if t > until:
            break
        nu = (m / omega) * np.exp(-(t - past) / omega)
        lam = mu + nu.sum()
        if rng.random() * bound > lam:
            continue
        u = rng.random() * lam
        if u < mu:
            x, y = rng.random(), rng.random()
        else:
            j = int(np.searchsorted(np.cumsum(nu), u - mu, side="right"))
            j = min(j, past.size - 1)
            x, y = xs[j] + rng.normal(0.0, sigma), ys[j] + rng.normal(0.0, sigma)
        ts.append(t)
        xs.append(x)
        ys.append(y)
    return np.asarray(ts), np.asarray(xs), np.asarray(ys)


def _summary(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Number of events, number inside the unit square, and number of pairs of
    events less than 0.06 apart in space and 0.5 apart in time."""
    inside = (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
    close = ((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2 < 0.06 ** 2)
    soon = np.abs(t[:, None] - t[None, :]) < 0.5
    return float(t.size), float(inside.sum()), float((np.triu(close & soon, 1)).sum())


def test_agrees_with_simulation_by_thinning() -> None:
    # two different constructions of the same process: clusters (the engine, Algorithm 5) and
    # thinning of the conditional intensity (Algorithm 4, above)
    mu, m, omega, sigma, until = 12.0, 0.7, 0.6, 0.03, 3.0
    rng = np.random.default_rng(5)
    runs = 300
    thinned = np.array([_summary(*_by_thinning(rng, until, mu, m, omega, sigma)) for _ in range(runs)])
    engine = []
    for k in range(runs):
        ev = simulate("PM-096", None, {"mu": mu, "m": m, "omega": omega, "sigma": sigma},
                      max_time=until, seed=21, realisation=k).events
        engine.append(_summary(ev["t"], ev["x"], ev["y"]))
    ours = np.array(engine)
    for col in range(3):
        a, b = ours[:, col], thinned[:, col]
        se = math.sqrt(a.var(ddof=1) / runs + b.var(ddof=1) / runs)
        assert abs(a.mean() - b.mean()) < 4.0 * se
        # the whole distribution, not only the mean
        assert stats.ks_2samp(a, b).pvalue > 1e-3
    # the statistic of close pairs does tell a clustered process from an unclustered one: the
    # same number of events placed independently and uniformly in the square and in time would
    # give n^2 / 2 pairs, of which a share pi 0.06^2 is close in space (less at the border) and
    # a share 1 - (1 - 0.5 / until)^2 close in time
    unclustered = (ours[:, 0].mean() ** 2 / 2) * (math.pi * 0.06 ** 2) * (1 - (1 - 0.5 / until) ** 2)
    assert ours[:, 2].mean() > 2.0 * unclustered


def test_limits_end_a_run() -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-096", None)
    run = simulate("PM-096", None, max_time=2.0, seed=1)
    assert run.stop_reason == "time-limit" and run.t[-1] == 2.0
    assert run.series["events"][-1] == run.scalars["n_events"] == run.events["t"].size
    assert np.all(run.series["background"] + run.series["triggered"] == run.series["events"])
    short = simulate("PM-096", None, max_time=2.0, seed=1, max_steps=25)
    assert short.stop_reason == "step-limit" and short.scalars["n_events"] == 25
    assert np.array_equal(short.events["t"], run.events["t"][:25])
    # above m = 1 the events multiply; the run stops at a limit instead of growing for ever
    burst = simulate("PM-096", None, {"m": 3.0, "omega": 0.01}, max_time=1000.0, seed=1, max_steps=20_000)
    assert burst.stop_reason == "step-limit" and burst.scalars["n_events"] == 20_000
    from unde.engines import engine_for
    from unde.models import get

    spec = get("PM-096")
    engine = engine_for("E5", spec.rule)
    saved = engine.pending_limit
    try:
        engine.pending_limit = 500
        capped = simulate("PM-096", None, {"m": 3.0, "omega": 0.01}, max_time=1000.0, seed=1)
    finally:
        engine.pending_limit = saved
    assert capped.stop_reason == "size-limit"
    # no background and nothing to set events off: an empty run
    empty = simulate("PM-096", None, {"mu": 0.0}, max_time=5.0, seed=1)
    assert empty.scalars["n_events"] == 0 and empty.stop_reason == "time-limit"
    with pytest.raises(ValueError, match="greater than 0"):
        simulate("PM-096", None, {"sigma": 0.0}, max_time=1.0)
