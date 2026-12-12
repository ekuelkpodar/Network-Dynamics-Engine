"""Verification of PM-144 SEISMIC (delayed-offspring rule of engine E5 with
follower counts, the plateau-and-power-law reaction time and the forecast).

Source: Zhao, Erdogdu, He, Rajaraman, Leskovec, 'SEISMIC: a self-exciting
point process model for predicting tweet popularity', KDD 2015, read as
arXiv:1506.02594v1.  Reshares arrive at rate
lambda_t = p_t sum_i n_i phi(t - t_i) (Eq. 1); the infectiousness is estimated
by Eqs. 3 and 5 and the final number of reshares predicted by Eqs. 7 and 8.

The process is simulated with a constant infectiousness, the case of the
source's Proposition 4.1, and equal follower counts for all resharers.  The
checks are the closed forms of the source against numerical integration, the
exact statements of Proposition 4.1 against simulation, and the two identities
that make the estimators of Eqs. 3 and 5 unbiased.  The source's results on
Twitter data are not asserted here (REGISTRY_ISSUES 14.C.4).
"""

from __future__ import annotations

from math import isinf, isnan, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import integrate, stats

from unde import analytic, models, simulate
from unde.engines import engine_for
from unde.engines.e5_popularity import draw_delays
from unde.engines.stepped import SteppedState
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

Floats = NDArray[np.float64]

MODEL = "PM-144"
S0, THETA = 300.0, 0.242  # the source's memory kernel for Twitter (Sec. 5.2)


def _runs(params: dict[str, Any], runs: int, max_time: float | None = None) -> list[SteppedState]:
    """Finished realisations with seeds 0, 1, ..."""
    spec = models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(params))
    out = []
    for s in range(runs):
        state = engine.initialise(compiled, InitSpec(), s)
        assert engine.advance(state, StopSpec(max_time=max_time)) in ("absorbed", "time-limit")
        out.append(state)
    return out


def _history(state: SteppedState) -> tuple[Floats, Floats]:
    """Times and follower counts of a run's posts, the original first."""
    c = state.compiled.data
    times = np.asarray(state.data["times"], np.float64)
    degrees = np.full(times.size, c["weight"])
    degrees[0] = c["first_weight"]
    return times, degrees


def test_memory_kernel_is_normalised_and_matches_eq_9() -> None:
    """Eq. 9: phi(s) = c for s <= s0 and c (s / s0)^-(1 + theta) beyond, with c
    chosen 'to make the integral of phi equal to 1' (Sec. 5.2).  For
    s0 = 300 s and theta = 0.242 that constant is 6.495e-4; the source prints
    6.27e-4, which is not asserted (it gives an integral of 0.965)."""
    c = float(analytic.plateau_power_density(1.0, S0, THETA))
    assert abs(c - THETA / ((1.0 + THETA) * S0)) < 1e-18 and abs(c - 6.495e-4) < 5e-8
    assert float(analytic.plateau_power_density(S0, S0, THETA)) == c
    assert abs(float(analytic.plateau_power_density(3000.0, S0, THETA)) - c * 10.0 ** -(1.0 + THETA)) < 1e-18
    assert float(analytic.plateau_power_density(-1.0, S0, THETA)) == 0.0
    flat, _ = integrate.quad(lambda s: float(analytic.plateau_power_density(s, S0, THETA)), 0.0, S0)
    # substitute s = s0 / v^(1 / theta) so that the heavy tail becomes a finite integral
    tail, _ = integrate.quad(lambda v: float(analytic.plateau_power_density(S0 * v ** (-1.0 / THETA), S0, THETA))
                             * S0 * v ** (-1.0 / THETA - 1.0) / THETA, 0.0, 1.0)
    assert abs(flat + tail - 1.0) < 1e-7
    for x in (10.0, 300.0, 5000.0, 1e7):
        numeric, _ = integrate.quad(lambda s: float(analytic.plateau_power_density(s, S0, THETA)), 0.0, x,
                                    points=[min(S0, x)], limit=200)
        assert abs(float(analytic.plateau_power_cdf(x, S0, THETA)) - numeric) < 1e-6


def test_closed_form_integrals_match_numerical_integration() -> None:
    """The effective cumulative degree N^e_t and the kernel-weighted estimate
    of Eq. 5 (triangular kernel of Eq. 6) are evaluated in closed form in the
    package, as the source says is possible; here the same integrals are done
    numerically for an arbitrary history."""
    rng = np.random.default_rng(5)
    times = np.concatenate([[0.0], np.sort(rng.uniform(0.0, 5000.0, 120))])
    degrees = rng.integers(1, 5000, times.size).astype(np.float64)
    for t in (200.0, 900.0, 3600.0, 5000.0):
        seen = times <= t

        def phi(x: float) -> float:
            return float(analytic.plateau_power_density(x, S0, THETA))

        effective = sum(n * integrate.quad(phi, 0.0, t - ti, points=[min(S0, t - ti)], limit=200)[0]
                        for ti, n in zip(times[seen], degrees[seen], strict=True))
        assert abs(analytic.seismic_effective_degree(times, degrees, t, S0, THETA) / effective - 1.0) < 1e-7
        assert abs(analytic.seismic_infectiousness(times, degrees, t, S0, THETA, smoothed=False)
                   / ((np.count_nonzero(seen) - 1) / effective) - 1.0) < 1e-7

        def kernel(u: float, t: float = t) -> float:
            return max(1.0 - 2.0 * u / t, 0.0)

        top = sum(kernel(t - ti) for ti in times[seen][1:])
        bottom = 0.0
        for ti, n in zip(times[seen], degrees[seen], strict=True):
            lo = max(ti, t / 2.0)
            breaks = [ti + S0] if lo < ti + S0 < t else None
            bottom += n * integrate.quad(lambda s, ti=ti, t=t: kernel(t - s) * phi(s - ti), lo, t,
                                         points=breaks, limit=200)[0]
        # compared as estimate x denominator = numerator, since at an early time no reshare may be
        # recent enough to have a weight, and the numerator is then 0
        estimate = analytic.seismic_infectiousness(times, degrees, t, S0, THETA)
        assert abs(estimate * bottom - top) < 1e-7 * max(top, 1.0) and (top > 0.0 or estimate == 0.0)
        # Eq. 8 written out
        p = top / bottom
        assert t < 3600.0 or top > 1.0
        total = float(degrees[seen].sum())
        by_hand = (np.count_nonzero(seen) - 1) + 0.6 * p * (total - effective) / (1.0 - 0.3 * p * 150.0)
        assert abs(analytic.seismic_final_size(times, degrees, t, 150.0, S0, THETA, alpha=0.6, gamma=0.3)
                   / by_hand - 1.0) < 1e-7
    assert isinf(analytic.seismic_final_size(times, degrees, 900.0, 150.0, S0, THETA, infectiousness=1 / 150.0))


def test_reaction_times_follow_the_memory_kernel() -> None:
    """The delays drawn by the engine have the distribution of Eq. 9."""
    delays = draw_delays(np.random.default_rng(1), "plateau-power", S0, THETA, 200_000)
    assert stats.kstest(delays, lambda x: analytic.plateau_power_cdf(x, S0, THETA)).pvalue > 1e-3
    assert abs(np.mean(delays <= S0) - THETA / (1.0 + THETA)) < 4.0 * sqrt(0.2 / 200_000)
    # and the direct reshares of the original post are a Poisson number at such delays
    states = _runs({"p": 0.001, "n_first": 30000.0, "n_mean": 0.0}, 3000)
    direct = np.array([s.data["n"] - 1 for s in states], np.float64)
    assert abs(direct.mean() - 30.0) < 4.0 * sqrt(30.0 / 3000) and abs(direct.var(ddof=1) - 30.0) < 3.0
    when = np.concatenate([s.data["times"][1:] for s in states])
    assert stats.kstest(when, lambda x: analytic.plateau_power_cdf(x, S0, THETA)).pvalue > 1e-3


def test_mean_final_size_matches_proposition_4_1() -> None:
    """Proposition 4.1 at time 0: with constant infectiousness p below the
    critical value 1 / n*, the expected final number of reshares is
    p n_0 / (1 - p n*).  Three settings, one close to critical."""
    for p, n0, n, runs in ((0.005, 20000.0, 100.0, 3000), (0.002, 5000.0, 400.0, 4000),
                           (0.03, 1000.0, 10.0, 4000)):
        expected = analytic.delayed_offspring_final_mean(p, n0, n)
        assert abs(expected - p * n0 / (1.0 - p * n)) < 1e-9
        final = np.array([s.data["n"] - 1 for s in _runs({"p": p, "n_first": n0, "n_mean": n}, runs)], np.float64)
        error = final.std(ddof=1) / sqrt(runs)
        assert abs(final.mean() - expected) < 4.0 * error, (p, final.mean(), expected, error)
        assert error < 0.05 * expected
    assert isinf(analytic.delayed_offspring_final_mean(0.01, 5000.0, 100.0))  # at the critical value


def test_predictor_of_eq_7_is_unbiased_given_the_history() -> None:
    """Proposition 4.1 (Eq. 7): given the posts up to time t, the expected
    final number of reshares is R_t + p (N_t - N^e_t) / (1 - p n*).  So the
    prediction made from each run's first hour, and from its first ten
    minutes, minus the run's final number averages to zero."""
    p, n0, n = 0.005, 20000.0, 100.0
    states = _runs({"p": p, "n_first": n0, "n_mean": n}, 3000)
    for t in (600.0, 3600.0):
        gaps = []
        for state in states:
            times, degrees = _history(state)
            predicted = analytic.seismic_final_size(times, degrees, t, n, S0, THETA, infectiousness=p)
            gaps.append(predicted - (times.size - 1))
        gap = np.asarray(gaps)
        error = gap.std(ddof=1) / sqrt(gap.size)
        assert abs(gap.mean()) < 4.0 * error, (t, gap.mean(), error)
        assert error < 2.0  # reshares; the final numbers average 200


def test_maximum_likelihood_estimate_recovers_the_infectiousness() -> None:
    """Eq. 3: the estimate R_t / N^e_t.  N^e_t times p is the integral of the
    intensity of Eq. 1 up to t, so R_t - p N^e_t averages to zero; the same
    holds with the weights of the triangular kernel (numerator and denominator
    of Eq. 5).  Pooled over runs, both ratios return p."""
    p, n0, n, t = 0.005, 20000.0, 100.0, 3600.0
    states = _runs({"p": p, "n_first": n0, "n_mean": n}, 3000)
    plain, smooth = [], []
    for state in states:
        times, degrees = _history(state)
        seen = times <= t
        count = float(np.count_nonzero(seen) - 1)
        effective = analytic.seismic_effective_degree(times, degrees, t, S0, THETA)
        plain.append((count, effective))
        assert abs(analytic.seismic_infectiousness(times, degrees, t, S0, THETA, smoothed=False)
                   - count / effective) < 1e-15
        weighted = float(np.maximum(1.0 - 2.0 * (t - times[seen][1:]) / t, 0.0).sum())
        estimate = analytic.seismic_infectiousness(times, degrees, t, S0, THETA)
        # the denominator of Eq. 5, recovered from the estimate (the first hour always has
        # some exposure in its second half, so the estimate is a number)
        assert not isnan(estimate)
        smooth.append((weighted, weighted / estimate if estimate > 0.0 else np.nan))
    for pairs in (plain, smooth):
        arr = np.asarray(pairs)
        arr = arr[~np.isnan(arr[:, 1])]
        excess = arr[:, 0] - p * arr[:, 1]
        error = excess.std(ddof=1) / sqrt(excess.size)
        assert abs(excess.mean()) < 4.0 * error
        assert abs(arr[:, 0].sum() / arr[:, 1].sum() - p) < 4.0 * error * excess.size / arr[:, 1].sum()


def test_run_reports_the_forecast_of_its_own_history() -> None:
    """The scalars of a run are the estimate of Eqs. 5-6 and the prediction of
    Eq. 8 computed from its own posts up to the observation time."""
    params = {"observe_at": 1800.0, "alpha": 0.7, "gamma": 0.2}
    run = simulate(MODEL, None, params, seed=4)
    assert run.stop_reason == "absorbed"
    times = run.events["t"]
    degrees = np.full(times.size, 100.0)
    degrees[0] = 20000.0
    sc = run.scalars
    assert sc["reshares"] == times.size - 1 == sc["n_events"] - 1
    assert sc["reshares_at_observation"] == np.count_nonzero(times <= 1800.0) - 1
    estimate = analytic.seismic_infectiousness(times, degrees, 1800.0, S0, THETA)
    assert sc["estimated_infectiousness"] == estimate and 0.002 < estimate < 0.012
    assert sc["predicted_reshares"] == analytic.seismic_final_size(times, degrees, 1800.0, 100.0, S0, THETA,
                                                                   alpha=0.7, gamma=0.2)
    # a run stopped before the observation time has no forecast yet
    early = simulate(MODEL, None, params, seed=4, max_time=900.0)
    assert early.stop_reason == "time-limit" and isnan(early.scalars["predicted_reshares"])
    assert isnan(early.scalars["estimated_infectiousness"])
    # above the critical value the cascade grows until a limit, and no finite prediction exists
    big = simulate(MODEL, None, {"p": 0.02}, seed=4, max_time=20000.0, max_steps=50_000)
    assert big.stop_reason in ("time-limit", "step-limit") and big.scalars["waiting"] > 0
    if big.stop_reason == "time-limit":
        assert isinf(big.scalars["predicted_reshares"])
