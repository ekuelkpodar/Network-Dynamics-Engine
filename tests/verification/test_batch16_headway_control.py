"""Verification of headway control against bus bunching (PM-279).

Source: Daganzo, 'A headway-based approach to eliminate bus bunching',
Transportation Research Part B 43 (2009), read as the author's working paper
'How to Improve Bus Service' (UCB-ITS-VWP-2008-6, August 2008).

Checks: two segments worked by hand; the engine's variances against the
source's exact series (Eqs. 13 and 16), which are computed in
``unde.analytic`` by convolutions and share no code with the engine; and the
source's published numbers: Table I, Result 1 (Eq. 14), Result 2 (Eqs. 17),
Table II and the worked example of Sec. 4.1.

How the printed numbers compare with the exact series (all recorded in
docs/REGISTRY_ISSUES.md 19.F.2):

* Table I (two printed digits): 36 printed entries; the exact values round to the
  printed ones except for six that differ by 2 to 7 % (1.73 printed as 1.8,
  3.61 as 3.7, 21.0 as 22, 572 as 560, 2.13 as 2.2, 1.07 as 1).
* Table II (simulated in the source, route length not stated): the printed
  headway variances 3.8, 5.6, 10.5, 2.35, 3.5, 6.4 are 2 to 10 % below the
  exact limits 4, 6.25, 11.11, 2.397, 3.679, 6.61, as a finite route must be.
* First Eq. 17, k_h ~ 0.95 / sqrt(alpha (1 - alpha)), 'error below 1 % for
  alpha in (0.1, 0.9)': the exact limit for a long route is
  1 / sqrt(alpha (1 - alpha)), 5 % above the fit.  The fit is exact for a
  route of about 8.4 / (alpha (1 - alpha)) segments (33 for alpha = 1/2, 93
  for alpha = 0.1); after 150 segments it is 1.1 % (alpha = 0.1), 2.1 % (0.2)
  and 2.7 % (0.5) below the exact value, and for every route of 30 segments
  or more it is within 5 %.  The claimed 1 % is not met at any single route
  length and is not asserted; the 5 % and the bound of the second Eq. 17 are.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

import unde
import unde.analytic as an
from unde.engines import engine_for
from unde.engines.e4_headway import advance
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

MODEL = "PM-279"

#: Table I of the source: rows s - 1 = 0, 1, 2, 4, 8, 16, 32; columns beta
TABLE_1_BETA = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
TABLE_1 = {
    1: (1, 1, 1, 1, 1, 1),
    2: (1, 1, 1.1, 1.2, 1.8, 3.6),
    3: (1, 1, 1.1, 1.4, 3.7, 18),
    5: (1, 1, 1.3, 2.4, 22, 560),
    9: (1, 1.1, 1.8, 9.6, 1100, None),
    17: (1.1, 1.4, 4.4, 250, None, None),
    33: (1.2, 2.2, 47, None, None, None),
}


def test_two_segments_by_hand() -> None:
    # three runs behind run 0; control with alpha = 0.25: e_n <- 0.75 e_n + 0.25 e_(n-1) + noise
    kernel = an.headway_kernel("headway", 0.25, 0.1)
    assert np.allclose(kernel, [0.75, 0.25])
    first = advance(np.zeros(4), kernel, np.array([4.0, 0.0, -8.0]))
    assert np.allclose(first, [0.0, 4.0, 0.0, -8.0])
    second = advance(first, kernel, np.array([0.0, 1.0, 0.0]))
    # run 1: 0.75*4 = 3;  run 2: 0.25*4 + 1 = 2;  run 3: 0.75*(-8) + 0.25*0 = -6
    assert np.allclose(second, [0.0, 3.0, 2.0, -6.0])
    # without control and beta = 0.5: e_n <- 1.5 e_n - 0.5 e_(n-1): a late bus gets later,
    # and the bus behind a late bus gets early
    kernel = an.headway_kernel("none", 0.25, 0.5)
    assert np.allclose(kernel, [1.5, -0.5])
    assert np.allclose(advance(first, kernel, np.zeros(3)), [0.0, 6.0, -2.0, -12.0])
    # the same through the engine, with the noise switched off: nothing moves
    quiet = unde.simulate(MODEL, params={"sigma": 0.0, "buses": 3}, seed=1, max_steps=5)
    assert np.all(quiet.node["deviation"] == 0.0) and quiet.scalars["headway_mean"] == 5.0


def test_table_1_amplification_without_control() -> None:
    worst = 0.0
    for segments, row in TABLE_1.items():
        for beta, printed in zip(TABLE_1_BETA, row, strict=True):
            exact = an.schedule_deviation_amplification(beta, segments)
            if printed is None:  # printed as '>> 10^3'
                assert exact > 1e4
                continue
            worst = max(worst, abs(exact / printed - 1.0))
            # two printed digits, and (for six entries) a few per cent more: see the module docstring
            assert abs(exact / printed - 1.0) < 0.08, (segments, beta, exact, printed)
    assert 0.06 < worst < 0.08  # the entry 1.07 printed as 1
    # the first row is exact: the first segment starts without error
    assert all(an.schedule_deviation_amplification(b, 1) == 1.0 for b in TABLE_1_BETA)
    # Sec. 2.1.2: combining 16 extra one-stop segments with beta = 0.1 multiplies the error by 4.5 x sqrt(16) = 18
    assert an.schedule_deviation_amplification(0.1, 17) * np.sqrt(16) == pytest.approx(18, rel=0.03)


@pytest.mark.parametrize("control", ["headway", "none"])
def test_variances_of_the_engine_match_equations_13_and_16(control: str) -> None:
    """Each bus run of an ensemble against the exact variance of its deviation
    and of its headway (the series of Eqs. 13 and 16, cut off at the first
    bus)."""
    alpha, beta, sigma, segments, buses, runs = 0.3, 0.2, 0.01, 8, 6, 6000
    kernel = an.headway_kernel(control, alpha, beta)
    deviation = np.zeros((runs, buses + 1))
    spec = unde.models.get(MODEL)
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(
        {"control": control, "alpha": alpha, "beta": beta, "sigma": sigma, "buses": buses}))
    for r in range(runs):
        state = engine.initialise(compiled, InitSpec(), 10_000 + r)
        assert engine.advance(state, StopSpec(max_steps=segments)) == "step-limit"
        out = engine.observe(state)
        assert out["scalars"]["control_points"] == segments
        deviation[r] = out["node"]["deviation"]
        assert np.allclose(out["node"]["headway"][1:], 5.0 + np.diff(out["node"]["deviation"]))
    # the same run through the public interface
    one = unde.simulate(MODEL, params={"control": control, "alpha": alpha, "beta": beta, "sigma": sigma,
                                       "buses": buses}, seed=1, max_steps=segments)
    assert one.stop_reason == "step-limit" and one.node["deviation"].shape == (buses + 1,)
    assert np.all(deviation[:, 0] == 0.0)
    tolerance = 5.0 * np.sqrt(2.0 / (runs - 1))  # five standard errors of a variance of normal values
    for n in range(1, buses + 1):
        exact = an.headway_deviation_variance(kernel, segments, run=n) * sigma**2
        assert abs(deviation[:, n].var() / exact - 1.0) < tolerance, n
        exact_h = an.headway_variance(kernel, segments, run=n) * sigma**2
        assert abs((deviation[:, n] - deviation[:, n - 1]).var() / exact_h - 1.0) < tolerance, n
        assert abs(deviation[:, n].mean()) < 5.0 * np.sqrt(exact / runs)
    # far behind the first bus the variances are those of the full series
    assert an.headway_deviation_variance(kernel, segments, run=40) == pytest.approx(
        an.headway_deviation_variance(kernel, segments))
    assert an.headway_variance(kernel, segments, run=40) == pytest.approx(an.headway_variance(kernel, segments))


def test_result_1_square_root_growth_of_the_schedule_deviations() -> None:
    """Eq. 14: var(deviation)/sigma^2 ~ sqrt(s / (pi v^2)) with v^2 = alpha (1 - alpha);
    'errors below 7 % for s > 10 and below 2 % for s > 30' for alpha in (0.1, 0.9)."""
    for alpha in (0.1, 0.2, 0.5, 0.8, 0.9):
        kernel = [1.0 - alpha, alpha]
        for segments in (10, 11, 30, 31, 150):
            exact = an.headway_deviation_variance(kernel, segments)
            approx = np.sqrt(segments / (np.pi * alpha * (1.0 - alpha)))
            limit = 0.07 if segments <= 30 else 0.02
            assert abs(approx / exact - 1.0) < limit, (alpha, segments)
    # the errors quoted are attained at the ends of the range: 6.8 % at s = 10 and 2.0 % at s = 30
    for segments, quoted in ((10, 0.068), (30, 0.020)):
        exact = an.headway_deviation_variance([0.9, 0.1], segments)
        assert np.sqrt(segments / (np.pi * 0.09)) / exact - 1.0 == pytest.approx(quoted, abs=0.001)


def test_headway_variance_stays_bounded_proposition_2_and_result_2() -> None:
    for alpha in (0.01, 0.03, 0.1, 0.2, 0.5, 0.8, 0.97):
        kernel = [1.0 - alpha, alpha]
        bound = 1.0 / (alpha * (1.0 - alpha))  # second Eq. 17, squared
        series = [an.headway_variance(kernel, s) for s in (1, 2, 5, 20, 150, 2000)]
        # by hand: one segment adds the noise of the bus and of the bus ahead; the second term of
        # the series has the coefficients 1 - alpha, alpha - (1 - alpha) and -alpha
        assert series[0] == 2.0
        assert series[1] - series[0] == pytest.approx((1 - alpha) ** 2 + (1 - 2 * alpha) ** 2 + alpha**2)
        assert all(a < b for a, b in pairwise(series))  # grows with the route
        assert series[-1] < bound  # and stays below the bound
        assert an.headway_variance_limit(kernel) == pytest.approx(bound)
        # the terms decay as (4 sqrt(pi))^-1 (j v^2)^-3/2 (proof of Proposition 2), so the rest of
        # the series after s terms is (2 sqrt(pi))^-1 v^-3 s^-1/2: the bound is the limit
        rest = 1.0 / (2.0 * np.sqrt(np.pi) * (alpha * (1 - alpha)) ** 1.5 * np.sqrt(2000))
        if alpha >= 0.1:
            assert series[-1] + rest == pytest.approx(bound, rel=2e-3)
    for alpha in (0.1, 0.2, 0.5, 0.9):
        # first Eq. 17: the fit 0.95 / sqrt(alpha (1 - alpha)) against the exact standard deviation
        fit = an.headway_sd_fit(alpha, 1.0)
        for segments in (30, 50, 150, 2000):
            exact = np.sqrt(an.headway_variance([1.0 - alpha, alpha], segments))
            assert abs(fit / exact - 1.0) < 0.05
        assert fit / np.sqrt(an.headway_variance_limit([1.0 - alpha, alpha])) == pytest.approx(0.95)
    # the general formula of the limit, checked on a kernel with a known answer and against the series
    assert an.headway_variance_limit([0.5, 0.5]) == pytest.approx(4.0)
    for kernel in ([0.4, 0.2, 0.2, 0.2], [0.85, 0.05, 0.05, 0.05]):
        assert an.headway_variance(kernel, 3000) < an.headway_variance_limit(kernel)
        assert an.headway_variance(kernel, 3000) == pytest.approx(an.headway_variance_limit(kernel), rel=0.01)


def test_table_2_headway_variances() -> None:
    """Printed headway variances (unit sigma^2) of six kernels.  They come
    from simulations of finite routes, so they lie below the exact limits."""
    table = {(0.5, 0.5): 3.8, (0.8, 0.2): 5.6, (0.9, 0.1): 10.5,
             (0.4, 0.2, 0.2, 0.2): 2.35, (0.7, 0.1, 0.1, 0.1): 3.5, (0.85, 0.05, 0.05, 0.05): 6.4}
    for kernel, printed in table.items():
        limit = an.headway_variance_limit(kernel)
        assert 0.89 * limit < printed < limit, (kernel, limit)
        # a route of 150 control points, the length of the source's simulation in Sec. 3.1
        assert an.headway_variance(kernel, 150) == pytest.approx(printed, rel=0.06), kernel
    # 'these variances are reduced by nearly 40 % by non-Bernoulli kernels' with equal or less slack
    assert an.headway_variance_limit((0.4, 0.2, 0.2, 0.2)) / an.headway_variance_limit((0.5, 0.5)) == pytest.approx(
        0.6, abs=0.01)


def test_worked_example_of_section_4_1() -> None:
    """H = 5 min, beta = 0.03, sigma = 0.25 min: 'For alpha = 0.2 we find
    sigma_h ~ 36 s and d ~ 25 s; and for alpha = 0.1, sigma_h ~ 47 s and
    d ~ 19 s.'"""
    spec = unde.models.get(MODEL)
    assert (spec.param("headway").default, spec.param("beta").default, spec.param("sigma").default,
            spec.param("alpha").default) == (5.0, 0.03, 0.25, 0.2)
    for alpha, sd_seconds, slack_seconds in ((0.2, 36, 25), (0.1, 47, 19)):
        sd = an.headway_sd_fit(alpha, 0.25)
        assert abs(60 * sd - sd_seconds) < 0.6
        assert abs(60 * an.headway_recommended_slack(alpha, 0.03, sd) - slack_seconds) < 0.6
    # the added waiting time (1/2) sigma_h^2 / H: 'only about 2 s if alpha = 0.2 and 4 s if alpha = 0.1'
    assert 60 * 0.5 * an.headway_sd_fit(0.2, 0.25) ** 2 / 5 == pytest.approx(2, abs=0.2)
    assert 60 * 0.5 * an.headway_sd_fit(0.1, 0.25) ** 2 / 5 == pytest.approx(4, abs=0.3)
    # the engine with these values: the headways of many buses after 150 control points
    run = unde.simulate(MODEL, params={"buses": 20_000}, seed=3)
    assert run.stop_reason == "step-limit" and run.scalars["bunched"] == 0
    exact = 0.25 * np.sqrt(an.headway_variance([0.8, 0.2], 150))
    assert 60 * exact == pytest.approx(36, abs=0.6)
    # standard error of a standard deviation of 20,000 values, widened because neighbouring
    # headways are correlated
    assert run.scalars["headway_sd"] == pytest.approx(exact, rel=0.03)
    assert run.scalars["headway_mean"] == pytest.approx(5.0, abs=0.01)
    # holding times d + (alpha + beta)(H - h) stay positive with the slack reported
    longest = run.scalars["longest_headway"]
    assert run.scalars["slack_needed"] == pytest.approx(0.23 * (longest - 5.0))


def test_without_control_buses_bunch_and_with_control_they_do_not() -> None:
    free = unde.ensemble(MODEL, params={"control": "none"}, n=40, seed=1)
    held = unde.ensemble(MODEL, n=40, seed=1)
    # the source's example line: without control two of the 100 buses meet within a few dozen segments
    assert np.all(free.scalars["bunched"] == 1) and set(free.stop_reasons) == {"absorbed"}
    assert np.all(free.scalars["bunching_point"] < 60)
    assert np.all(free.scalars["smallest_headway"] <= 0.0)
    # with control none do over the whole route, and the headways stay within a fraction of H
    assert np.all(held.scalars["bunched"] == 0) and set(held.stop_reasons) == {"step-limit"}
    assert np.all(held.scalars["smallest_headway"] > 2.0)
    # (the standard deviation over the 100 buses of one run scatters around 0.6 min; its exact
    # value is checked in the worked example above)
    assert held.scalars["headway_sd"].max() < 0.75 < 1.0 < free.scalars["headway_sd"].min()
    # a stronger attraction brings bunching forward
    busy = unde.ensemble(MODEL, params={"control": "none", "beta": 0.3}, n=40, seed=1)
    assert busy.scalars["bunching_point"].mean() < free.scalars["bunching_point"].mean()
