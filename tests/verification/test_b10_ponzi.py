"""PM-426, the Ponzi scheme.

Checked against M. Artzrouni, 'The mathematics of Ponzi schemes',
Mathematical Social Sciences 58 (2009) 190-201 (MPRA paper 14420).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_ponzi import (
    ponzi_amount,
    ponzi_coefficients,
    ponzi_critical_start,
    ponzi_inflow,
    ponzi_positive_zeros,
    ponzi_promised,
    ponzi_rate,
    ponzi_turning_point,
    ponzi_withdrawals,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-426")

# Table 1, the philanthropic fund: a real endowment that pays out less than it earns
PHILANTHROPIC = {"deposit": 0.0, "start": 280.0, "inflow": 1.0, "investment": 0.0,
                 "withdrawal": 0.12, "promised": 0.15, "nominal": 0.04}


def test_the_promised_rate_is_the_doubling_promise() -> None:
    """Section 5: Ponzi promised to double the money in three months, which is r_p = 2.773."""
    assert abs(ponzi_rate(0.25) - 2.7726) < 5e-5
    assert abs(M.param("promised").default - ponzi_rate(0.25)) < 5e-4
    assert abs(ponzi_rate(1.0) - np.log(2.0)) < 1e-12
    # and the flow of new deposits is the exponential of Eq. 4
    assert abs(ponzi_inflow(0.0, 1.13, 7.187) - 1.13) < 1e-12
    assert abs(ponzi_inflow(0.58, 1.13, 7.187) - 1.13 * np.exp(7.187 * 0.58)) < 1e-9


def test_the_run_matches_the_closed_form() -> None:
    """Eqs. 7-12 solve the fund's equation, so the integrator must land on them."""
    run = simulate(M, None, {}, seed=1)
    fund = np.asarray(run.series["fund"])
    closed = np.asarray(run.series["closed-form fund"])
    scale = float(np.abs(fund).max())
    assert float(np.abs(fund - closed).max()) < 1e-9 * scale
    assert abs(run.scalars["fund"] - run.scalars["closed_form_fund"]) < 1e-9 * scale
    # the three exponentials of Eq. 7 sum to the fund, and alpha is C minus C_1(K) of Eq. 17
    a, b, c, d, alpha = ponzi_coefficients(0.0, 0.0, 1.13, 7.187, 1.47, 2.773, 0.01)
    assert abs(alpha + ponzi_critical_start(0.0, 1.13, 7.187, 1.47, 2.773, 0.01)) < 1e-12
    assert abs(a + c + alpha) < 1e-12                 # S(0) = C = 0
    for time in (0.1, 0.3, 0.58):
        direct = (a * np.exp((b + 0.01) * time) + c * np.exp((d + 0.01) * time)
                  + alpha * np.exp(0.01 * time))
        assert abs(ponzi_amount(time, 0.0, 0.0, 1.13, 7.187, 1.47, 2.773, 0.01) - direct) < 1e-9
    # the withdrawals are r_w times the promised capital, as Eq. 1 defines them
    owed = ponzi_promised(0.4, 0.0, 1.13, 7.187, 1.47, 2.773)
    assert abs(ponzi_withdrawals(0.4, 0.0, 1.13, 7.187, 1.47, 2.773) - 1.47 * owed) < 1e-12


def test_the_scheme_reaches_the_sums_the_source_reports() -> None:
    """Section 5: by the end of July 1920 Ponzi was taking in $200,000 a day, had taken $10
    million in all, owed $12 million and held $7.76 million."""
    run = simulate(M, None, {}, seed=1)
    time = np.asarray(run.t)
    at_switch = int(np.argmin(np.abs(time - 0.58)))
    deposits = np.asarray(run.series["new deposits"])
    assert abs(deposits[at_switch] / 365.0 - 0.200) < 0.001        # million dollars a day
    taken_in = float(np.trapezoid(deposits[:at_switch + 1], time[:at_switch + 1]))
    assert abs(taken_in - 10.0) < 0.01                             # million dollars in all
    assert abs(run.scalars["promised_at_switch"] - 12.0) < 0.01
    assert abs(run.scalars["fund_at_switch"] - 7.76) < 0.01
    assert abs(float(np.asarray(run.series["fund"])[at_switch])
               - run.scalars["fund_at_switch"]) < 1e-9
    # the hole is the difference, and it is already $4.24 million before anything goes wrong
    assert abs(run.scalars["promised_at_switch"] - run.scalars["fund_at_switch"] - 4.24) < 0.01


def test_the_scheme_collapses_once_the_intake_stops_growing() -> None:
    """Section 4: with the intake held level the fund peaks and then runs out, late in 1920."""
    run = simulate(M, None, {}, seed=1)
    assert "run out of money" in (run.stop_reason or "")
    assert 1.25 < float(run.t[-1]) < 1.35                          # the end of 1920
    assert run.scalars["positive_zeros_after_switch"] == 1
    assert run.scalars["survives_the_switch"] is False
    fund = np.asarray(run.series["fund"])
    assert float(fund.max()) > 17.0                                # it grows before it fails
    assert float(fund[-1]) <= 0.0
    # while it was still growing the scheme was solvent on its own first set of parameters: it
    # is the stalling of the intake, not the promise itself, that kills it
    assert run.scalars["positive_zeros"] == 0
    unbroken = simulate(M, None, {}, seed=1, variant="unbroken")
    assert unbroken.stop_reason == "step-limit"
    assert unbroken.scalars["fund"] > 1e4
    # and the withdrawals have outgrown the intake by the end
    assert float(np.asarray(run.series["withdrawals"])[-1]) > 2.0 * float(
        np.asarray(run.series["new deposits"])[-1])


def test_a_philanthropic_fund_stays_solvent() -> None:
    """Table 1: a fund that pays out less than it earns has no positive zero at all."""
    assert ponzi_positive_zeros(0.0, 280.0, 1.0, 0.0, 0.12, 0.15, 0.04) == 0
    run = simulate(M, None, {**PHILANTHROPIC, "block": 0.05}, seed=1, variant="unbroken",
                   max_steps=400)
    assert run.stop_reason == "step-limit"
    assert run.scalars["solvent"] is True
    assert run.scalars["positive_zeros"] == 0
    fund = np.asarray(run.series["fund"])
    assert float(fund.min()) > 0.0
    assert float(fund[-1]) > float(fund[0])                        # it grows for twenty years
    # a Ponzi scheme's promise is the other way round: it owes far more than it holds
    ponzi = simulate(M, None, {}, seed=1)
    assert ponzi.scalars["shortfall"] > 0.0
    assert run.scalars["shortfall"] < 0.0                          # the endowment owes nothing


def test_the_extremum_is_where_the_fund_turns_over() -> None:
    """Eqs. 14-15: when Condition 13 holds the fund has one turning point, and that is where the
    run peaks."""
    run = simulate(M, None, {}, seed=1)
    peak = run.scalars["turning_time_after_switch"]
    fund = np.asarray(run.series["fund"])
    time = np.asarray(run.t)
    assert abs(time[int(np.argmax(fund))] - peak) < 0.01
    assert abs(float(fund.max()) - run.scalars["turning_value_after_switch"]) < 0.1
    assert 0.58 < peak < float(run.t[-1])
    # before the intake stalls there is no turning point: the fund only grows
    assert ponzi_turning_point(0.0, 0.0, 1.13, 7.187, 1.47, 2.773, 0.01) is None
    assert "turning_time" not in run.scalars
    assert float(np.diff(fund[:int(np.argmin(np.abs(time - 0.58)))]).min()) > 0.0
