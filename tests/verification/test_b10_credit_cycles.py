"""PM-452, the credit-cycle model.

Checked against N. Kiyotaki and J. Moore, 'Credit Cycles', Journal of
Political Economy 105 (1997) 211-248: the numerical example of the
Simulations subsection and Fig. 3, the closed forms of Eqs. 25-30,
and Section II's basic model (Eqs. 17-18 and 17'-18').
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_credit_cycles import (
    credit_cycles_basic_decay,
    credit_cycles_basic_impacts,
    credit_cycles_debt_ratios,
    credit_cycles_decay_rate,
    credit_cycles_land_impact,
    credit_cycles_manifold,
    credit_cycles_next_period,
    credit_cycles_output,
    credit_cycles_price_impact,
    credit_cycles_stability_bounds,
    credit_cycles_steady_state,
    credit_cycles_theta,
    credit_cycles_user_cost,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-452")

# the quarterly parameters of the source's numerical example
R, LAM, PI, A, PHI, ETA = 1.01, 0.975, 0.1, 1.0, 20.0, 0.1


def test_the_steady_state_stands_still() -> None:
    """Eq. 25: the steady state is a fixed point of Eqs. 12, 23 and 24."""
    state = credit_cycles_steady_state(R, LAM, PI, A, PHI, ETA)
    assert state["user_cost"] == credit_cycles_user_cost(R, LAM, PI, A, PHI)
    # the land price is the perpetuity of the user cost, Eq. 12 in the steady state
    assert abs(state["price"] - R * state["user_cost"] / (R - 1.0)) < 1e-12
    land, debt, price = credit_cycles_next_period(
        state["land"], state["debt"], state["price"], A, R, LAM, PI, PHI, state["intercept"])
    assert abs(land / state["land"] - 1.0) < 1e-12
    assert abs(debt / state["debt"] - 1.0) < 1e-12
    assert abs(price / state["price"] - 1.0) < 1e-12
    # and a run with no shock at all never leaves it
    run = simulate(M, None, {"shock": 0.0}, seed=1, max_steps=20)
    assert np.max(np.abs(np.asarray(run.series["landholding deviation"]))) < 1e-12
    assert np.max(np.abs(np.asarray(run.series["land price deviation"]))) < 1e-12


def test_the_shock_moves_prices_and_quantities_by_the_printed_amounts() -> None:
    """The source's own figures for the impact of a 1 percent shock."""
    run = simulate(M, None, {}, seed=1, max_steps=45)
    s = run.scalars
    # 'the contemporaneous effect of the shock is to increase the land price by 0.37
    # percent, and the farmers' landholding and debt by 0.10 percent and 0.13 percent'
    assert abs(100.0 * s["price_impact"] - 0.37) < 0.005
    assert abs(100.0 * s["land_impact"] - 0.10) < 0.005
    assert abs(100.0 * s["debt_impact"] - 0.13) < 0.005
    # the steady-state ratios the source quotes for phi = 20 are 63 and 71 percent; the
    # model's own are 66.5 and 72.7, and the source's pair cannot both hold at once
    aggregate, marginal = credit_cycles_debt_ratios(s["steady_price"], s["steady_land"],
                                                    s["steady_debt"], PHI, R)
    assert abs(aggregate - 0.6652) < 0.001
    assert abs(marginal - 0.7267) < 0.001
    assert abs(s["aggregate_debt_ratio"] - aggregate) < 1e-12


def test_land_and_debt_build_up_and_peak_after_the_shock() -> None:
    """'By period 7 they peak, at 0.37 percent and 0.55 percent.'"""
    run = simulate(M, None, {}, seed=1, max_steps=60)
    s = run.scalars
    assert s["land_peak_period"] == 7
    assert abs(100.0 * s["land_peak"] - 0.37) < 0.005
    assert abs(100.0 * s["debt_peak"] - 0.55) < 0.005
    # the source has debt peaking in period 7 with the land; here it peaks in period 8,
    # at the printed height, and period 7 is within a thousandth of a percent of it
    assert s["debt_peak_period"] == 8
    # the land price peaks at once and so leads the quantities by seven quarters
    price = np.asarray(run.series["land price deviation"])
    assert float(np.argmax(price)) == 1.0
    # 'the length of the cycle is about 40 periods': the farmers' land comes back
    # through its old level at the midpoint, which the source puts at period 22
    assert s["half_cycle"] == 22
    land = np.asarray(run.series["landholding deviation"])
    assert land[21] > 0.0 > land[22]
    assert land[29] == land.min()


def test_the_system_oscillates_and_decays_at_the_rate_of_equation_27() -> None:
    """Eq. 27 and the bounds on the supply elasticity that make the roots complex."""
    state = credit_cycles_steady_state(R, LAM, PI, A, PHI, ETA)
    theta = credit_cycles_theta(state["user_cost"], PHI)
    assert abs(theta - 0.026585) < 1e-5
    rate = credit_cycles_decay_rate(R, LAM, PI, ETA, theta)
    lower, upper = credit_cycles_stability_bounds(R, LAM, PI, theta)
    assert lower < ETA < upper                       # damped oscillation, not a quiet return
    run = simulate(M, None, {}, seed=1, max_steps=60)
    assert run.scalars["oscillates"] is True
    assert abs(run.scalars["decay_rate"] - rate) < 1e-12
    land = np.asarray(run.series["landholding deviation"])
    # a whole cycle later the deviation is what Eq. 27 says is left of it
    assert abs(land[49] / land[7] - (1.0 - rate) ** 42) < 0.1 * (1.0 - rate) ** 42
    # the stable manifold of Eq. 26 holds along the path, impact period included
    slope_land, slope_debt = credit_cycles_manifold(state["price"], state["land"],
                                                    state["debt"], state["user_cost"],
                                                    PHI, LAM, PI, ETA)
    assert abs(slope_land - slope_debt - 10.0) < 1e-9   # mu_K - mu_B = (phi + q* - B*/K*)/...
    price = np.asarray(run.series["land price deviation"])
    debt = np.asarray(run.series["debt deviation"])
    predicted = slope_land * land[20:40] - slope_debt * debt[20:40]
    assert np.max(np.abs(predicted - price[20:40])) < 0.0002


def test_the_impacts_of_equations_29_and_30_are_the_small_shock_limit() -> None:
    """Eqs. 29-30 are a linearisation, so they are the limit of a vanishing shock."""
    theta = credit_cycles_theta(credit_cycles_user_cost(R, LAM, PI, A, PHI), PHI)
    price = credit_cycles_price_impact(R, LAM, PI, A, PHI, ETA, 1.0)
    land = credit_cycles_land_impact(R, LAM, PI, A, PHI, ETA, theta, 1.0)
    assert abs(price - 0.397312) < 1e-5
    assert abs(land - 0.108032) < 1e-5
    big = simulate(M, None, {}, seed=1, max_steps=4).scalars
    small = simulate(M, None, {"shock": 1e-6}, seed=1, max_steps=4).scalars
    assert abs(small["price_impact"] / 1e-6 - price) < 1e-5
    assert abs(small["land_impact"] / 1e-6 - land) < 1e-5
    # at the source's own shock the nonlinear path sits a few percent below the formula
    assert 0.9 < big["price_impact"] / (0.01 * price) < 1.0
    assert 0.9 < big["land_impact"] / (0.01 * land) < 1.0


def test_the_basic_model_of_section_two_decays_geometrically() -> None:
    """Eqs. 17-18 and the decay factor of Eq. 15b: no trees, every farmer investing."""
    price, land = credit_cycles_basic_impacts(R, ETA, 1.0)
    assert abs(price - 10.0) < 1e-12                       # Eq. 17: one over the elasticity
    assert abs(land - 91.909091) < 1e-5                    # Eq. 18: the leverage multiplier
    decay = credit_cycles_basic_decay(ETA)
    assert abs(decay - 1.0 / 11.0) < 1e-12
    # the multiplier is so large that the model is only linear for a very small shock
    run = simulate(M, None, {"shock": 1e-8}, seed=1, max_steps=12,
                   variant="basic_model")
    s = run.scalars
    assert abs(s["price_impact"] / 1e-8 - price) < 0.01 * price
    assert abs(s["land_impact"] / 1e-8 - land) < 0.01 * land
    assert abs(s["measured_decay"] - decay) < 1e-6
    # no cycle at all: the deviation only ever shrinks
    dev = np.asarray(run.series["landholding deviation"])[1:9]
    assert np.all(np.diff(dev) < 0.0)
    assert np.all(dev > 0.0)
    assert dev[-1] < 1e-6 * dev[0]              # eight periods and it is over


def test_pegging_the_next_price_leaves_only_the_static_multiplier() -> None:
    """Eqs. 17'-18': with no capital gain to come, the land moves by the shock itself."""
    run = simulate(M, None, {"shock": 1e-5}, seed=1, max_steps=8,
                   variant="static_multiplier")
    s = run.scalars
    assert abs(s["land_impact"] / 1e-5 - 1.0) < 1e-3                       # Eq. 18'
    assert abs(s["price_impact"] / 1e-5 - (R - 1.0) / R / ETA) < 1e-5      # Eq. 17'
    # the dynamic multiplier is the whole difference between this and Eq. 18
    free = simulate(M, None, {"shock": 1e-5}, seed=1, max_steps=8,
                    variant="basic_model").scalars
    assert free["land_impact"] > 50.0 * s["land_impact"]


def test_the_gatherers_output_follows_the_slope_equation_11_fixes() -> None:
    """The reconstructed output series, and how far it is from the printed sums."""
    state = credit_cycles_steady_state(R, LAM, PI, A, PHI, ETA)
    stock = 1.5 * state["land"]
    total = credit_cycles_output(state["land"], stock, state["intercept"], A, 1.0, R)
    farmers = (A + 1.0) * state["land"]
    assert abs(total - 16.1982) < 0.001
    assert abs(farmers / total - 0.6744) < 0.001       # the gatherers hold a third of output
    # Eq. 11 says G'(Kbar - K) = R u(K), so a unit more land for the farmers is worth
    # (a + c) - R u* more fruit
    step = 1e-6
    slope = (credit_cycles_output(state["land"] + step, stock, state["intercept"], A, 1.0, R)
             - total) / step
    assert abs(slope - (A + 1.0 - R * state["user_cost"])) < 1e-4
    run = simulate(M, None, {}, seed=1, max_steps=45)
    s = run.scalars
    # the source prints 1.79 percent over the first half of the cycle and 0.35 over the
    # second; the scale of the output series does not follow from what the source prints,
    # so what is checked here is its shape
    assert 0.02 < s["output_rise"] < 0.025
    assert -0.005 < s["output_fall"] < -0.004
    assert s["output_rise"] > 0.01                     # larger than the direct 1 percent
    output = np.asarray(run.series["output deviation"])
    assert abs(output[1] - 0.01) < 1e-12               # period 1 is the shock itself
    assert np.all(output[2:22] > 0.0)
    assert np.all(output[23:42] < 0.0)
