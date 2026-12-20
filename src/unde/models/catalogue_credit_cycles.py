"""Specification of the credit-cycle model of batch B10 (PM-452,
engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import CreditCyclesRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_credit_cycles.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "interest", "durability", "investing", "productivity", "trees", "elasticity",
    "nontradable", "stock", "shock", "horizon", "rounds")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


CREDIT_CYCLES = ModelSpec(
    id="PM-452", name="Credit cycles", engine="E4",
    summary="Firms that can borrow only against their collateral, and land that is both the "
            "collateral and a factor of production. A shock to productivity moves the "
            "borrowers' net worth, which moves how much land they can hold, which moves the "
            "price of land, which moves their net worth again. Because the price of land is "
            "the discounted stream of its future user cost, today's shock is capitalised into "
            "today's price, and the response is both much larger than the shock and far longer "
            "lived: with durable assets and staggered investment it is a damped cycle of about "
            "ten years.",
    rule=CreditCyclesRule(**_R),
    variants={"basic_model": CreditCyclesRule(**_R, basic_model=True),
              "static_multiplier": CreditCyclesRule(**_R, basic_model=True,
                                                    pegged_price=True)},
    substrates=("none",),
    params=(
        _p("interest", "R", "gross interest rate a period", 1.01,
           "R = 1.01 a quarter, the source's 4 percent a year", origin="source",
           lower=1.000001, upper=2.0),
        _p("durability", "lambda", "share of the trees that survives a period", 0.975,
           "lambda = 0.975, the source's 10 percent depreciation a year", origin="source",
           lower=1e-6, upper=1.0),
        _p("investing", "pi", "share of the farmers who can invest in a period", 0.1,
           "pi = 0.1, so a farmer invests once every two and a half years", origin="source",
           lower=1e-6, upper=1.0),
        _p("productivity", "a", "tradable crop a unit of land yields the farmers", 1.0,
           "a = 1, the source's normalisation", origin="source", lower=1e-9, upper=1e6),
        _p("trees", "phi", "cost of the trees a unit of new land needs", 20.0,
           "phi = 20, which the source picks to put the steady-state debt/asset ratios at "
           "63 and 71 percent", origin="source", upper=1e6),
        _p("elasticity", "eta", "elasticity of the residual supply of land to the farmers",
           0.1, "eta = 0.1 at the steady state, which with u(K) = K - nu fixes the intercept "
                "nu", origin="source", lower=1e-6, upper=1e3),
        _p("nontradable", "c", "nontradable crop a unit of land yields the farmers", 1.0,
           "c = 1, so a farmer's maximum saving rate is a half", origin="source", upper=1e6),
        _p("stock", "Kbar", "whole stock of land, as a multiple of the farmers' holding", 1.5,
           "one and a half: the source chooses the stock so that the farmers use two-thirds "
           "of it in the steady state", origin="source", lower=1.000001, upper=1e3),
        _p("shock", "Delta", "unanticipated productivity shock in the first period", 0.01,
           "Delta = 0.01, the source's 1 percent temporary shock to everyone's output",
           origin="source", lower=-1.0, upper=1.0),
        _p("horizon", "T", "periods the shooting method looks ahead", 400.0,
           "four hundred, the source's 'large T': ten cycles, by which time any path off the "
           "stable manifold has run away", lower=2.0, upper=1e5),
        _p("rounds", "n_bisect", "rounds of bisection on the first period's land price", 200.0,
           "two hundred, which takes the bracket below the precision of a float",
           lower=1.0, upper=1e4),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/262072",
        implemented_from="N. Kiyotaki and J. Moore, 'Credit Cycles', Journal of Political "
                         "Economy 105 (1997) 211-248, the JSTOR scan",
        url="https://doi.org/10.1086/262072",
        read="full",
        locations="Section II for the model and its basic case (Eqs. 1-12, the impacts of "
                  "Eqs. 15-18 and the pegged-price case of Eqs. 17'-18'), Section III for "
                  "durable trees and staggered investment (Eqs. 23-24, the steady state of "
                  "Eq. 25, the stable manifold of Eq. 26 with footnote 25, the decay rate of "
                  "Eq. 27, the predator-prey reduction of Eq. 28 and the impacts of Eqs. "
                  "29-30), and the Simulations subsection, with Fig. 3, for the numerical "
                  "example and the shooting method of footnote 31",
        notes="The full nonlinear system of Eqs. 12, 23 and 24 is built, with the equilibrium "
              "land price found by the source's own shooting method, and it reproduces the "
              "numerical example: the shock raises the land price by 0.3693 percent against "
              "the printed 0.37, the farmers' landholding by 0.1007 against 0.10 and their "
              "debt by 0.1318 against 0.13; landholding peaks in period seven at 0.3712 "
              "percent against the printed 0.37, debt peaks at 0.5462 percent against 0.55, "
              "and the cycle is about forty periods. Section II's basic case reproduces Eqs. "
              "17-18 and its geometric decay, though only for a very small shock: its "
              "multiplier is so large, and the two conditions that pin it so nearly "
              "parallel, that at the source's own shock of 1 percent the nonlinear path is a "
              "third below the formula. The pegged-price case reproduces Eqs. 17'-18' "
              "exactly. Two things do not match. The steady-state debt/asset ratios come out "
              "at 66.5 and 72.7 percent where the source prints 63 and 71 percent for phi = "
              "20; the source's own pair cannot both hold, since Eqs. 24-25 tie them together "
              "and an aggregate ratio of 63 percent implies a marginal one of about 74. And "
              "the cumulative movements in output come out at 2.28 percent over the first "
              "half of the cycle and 0.46 over the second where the source prints 1.79 and "
              "0.35; the source never writes the gatherers' production function down, so the "
              "output series here is reconstructed by integrating the slope that Eq. 11 fixes "
              "for it, and only the shape of the series, not its scale, follows from what is "
              "printed. Debt peaks in period eight here rather than in the source's seventh, "
              "though at the printed height. The two extensions are not built: the spillovers "
              "between two farming sectors of Section IV (Eqs. 31-33) and the durable-asset "
              "variant of Section V.",
    ),
    analytic=("credit_cycles_user_cost", "credit_cycles_steady_state",
              "credit_cycles_next_period", "credit_cycles_theta", "credit_cycles_decay_rate",
              "credit_cycles_stability_bounds", "credit_cycles_manifold",
              "credit_cycles_price_impact", "credit_cycles_land_impact",
              "credit_cycles_basic_impacts", "credit_cycles_basic_decay",
              "credit_cycles_debt_ratios", "credit_cycles_output"),
    verification=(
        _T + "test_the_steady_state_stands_still",
        _T + "test_the_shock_moves_prices_and_quantities_by_the_printed_amounts",
        _T + "test_land_and_debt_build_up_and_peak_after_the_shock",
        _T + "test_the_system_oscillates_and_decays_at_the_rate_of_equation_27",
        _T + "test_the_impacts_of_equations_29_and_30_are_the_small_shock_limit",
        _T + "test_the_basic_model_of_section_two_decays_geometrically",
        _T + "test_pegging_the_next_price_leaves_only_the_static_multiplier",
        _T + "test_the_gatherers_output_follows_the_slope_equation_11_fixes",
    ),
)

CREDIT_CYCLES_SPECS = (CREDIT_CYCLES,)
