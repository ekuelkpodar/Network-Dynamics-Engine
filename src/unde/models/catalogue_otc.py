"""Specification of the over-the-counter search market of batch B10
(PM-478, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, OtcRule, ParamSpec, SourceRef

_T = "tests/verification/test_b10_otc.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "supply", "rate", "cost", "investors", "dealers", "up", "down", "seller", "dealer",
    "start", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


OTC = ModelSpec(
    id="PM-478", name="Over-the-counter search market", engine="E4",
    summary="An asset that has to be traded by finding somebody to trade with. Investors go "
            "in and out of wanting to hold it, and an investor who wants to sell must either "
            "find a buyer or find a dealer, neither of which happens at once. Because waiting "
            "is costly, what each side can hold out for depends on how quickly it could trade "
            "with somebody else instead, so the price and the dealer's spread are set by the "
            "speed of search rather than by supply and demand. The asset trades below its "
            "frictionless value, and the discount is the price of illiquidity.",
    rule=OtcRule(**_R),
    variants={"monopolistic": OtcRule(**_R, monopolistic=True),
              "no_marketmakers": OtcRule(**_R, no_marketmakers=True)},
    substrates=("none",),
    params=(
        _p("supply", "s", "share of the investors who can hold the asset", 0.8,
           "s = 0.8, the supply of the source's Fig. 1", origin="source", lower=1e-6,
           upper=0.999999),
        _p("rate", "r", "interest rate", 0.05, "r = 0.05 a year, the source's Fig. 1",
           origin="source", unit="1/year", lower=1e-6, upper=10.0),
        _p("cost", "delta", "holding cost a low-type investor pays a year", 1.0,
           "one, the whole of the dividend: the source does not print the holding cost it "
           "used for Fig. 1, and this is the value that puts the three prices of that figure "
           "just inside its axis, between 18.3 and 20", unit="1/year", upper=1e3),
        _p("investors", "lambda", "intensity with which investors find each other", 26.0,
           "26 a year, the source's Fig. 1: an investor finds another about every two weeks",
           origin="source", unit="1/year", upper=1e6),
        _p("dealers", "rho", "intensity with which an investor meets a marketmaker", 10.0,
           "ten a year, in the middle of the range the source's Fig. 1 plots, where the "
           "marketmakers already do most of the trading", unit="1/year", upper=1e6),
        _p("up", "lambda_u", "intensity of becoming a high-type investor", 1.0,
           "one a year, the source's Fig. 1", origin="source", unit="1/year", lower=1e-9,
           upper=1e6),
        _p("down", "lambda_d", "intensity of becoming a low-type investor", 0.1,
           "0.1 a year, the source's Fig. 1, so an investor wants the asset 91 percent of "
           "the time", origin="source", unit="1/year", lower=1e-9, upper=1e6),
        _p("seller", "q", "seller's share of the bargaining power between two investors", 0.5,
           "a half, the source's Fig. 1: the two investors split the gains from trade",
           origin="source", upper=1.0),
        _p("dealer", "z", "marketmaker's share of the bargaining power", 0.8,
           "0.8, the competing-marketmakers case of the source's Fig. 1", origin="source",
           upper=1.0),
        _p("start", "theta_0", "share of the low-type investors holding the asset at the "
           "start", 1.0,
           "one: every investor who does not want the asset starts out holding one, which is "
           "as badly allocated as the market can be and about ten times the steady state",
           upper=1.0),
        _p("step", "dt", "integration step", 0.001, "a thousandth of a year, about eight "
           "hours, which is short against every intensity in the model", unit="year",
           lower=1e-9, upper=1.0),
        _p("block", "block", "time between recorded rows", 0.05,
           "a twentieth of a year, about a fortnight", unit="year", lower=1e-9, upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/j.1468-0262.2005.00639.x",
        implemented_from="D. Duffie, N. Garleanu and L. H. Pedersen, 'Over-the-Counter "
                         "Markets', Econometrica 73 (2005) 1815-1847, the authors' copy at "
                         "Stanford",
        url="https://web.stanford.edu/~duffie/OTCmarkets.pdf",
        read="full",
        locations="Section 1 for the four investor types and the search intensities, Section "
                  "2 for the mass dynamics (Eqs. 3-6), the bargaining (Eqs. 11-13) and the "
                  "prices of Theorem 2 (Eqs. 14-16), Section 3 for the monopolistic "
                  "marketmaker, Section 4 for the limits of fast search, Section 5 for the "
                  "numerical example of Fig. 1, and the appendix for the steady-state "
                  "quadratic of Eq. A.2 and the general price formula of Eqs. A.6-A.7",
        notes="The mass dynamics, the steady state, the reservation values and the three "
              "prices are built, in the general form of Eqs. A.6-A.7 rather than only under "
              "the source's Condition 1, and the run integrates the masses from a badly "
              "allocated start rather than assuming the steady state. The numerical example "
              "of Fig. 1 is reproduced: with competing marketmakers at z = 0.8 the prices "
              "rise from 18.33, 18.39 and 18.50 at an intensity of one to within a hundredth "
              "of the frictionless value 20 at an intensity of a thousand, with the spread "
              "closing to nothing, while with a monopolistic marketmaker at z = 1 the spread "
              "widens with that intensity, from 0.22 to 0.25, and the prices stay below 19.5. "
              "One number is not printed in the source: the holding cost of a low-type "
              "investor for Fig. 1, which is recorded here as chosen; at the value of one "
              "used here the three price curves sit just inside the figure's axis of 18 to "
              "20, which is how it was picked, and every price in the model is linear in it, "
              "so the shape of the figure does not depend on it. The extensions are not "
              "built: the heterogeneous investors of Section 6 (Theorem 3), the endogenous "
              "search intensities and welfare of Section 7, and the empirical discussion of "
              "Section 8.",
    ),
    analytic=("otc_high_share", "otc_flow", "otc_steady_masses", "otc_reservation_values",
              "otc_prices", "otc_steady_prices", "otc_spread", "otc_walrasian",
              "otc_allocation"),
    verification=(
        _T + "test_the_steady_masses_solve_the_flow_equations",
        _T + "test_the_run_settles_on_that_steady_state_from_a_bad_allocation",
        _T + "test_the_prices_reproduce_the_numerical_example",
        _T + "test_easier_search_closes_the_spread_unless_the_dealer_has_all_the_power",
        _T + "test_the_price_goes_to_its_frictionless_value_as_search_gets_fast",
        _T + "test_without_marketmakers_the_investors_have_to_find_each_other",
    ),
)

OTC_SPECS = (OTC,)
