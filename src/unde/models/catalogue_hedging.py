"""Specification of the dynamic-hedging feedback model of batch B10
(PM-552, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import HedgingFeedbackRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b10_hedging.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "reference", "weight", "centre", "spread", "maturity", "static", "strike", "start",
    "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str,
       origin: str = "chosen", unit: str | None = None, lower: float = 0.0,
       upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


HEDGING = ModelSpec(
    id="PM-552", name="Dynamic-hedging feedback", engine="E4",
    summary="What happens to a market when a large part of it is replicating option "
            "payoffs. A replicating strategy has to sell as the price falls and buy as it "
            "rises, so if the market cannot absorb those trades for nothing, the hedgers' "
            "own trades push the price further the way it was already going. The result is "
            "that the volatility the market actually shows is larger than the volatility of "
            "the economy underneath it, by a factor set by how steeply the hedge demand "
            "rises with the price. Spreading the hedged contracts over many strikes and "
            "maturities flattens that demand and tames the feedback; concentrating them "
            "makes it explosive.",
    rule=HedgingFeedbackRule(**_R),
    variants={"reference_input": HedgingFeedbackRule(**_R, reference_input=True),
              "no_program_traders": HedgingFeedbackRule(**_R, no_program_traders=True)},
    substrates=("none",),
    params=(
        _p("reference", "eta", "volatility of the underlying economy, before any feedback",
           0.2, "0.2 a year, the reference volatility the source's Fig. 1 is drawn against, "
           "read off its axis", origin="source", unit="1/sqrt(year)", lower=1e-6, upper=5.0),
        _p("weight", "rho", "share of the market following replication strategies", 0.10,
           "0.10, the value the source states for its Figs. 1-2 and the largest of the three "
           "columns of its Table 1", origin="source", upper=0.999999),
        _p("centre", "K_0", "centre of the hedged book's strike prices", 100.0,
           "100, the middle of the price range 80 to 120 that the source's Table 1 reports",
           origin="source", lower=1e-6, upper=1e6),
        _p("spread", "s", "log-standard-deviation of the hedged strikes", 0.25,
           "0.25: the source never prints the distribution of strikes and maturities it "
           "used, and this is the value at which the lognormal book used here reproduces the "
           "feedback-model column of its Table 1 at all three weights", lower=1e-4,
           upper=10.0),
        _p("maturity", "T", "longest hedged maturity", 0.25,
           "a quarter of a year: the maturities of the book are spread uniformly out to "
           "this, which with the strike spread above reproduces the source's Table 1",
           unit="year", lower=1e-6, upper=100.0),
        _p("static", "a", "share of the underlying the program traders hold outright", 0.0,
           "none: the constant a of Eq. 4.18 shifts the hedge demand without changing its "
           "slope, so it does not touch the feedback, and the source's figures are drawn "
           "with the hedging demand alone", upper=1.0),
        _p("strike", "K", "strike of the option whose hedge is tracked along the run", 100.0,
           "at the money at the starting price, where the tracking error of Proposition 4.2 "
           "accrues fastest", lower=1e-6, upper=1e6),
        _p("start", "x_0", "price of the underlying at the start of the run", 100.0,
           "the centre of the book, which is the price at which the feedback is strongest",
           lower=1e-6, upper=1e6),
        _p("step", "dt", "integration and rebalancing step", 0.001,
           "a thousandth of a year, about six trading hours: short enough that the discrete "
           "hedge is close to the continuous one of the source's limit", unit="year",
           lower=1e-9, upper=1.0),
        _p("block", "block", "time between recorded rows", 0.025,
           "a fortieth of a year, which records ten rows over the option's life",
           unit="year", lower=1e-9, upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1467-9965.00036",
        implemented_from="R. Frey and A. Stremme, 'Market Volatility and Feedback Effects "
                         "from Dynamic Hedging', Mathematical Finance 7 (1997) 351-374, from "
                         "the authors' discussion paper B-310 of the Bonn "
                         "Sonderforschungsbereich 303",
        url="https://www.econstor.eu/bitstream/10419/186261/1/bgse310_1995.pdf",
        read="full",
        locations="Section 2 for the market with program traders and the equilibrium price "
                  "function, Section 3 for the diffusion limit and the volatility of Eq. "
                  "3.15, Section 4.1-4.2 for Black-Scholes hedging (Eqs. 4.16-4.17), Section "
                  "4.3 for the aggregate hedge demand of Eq. 4.18, the volatility of Eq. "
                  "4.19 and the bounds of Proposition 4.1, Proposition 4.2 and Eq. 4.20 for "
                  "the tracking error, Definition 4.3 and Proposition 4.4 for the "
                  "super-volatility, and Section 4.4 with Table 1 for the numerical example",
        notes="The volatility of Eq. 3.15, the hedge demand of Eq. 4.18 and its elasticity, "
              "the bound of Proposition 4.1, the super-volatility of Definition 4.3 and the "
              "tracking error of Eq. 4.20 are built, and the run simulates one path of the "
              "feedback diffusion while hedging a call along it, so the tracking error can "
              "be watched both as it is realised and as Eq. 4.20 predicts it. The "
              "feedback-model column of the source's Table 1 is reproduced: at prices 80, "
              "90, 100, 110 and 120 the market volatility is 1.011, 1.014, 1.016, 1.015 and "
              "1.012 times the reference one at a hedging weight of one percent, 1.057, "
              "1.077, 1.085, 1.079 and 1.066 at five percent, and 1.122, 1.170, 1.189, 1.177 "
              "and 1.146 at ten percent, against the source's 1.01-1.02, 1.06-1.09 and "
              "1.13-1.19. The gap is that the source never prints the distribution of "
              "strikes and maturities behind those numbers, only that it is smooth and "
              "compactly supported (Assumption A.6), so the book used here -- strikes "
              "lognormal about 100 with a log-standard-deviation of 0.25, maturities uniform "
              "out to a quarter of a year -- was fitted to Table 1 rather than taken from the "
              "source, and the strike spread is recorded as chosen. Its Fig. 1 cannot be "
              "checked against a printed table at all; with a book a fifth as wide the "
              "volatility at the money is 1.60 times the reference one, and 2.04 times it if "
              "the hedges are computed at the reference volatility rather than at the "
              "super-volatility, against the roughly 1.8 suggested by that figure's axis. "
              "One further modelling point, which is not a gap in the source: Proposition "
              "4.2 is a continuous-time identity, so the tracking error the run realises "
              "with a finite rebalancing step is the predicted one plus a rebalancing error "
              "of order the square root of the step, which at a feasible step is several "
              "times larger than the predicted error itself; the run therefore reports both, "
              "and it is the predicted one that carries the source's result. The source's own comparison with the "
              "Platen-Schweizer model, the second column of each pair in Table 1, is not "
              "built, and neither is the general equilibrium of Section 2 for strategies "
              "other than replication.",
    ),
    analytic=("hedging_delta", "hedging_call", "hedging_gamma", "hedging_book",
              "hedging_demand", "hedging_volatility", "hedging_super_volatility",
              "hedging_bound", "hedging_tracking_rate"),
    verification=(
        _T + "test_the_volatility_reproduces_the_numerical_example",
        _T + "test_nobody_hedging_leaves_the_volatility_alone",
        _T + "test_a_heavier_hedging_weight_raises_the_volatility",
        _T + "test_the_demand_elasticity_obeys_the_proposition_4_1_bound",
        _T + "test_the_super_volatility_is_the_smallest_consistent_input",
        _T + "test_hedging_at_the_super_volatility_covers_the_payoff",
    ),
)

HEDGING_SPECS = (HEDGING,)
