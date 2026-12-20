"""Specification of the Ponzi-scheme model of batch B10 (PM-426, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PonziRule, SourceRef

_T = "tests/verification/test_b10_ponzi.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in (
    "deposit", "start", "inflow", "investment", "withdrawal", "promised", "nominal",
    "switch_time", "new_inflow", "new_investment", "step", "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


PONZI = ModelSpec(
    id="PM-426", name="Ponzi scheme dynamics", engine="E4",
    summary="A fund that pays its investors out of the deposits of later investors. Two sums are "
            "followed: the capital it has promised, which grows at the rate it advertised, and "
            "the money it actually holds, which grows only at what it really earns. The gap "
            "between them is bridged by new deposits, so the scheme lives exactly as long as the "
            "intake keeps growing, and the model says from the parameters alone whether and when "
            "it runs out.",
    rule=PonziRule(**_R),
    variants={"unbroken": PonziRule(**_R, no_switch=True)},
    substrates=("none",),
    params=(
        _p("deposit", "K", "capital promised to investors when the fund opens", 0.0,
           "K = 0 in the first column of Table 1: Ponzi started with nothing promised",
           origin="source", unit="million dollars", upper=1e9),
        _p("start", "C", "money the fund actually holds when it opens", 0.0,
           "C = 0 in the same column", origin="source", unit="million dollars", upper=1e9),
        _p("inflow", "s_0", "deposits arriving at the moment the fund opens", 1.130,
           "s_0 = 1.130, fitted by the source so that the intake reaches $200,000 a day by "
           "July 1920", origin="source", unit="million dollars a year", upper=1e9),
        _p("investment", "r_i", "rate at which the flow of new deposits grows", 7.187,
           "r_i = 7.187, the same fit: the intake doubled about every five weeks",
           origin="source", unit="per year", lower=-10.0, upper=100.0),
        _p("withdrawal", "r_w", "fraction of the promised capital withdrawn a year", 1.47,
           "r_w = 1.47, the source's reading of how fast Ponzi's investors took their money out",
           origin="source", unit="per year", upper=100.0),
        _p("promised", "r_p", "rate the fund promises on the capital it has taken", 2.773,
           "r_p = ln 2 / 0.25: Ponzi promised to double the money in three months",
           origin="source", unit="per year", upper=100.0),
        _p("nominal", "r_n", "rate the fund really earns on what it holds", 0.01,
           "r_n = 0.01, near enough to nothing, which is what the money was actually doing",
           origin="source", unit="per year", lower=-1.0, upper=10.0),
        _p("switch_time", "t*", "time at which the flow of new deposits changes", 0.58,
           "t* = 0.58 years, the end of July 1920, when the newspapers turned on the scheme and "
           "the intake stopped growing", origin="source", unit="year", upper=1e4),
        _p("new_inflow", "s_0'", "deposits arriving a year just after that change", 73.0,
           "s_0' = 73, the rate the intake had reached by then", origin="source",
           unit="million dollars a year", upper=1e9),
        _p("new_investment", "r_i'", "growth of the flow after the change", 0.0,
           "r_i' = 0: the intake holds level instead of growing", origin="source",
           unit="per year", lower=-10.0, upper=100.0),
        _p("step", "dt", "integration step", 1e-4,
           "a thousandth of the shortest doubling time in the model", unit="year",
           lower=1e-9, upper=1.0),
        _p("block", "block", "time between recorded rows", 0.005,
           "about two days, which is fine enough to place the collapse to within a week",
           unit="year", lower=1e-6, upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.mathsocsci.2009.05.003",
        implemented_from="M. Artzrouni, 'The mathematics of Ponzi schemes', Mathematical Social "
                         "Sciences 58 (2009) 190-201, the author's copy deposited at MPRA "
                         "(Munich Personal RePEc Archive) as paper 14420",
        url="https://mpra.ub.uni-muenchen.de/14420/",
        read="full",
        locations="Section 2 for the model (Eqs. 1-5) and its solution (Eqs. 7-12), Section 3 "
                  "for Condition 13, the extremum of Eqs. 14-15 and Proposition 1 on the number "
                  "of positive zeros, Section 4 for the promised capital of Eq. 26 and the "
                  "change of parameters of Eqs. 27-30, and Table 1 with Section 5 for the "
                  "Charles Ponzi and philanthropic cases",
        notes="The two sums, the closed form, the extremum and Proposition 1's count of the "
              "positive zeros are built, and the run reproduces the source's own numbers for "
              "Charles Ponzi's scheme: an intake of $200,004 a day at the end of July 1920, "
              "$10.00 million of deposits taken in by then, $12.00 million of promised capital "
              "against $7.758 million actually held (the source prints 7.76), and a collapse "
              "near the end of 1920 once the intake stops growing. The philanthropic case of "
              "Table 1 comes out solvent, with no positive zero. Theorem 1 of Section 3, which "
              "settles the cases Proposition 1 leaves open when the fund has no extremum, is "
              "built only through the count of zeros; the source's Section 6 on Bernard Madoff "
              "is a discussion of the same equations with no new mechanism and is not built.",
    ),
    analytic=("ponzi_rate", "ponzi_inflow", "ponzi_promised", "ponzi_withdrawals",
              "ponzi_coefficients", "ponzi_amount", "ponzi_critical_start", "ponzi_growth_ratio",
              "ponzi_turning_point", "ponzi_positive_zeros"),
    verification=(
        _T + "test_the_promised_rate_is_the_doubling_promise",
        _T + "test_the_run_matches_the_closed_form",
        _T + "test_the_scheme_reaches_the_sums_the_source_reports",
        _T + "test_the_scheme_collapses_once_the_intake_stops_growing",
        _T + "test_a_philanthropic_fund_stays_solvent",
        _T + "test_the_extremum_is_where_the_fund_turns_over",
    ),
)

PONZI_SPECS = (PONZI,)
