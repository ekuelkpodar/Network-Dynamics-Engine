"""Specification of the Diamond-Dybvig bank run (PM-253, engine E2, no
network), and the reasons why credit chains in production networks (PM-318)
and the Kesten multiplicative process (PM-258) are blocked.  They are listed
in :data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import DemandDepositRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_batch13_finance2.py::"

_NO_NUMBERS = ("the source works with general R, r1 and t and gives no numerical example of the "
               "contract (its only numbers are r1 = 2 with everybody withdrawing, in Sec. V)")

BANK_RUN = ModelSpec(
    id="PM-253", name="Diamond-Dybvig bank run", engine="E2",
    summary="One bank turns an asset that pays only if held to the end into deposits that can be "
            "withdrawn early. If depositors expect the others to stay, only those who need the "
            "money withdraw; if they expect the others to withdraw, all do, and the bank fails "
            "although nothing is wrong with its asset.",
    rule=DemandDepositRule(depositors="N", long_return="R", promise="r1", impatient_share="t",
                           suspension="f_hat", anticipated="a"),
    params=(
        ParamSpec(name="N", symbol="N", lower=2.0, upper=1_000_000.0,
                  meaning="number of depositors, each with one unit deposited",
                  default=1000.0, default_origin="chosen",
                  default_reason="the source has a continuum of depositors; a finite number is "
                                 "needed to serve a line one by one, and with 1000 the outcome "
                                 "differs from the continuum by at most one payment"),
        ParamSpec(name="R", symbol="R", lower=1.0,
                  meaning="output in period 2 per unit invested in period 0 and not liquidated "
                          "(liquidated in period 1, a unit returns 1)",
                  default=2.0, default_origin="chosen",
                  default_reason="chosen: " + _NO_NUMBERS, source_symbol="R"),
        ParamSpec(name="r1", symbol="r₁", lower=1.0,
                  meaning="payment promised per unit withdrawn in period 1",
                  default=1.28, default_origin="chosen",
                  default_reason="chosen: " + _NO_NUMBERS + "; 1.28 is the optimal payment c1* of "
                                 "Eq. 1 for R = 2, t = 0.25 and the utility u(c) = -1/c with rho = 1 "
                                 "(1.2815), a utility that meets the source's conditions",
                  source_symbol="r_1"),
        ParamSpec(name="t", symbol="t", lower=0.0, upper=1.0,
                  meaning="share of depositors who are impatient (type 1: they value consumption in "
                          "period 1 only)",
                  default=0.25, default_origin="chosen",
                  default_reason="chosen: " + _NO_NUMBERS, source_symbol="t"),
        ParamSpec(name="f_hat", symbol="f̂", lower=0.0, upper=1.0,
                  meaning="suspension of convertibility: the share of all deposits after whose "
                          "withdrawal nobody else is paid in period 1 (1: no suspension, the pure "
                          "demand deposit contract)",
                  default=1.0, default_origin="chosen",
                  default_reason="chosen: 1 gives the pure demand deposit contract of Eqs. 2 and 3, "
                                 "the contract the source studies first", source_symbol="f^"),
        ParamSpec(name="a", symbol="a", lower=0.0, upper=1.0,
                  meaning="share of deposits that depositors anticipate will be withdrawn in period 1",
                  default=1.0, default_origin="chosen",
                  default_reason="chosen: 1 is the anticipation of the source's bank run ('all agents "
                                 "panicking and trying to withdraw'); set it to t for the good "
                                 "equilibrium"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/261155",
        implemented_from="D. W. Diamond, P. H. Dybvig, 'Bank Runs, Deposit Insurance, and Liquidity', "
                         "Journal of Political Economy 91(3), 401-419 (1983): the published article, "
                         "read in full from the copy in the University of Chicago's repository; "
                         "Eqs. 2 and 3 and the suspension contract checked on page images",
        url="https://knowledge.uchicago.edu/records/3sa4m-hvw53", read="full",
        locations="Sec. II: technology (1 unit returns R > 1 in period 2 or 1 if interrupted in "
                  "period 1), types, Eq. 1a-1c (optimal sharing), the demand deposit contract with "
                  "sequential service in random order, Eq. 2 (V1) and Eq. 3 (V2), the good "
                  "equilibrium (r1 = c1*, f = t) and the run equilibrium, footnotes 6 and 7; "
                  "Sec. III: suspension of convertibility at f^ in [t, (R - r1) / (r1 (R - 1))]; "
                  "Sec. V: the example r1 = 2, f = 1",
        notes="The source is a game played once by a continuum of depositors of one bank; it has "
              "no network and no process in time, and nothing is random except who is impatient "
              "and the order of the line (the registry claims a static network, discrete time and "
              "a deterministic process). What is implemented is the source's contract and its "
              "equilibria: depositors hold a common anticipation of the share withdrawn, each "
              "patient depositor withdraws exactly when r1 exceeds V2 at that share (Eqs. 2 and "
              "3), and the anticipation is replaced by the resulting share until it is confirmed, "
              "which takes at most two rounds. That repetition is the definition of a Nash "
              "equilibrium applied to an anticipation; it is not an adjustment process of the "
              "source (REGISTRY_ISSUES 16.C.1). The comparison needs no utility function, so "
              "the model has none: welfare is not computed, and r1 is a free parameter; the "
              "source's optimal r1 = c1* depends on a utility that it leaves general (a helper "
              "gives c1* for power utilities). The registry lists a 'liquidation cost' as a key "
              "parameter; in the source a liquidated unit returns exactly 1 (footnote 7 mentions "
              "a lower value only as a remark), and what makes runs possible is r1 > 1. Exactly "
              "round(t N) depositors are impatient, as with the source's fixed t. With finitely "
              "many depositors the j-th in the line (from 0) is served if j / N is below the "
              "suspension point and the bank still holds a full payment; the source writes "
              "'<=' for suspension and '<' in Eq. 2, which agree on a continuum. Not "
              "implemented: a random share of impatient depositors (Sec. IV, a proposition "
              "without a contract to simulate) and deposit insurance financed by a tax (Sec. V), "
              "whose optimal tax needs the utility function.",
    ),
    analytic=("demand_deposit_period1_payoff", "demand_deposit_period2_payoff",
              "demand_deposit_run_threshold", "demand_deposit_equilibria",
              "demand_deposit_optimal_sharing_crra"),
    verification=(
        _T + "test_good_equilibrium_pays_the_optimal_consumptions",
        _T + "test_run_equilibrium_pays_one_on_average_and_exists_for_every_promise_above_one",
        _T + "test_outcome_follows_the_anticipation_as_the_payoffs_of_the_source_require",
        _T + "test_suspension_between_t_and_the_bound_leaves_one_equilibrium",
        _T + "test_everybody_withdrawing_from_a_promise_of_two_leaves_claims_of_one_unpaid",
        _T + "test_places_in_the_line_are_random",
    ),
)

FINANCE2_SPECS = (BANK_RUN,)

BLOCKED_FINANCE2: dict[str, str] = {
    "PM-318": "Credit chains in production networks: the source (Battiston, Delli Gatti, Gallegati, "
              "Greenwald, Stiglitz, J. Econ. Dyn. Control 31, 2061-2084 (2007), the published "
              "article from Columbia's repository, doi 10.7916/D8QJ7T6B) was read in full. It "
              "leaves rules of its simulation open: the capacity factor theta is not among the "
              "parameter settings, nor are the number of levels and of firms; how a missing input "
              "lowers a firm's output, which output counts as paid for, the net worth over which "
              "the entry level is averaged and the orders to an inactive supplier under strategy 2 "
              "are not stated; and its Figs. 6 and 7 give different growth rates for the same "
              "runs. A trial of the most literal reading (theta = 1, 4 levels of 250 firms) grows "
              "exponentially with strategy 2 faster than strategy 1, as in the source, but does "
              "not show the source's central result, bankruptcies passing from a firm to its "
              "customers and on across the network (Fig. 3): a customer of a firm that went "
              "bankrupt fails in the next period with probability 0.023 against 0.022 for any "
              "firm, and the size distribution under strategy 2 has a tail exponent of 0.75 to "
              "1.3, not 2.02. Choosing theta or another reading by fit would be guessing. Nothing is "
              "implemented (D-050); see REGISTRY_ISSUES 16.C.2.",
    "PM-258": "Kesten multiplicative process: the registry's source (H. Kesten, 'Random difference "
              "equations and renewal theory for products of random matrices', Acta Mathematica "
              "131, 207-248 (1973)) could not be read. The open copy listed, at Project Euclid, "
              "answered plain requests with an automated-access check and no article (two "
              "addresses); the Springer page of the article offers the PDF to subscribers only; "
              "the journal's present publisher answered HTTP 403; Unpaywall, OpenAlex and CORE "
              "list no other copy and a web search found none. A paper of 1973 has no preprint. "
              "No access check was evaded and no other text was used. Nothing was implemented; "
              "see REGISTRY_ISSUES 16.C.3.",
}
