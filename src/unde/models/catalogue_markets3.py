"""Specifications of the network coordination game (PM-056, engine E2) and of
liquidity hoarding (PM-138, engine E2), and the reason proportional response
dynamics (PM-298) is blocked.  Listed in :data:`unde.models.catalogue.SPECS`
and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import FundingWithdrawalRule, ModelSpec, ParamSpec, SourceRef, ThresholdPlayRule

_T = "tests/verification/test_batch17_markets3.py::"

NETWORK_COORDINATION = ModelSpec(
    id="PM-056", name="Network coordination game", engine="E2",
    summary="Everybody plays one of two actions with all neighbours and, each period, takes the "
            "best reply to what the neighbours did the period before: action 1 if at least a "
            "share q of them played it. Whether action 1 can spread from a small group to "
            "everybody depends on q and on the shape of the network, never for q above 1/2.",
    rule=ThresholdPlayRule(states=("action 0", "action 1"), threshold="q", revision="revision"),
    params=(
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0,
                  meaning="share of a player's neighbours that must play action 1 for action 1 to "
                          "be a best reply; with payoffs u(a, a') it is (u(0,0) - u(1,0)) / "
                          "((u(0,0) - u(1,0)) + (u(1,1) - u(0,1)))",
                  default=0.3, default_origin="chosen",
                  default_reason="chosen: the source treats q as a free parameter in (0, 1) and "
                                 "gives it no value. 0.3 lies between the contagion thresholds of "
                                 "two lattices of the source's Table 1 and Example 2 (1/4 with 4 "
                                 "neighbours, 3/8 with 8), so the default shows contagion on one "
                                 "and none on the other, and no node of degree below 10 can be "
                                 "exactly indifferent",
                  source_symbol="q"),
        ParamSpec(name="revision", symbol="", kind="choice", choices=("best-reply", "keep-action-1"),
                  meaning="best-reply: every player takes the best reply each period, so a player "
                          "on action 1 can return to action 0. keep-action-1: a player that has "
                          "taken action 1 stays with it",
                  default="best-reply", default_origin="source",
                  default_reason="Sec. 2: 'Players are assumed to revise their actions according "
                                 "to deterministic best response dynamics' (the operator Π_q); "
                                 "keep-action-1 is the monotone operator Π+_q of Sec. 5, which has "
                                 "the same contagion threshold (Lemma 2)",
                  source_symbol="Π_q, Π+_q"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1467-937x.00121",
        implemented_from="S. Morris, 'Contagion', Review of Economic Studies 67(1), 57-78 (2000): "
                         "the published article, read from a copy of the journal's PDF kept on a "
                         "course page of IASI-CNR (the publisher's page was not requested; "
                         "OpenAlex lists no open copy)",
        url="https://www.iasi.cnr.it/~vbonifaci/semcn/Morris2000.pdf", read="sections",
        locations="Secs. 1-8 in full: Sec. 2 (local interaction system, payoff matrix 2.1, q, the "
                  "best response operator Π_q, the tie rule 'action 1 is chosen if a player is "
                  "indifferent', Definition 1), Sec. 3 (Examples 1-5 and Table 1), Sec. 4.1 "
                  "(cohesion), Sec. 5 (Π+_q, Propositions 1-4, Corollaries 1-3), Sec. 6 "
                  "(equilibrium, Definition 5), Sec. 7 (the two-cycle on a line; revision "
                  "sequences). Appendix: Lemmas 1 and 2 read, the remaining proofs skimmed",
        notes="The source studies an infinite population; its results are statements about "
              "infinite networks. Implemented is its dynamic, which is defined for any network: "
              "all players at once take the best reply to the previous period, with the source's "
              "tie rule. On a finite network the run ends at an equilibrium or at two "
              "configurations that alternate (the source's own example of a two-cycle on a line, "
              "Sec. 7). A player without neighbours has no best reply in the source (it assumes a "
              "connected network); here it keeps its action. Link weights are refused: the "
              "source's players count every neighbour the same (weights are named in its "
              "conclusion as an extension only). The registry lists the multilayer substrate and "
              "'payoffs a and b'; the source has one network and only the ratio q of payoff "
              "differences matters. Not implemented: best-response sequences with random revision "
              "times (Sec. 7.1), random initial conditions as a separate threshold (Sec. 7.2; any "
              "random set of starting nodes can be given) and mutations (Sec. 7.3), which the "
              "source discusses without defining a process of its own.",
    ),
    analytic=("coordination_threshold_lattice", "coordination_threshold_regions",
              "coordination_threshold_hierarchy", "coordination_threshold_bounds"),
    verification=(
        _T + "test_best_reply_operator_matches_exact_set_calculation",
        _T + "test_line_examples_of_the_source",
        _T + "test_contagion_thresholds_of_lattices_table_1",
        _T + "test_nearest_neighbour_lattices_example_2",
        _T + "test_contagion_threshold_of_regions",
        _T + "test_contagion_threshold_of_hierarchy",
        _T + "test_cohesive_group_never_switches_and_no_contagion_above_one_half",
        _T + "test_monotone_operator_spreads_where_best_replies_die_out",
    ),
)

_TABLE = "Table 1 (baseline calibration)"

LIQUIDITY_HOARDING = ModelSpec(
    id="PM-138", name="Liquidity hoarding", engine="E2",
    summary="Banks lend to each other without security. A bank that runs short of liquidity "
            "withdraws what it has lent to other banks, which can leave those short in turn. "
            "Whether one bank's trouble freezes the whole interbank market depends on liquid "
            "assets, on the haircut on collateral and on how the lending links are spread.",
    rule=FundingWithdrawalRule(states=("liquid", "hoarding"), liquid="liquid_assets",
                               collateral="collateral_assets", reverse_repo="reverse_repo_assets",
                               interbank="interbank_liabilities", initial_haircut="initial_haircut",
                               haircut="haircut", own_haircut="own_haircut", shock="liquidity_shock",
                               withdrawn="withdrawal"),
    params=(
        ParamSpec(name="liquid_assets", symbol="A^L", kind="scalar-or-node-vector", lower=0.0,
                  meaning="fully liquid assets of a bank as a share of its balance sheet; one "
                          "number for all banks or one per bank",
                  default=0.02, default_origin="source", source_symbol="A_i^L",
                  default_reason=_TABLE + ": 'Unencumbered fully liquid assets, 2% of balance sheet'"),
        ParamSpec(name="collateral_assets", symbol="A^C", kind="scalar-or-node-vector", lower=0.0,
                  meaning="assets that can be used as collateral in repo borrowing, at a haircut; "
                          "share of the balance sheet, one number or one per bank",
                  default=0.1, default_origin="source", source_symbol="A_i^C",
                  default_reason=_TABLE + ": 'Collateral assets, 10% of balance sheet'"),
        ParamSpec(name="reverse_repo_assets", symbol="A^RR", kind="scalar-or-node-vector", lower=0.0,
                  meaning="secured lending by the bank, whose collateral it can use again to "
                          "borrow; share of the balance sheet, one number or one per bank",
                  default=0.11, default_origin="source", source_symbol="A_i^RR",
                  default_reason=_TABLE + ": 'Reverse repo assets, 11% of balance sheet'"),
        ParamSpec(name="interbank_liabilities", symbol="L^IB", kind="scalar-or-node-vector", lower=0.0,
                  meaning="unsecured borrowing from other banks, spread evenly over the bank's "
                          "lenders; share of the balance sheet, one number or one per bank",
                  default=0.15, default_origin="source", source_symbol="L_i^IB",
                  default_reason=_TABLE + ": 'Unsecured interbank liabilities, 15% of balance sheet'"),
        ParamSpec(name="initial_haircut", symbol="h₀", lower=0.0, upper=1.0,
                  meaning="aggregate haircut at which the banks borrowed against all their "
                          "collateral before the run; it fixes their repo liabilities",
                  default=0.1, default_origin="source", source_symbol="h",
                  default_reason=_TABLE + ": 'Aggregate haircut, 0.1'; Sec. 4: 'the initial "
                                          "aggregate haircut, h, is 0.1 [...] repo liabilities "
                                          "comprise 20% of the balance sheet initially' (Eq. 4)"),
        ParamSpec(name="haircut", symbol="h", lower=0.0, upper=1.0,
                  meaning="aggregate haircut during the run; above the initial haircut it is an "
                          "aggregate haircut shock that drains liquidity from every bank",
                  default=0.1, default_origin="source", source_symbol="h",
                  default_reason="Sec. 4.1 (Experiment 1): 'We hold aggregate haircuts constant', "
                                 "so the haircut stays at the initial 0.1; Experiment 2 raises it "
                                 "to 0.2"),
        ParamSpec(name="own_haircut", symbol="hᵢ", kind="scalar-or-node-vector", lower=0.0, upper=1.0,
                  meaning="haircut applied to one bank's collateral on top of the aggregate "
                          "haircut; one number for all banks or one per bank",
                  default=0.0, default_origin="source", source_symbol="h_i",
                  default_reason=_TABLE + ": 'Bank-specific haircut, 0'"),
        ParamSpec(name="liquidity_shock", symbol="ε", kind="scalar-or-node-vector",
                  meaning="liquidity a bank loses for reasons of its own; share of the balance "
                          "sheet, one number for all banks or one per bank",
                  default=0.0, default_origin="source", source_symbol="ε_i",
                  default_reason=_TABLE + ": 'Idiosyncratic liquidity shock, 0'"),
        ParamSpec(name="withdrawal", symbol="λ", lower=0.0, upper=1.0,
                  meaning="fraction of its deposit at another bank that a hoarding bank withdraws",
                  default=1.0, default_origin="source", source_symbol="λ",
                  default_reason=_TABLE + ": 'Proportion of deposits withdrawn by hoarding banks, "
                                          "1'; Sec. 3.3: 'we set λ = 1 to generate the sharpest "
                                          "possible results'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jmoneco.2011.05.005",
        implemented_from="P. Gai, A. Haldane, S. Kapadia, 'Complexity, concentration and "
                         "contagion', Journal of Monetary Economics 58(5), 453-470 (2011), read as "
                         "the authors' version of 1 August 2011 published by the Bank of England "
                         "('Forthcoming in Journal of Monetary Economics, 58(5)'), 34 pages",
        url="https://www.bankofengland.co.uk/-/media/boe/files/paper/2011/"
            "complexity-concentration-contagion-paper.pdf",
        read="full",
        locations="Sec. 3.1 (directed lending links, j_i and k_i), Sec. 3.2 (balance sheet, "
                  "haircuts, rehypothecation), Sec. 3.3 (Eq. 1, the liquidity condition; hoarding; "
                  "λ; equal withdrawal from all counterparties), Sec. 3.4 (Eqs. 2 and 3, the "
                  "tipping point), Sec. 4 (Eq. 4, set-up of the simulations, the 10% definition of "
                  "a systemic episode, Experiments 1-6 and Policy Exercises 1-4), Table 1; "
                  "Figs. 6-10 and Eq. 1 read on page images (the text layer drops the symbols "
                  "λ, μ and the minus signs)",
        notes="Not checked against the printed article. A link u -> v means that bank u lends "
              "to bank v. The banks chosen at the start hoard whatever their balance sheet: this "
              "is the source's 'very large adverse idiosyncratic haircut shock which causes it to "
              "start hoarding'. A bank whose liquidity condition fails before anybody has "
              "withdrawn (possible after an aggregate haircut shock, or with a shock of its own) "
              "also hoards from the start; the source does not spell this case out but its Eq. 1 "
              "implies it. Eq. 1 calls a bank liquid when the expression is strictly positive, so "
              "a bank that is left with exactly nothing hoards; Eqs. 2 and 3, derived from it, "
              "are written with strict inequalities the other way and so place that bank on the "
              "other side. Eq. 1 is followed ('equation (1) at the centre of the propagation "
              "dynamics'); with it the source's Fig. 6 is reproduced, with the other reading it "
              "is not (REGISTRY_ISSUES 20.D.2). New interbank borrowing L^N is 0 throughout the "
              "source and is not a parameter here. The model is deterministic once the network "
              "and the starting banks are given; the source's frequencies are over 1000 networks "
              "drawn afresh, so an ensemble on one network varies only the starting bank. Not "
              "implemented: partial withdrawal equal to the bank's own shortfall plus half of "
              "the rest (Policy Exercise 4), which the source describes in one sentence without "
              "an equation; a constant fraction λ below 1 is available. The liquidity rules of "
              "Policy Exercises 1-3 are parameter settings (liquid assets, also one value per "
              "bank). The source's geometric networks (Figs. 7-10) are not built by any generator "
              "of this package and those figures were not compared.",
    ),
    analytic=("hoarding_liquidity_buffer", "hoarding_repo_liabilities", "hoarding_tipping_degree"),
    verification=(
        _T + "test_hoarding_on_hand_worked_networks",
        _T + "test_hoarding_matches_direct_evaluation_of_the_liquidity_condition",
        _T + "test_tipping_point_of_equation_3_on_regular_networks",
        _T + "test_figure_6_frequency_and_extent_on_poisson_networks",
        _T + "test_bank_short_before_any_withdrawal_hoards_from_the_start",
    ),
)

MARKETS3_SPECS = (NETWORK_COORDINATION, LIQUIDITY_HOARDING)

BLOCKED_MARKETS3: dict[str, str] = {
    "PM-298": "Proportional response dynamics: the registry's source (F. Wu, L. Zhang, "
              "'Proportional response dynamics leads to market equilibrium', STOC 2007, "
              "pp. 354-363, doi 10.1145/1250790.1250844) could not be read. The ACM page "
              "answered a plain request for the PDF with HTTP 403; OpenAlex, Unpaywall and "
              "Semantic Scholar list no open copy; the two authors' copies recorded by CORE and "
              "CiteSeerX (an HP Labs page and a Microsoft Research page, file p2m-c.pdf) no "
              "longer exist, and CiteSeerX itself now redirects to an archive snapshot, which "
              "the session's network policy refused (not tried another way). Two files that a "
              "search offered under similar names are a different paper (Birnbaum, Devanur and "
              "Xiao) and were discarded; later papers by Zhang and others on the Fisher market "
              "are different papers too. No substitute was used and nothing was implemented; "
              "see REGISTRY_ISSUES 20.D.3.",
}
