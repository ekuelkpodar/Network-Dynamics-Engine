"""Specs of the banking package: interbank deposits under a liquidity shock
(PM-254, engine E11) and the leverage cycle (PM-252, engine E4, no network);
the credit-network financial accelerator (PM-225) is blocked.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import DepositRunRule, LeverageCycleRule, ModelSpec, ParamSpec, SourceRef

_AG = "tests/verification/test_e11_deposit_runs.py::"
_LC = "tests/verification/test_e4_leverage_cycle.py::"

_AG_CHOSEN = ("the source (working-paper version) gives no numbers. Chosen so that, with the other "
              "defaults, its three cases appear: on the ring of four banks with deposits of 0.25 "
              "every bank goes bankrupt (conditions 9 and 11 hold), on the complete network with "
              "deposits of 0.125 only the shocked bank does (condition 13 holds), and on two "
              "separate pairs the run stays within one pair")

DEPOSIT_RUNS = ModelSpec(
    id="PM-254", name="Allen-Gale interbank contagion", engine="E11",
    summary="Banks insure one another against withdrawals by holding deposits in each other. When "
            "slightly more depositors than planned withdraw in one bank, liquidity is short "
            "overall: every bank calls in its deposits, and a bank that cannot pay must sell its "
            "long-term asset at a loss and pays everyone less. The banks that hold its deposits "
            "lose in turn. Whether the loss stops at the first bank or brings down all of them "
            "depends on who holds deposits in whom.",
    rule=DepositRunRule(long_return="long_return", scrap_value="scrap_value",
                        early_fraction="early_fraction", short_asset="short_asset", shock="shock",
                        deposit="deposit"),
    params=(
        ParamSpec(name="long_return", symbol="R", lower=1.0, default=1.5, default_origin="chosen",
                  default_reason=_AG_CHOSEN, source_symbol="R",
                  meaning="what one unit put in the long asset returns at the last date (above 1)"),
        ParamSpec(name="scrap_value", symbol="r", lower=0.0, upper=1.0, default=0.25,
                  default_origin="chosen", default_reason=_AG_CHOSEN, source_symbol="r",
                  meaning="what one unit of the long asset fetches when it is liquidated at the "
                          "middle date"),
        ParamSpec(name="early_fraction", symbol="γ", lower=0.0, upper=1.0, default=0.5,
                  default_origin="chosen",
                  default_reason="the source gives no numbers; γ is the mean of the high and the low "
                                 "share of early consumers, here 0.75 and 0.25, which also gives the "
                                 "deposit of 0.25",
                  source_symbol="γ = (ω_H + ω_L) / 2",
                  meaning="share of a bank's consumers that withdraw at the middle date in the "
                          "state studied (the average over the normal states)"),
        ParamSpec(name="short_asset", symbol="y", lower=0.0, upper=1.0, default=0.5,
                  default_origin="chosen",
                  default_reason="the source fixes y by the first-order condition u'(c1) = R u'(c2) "
                                 "(Sec. 3) for a utility function it leaves general; for the "
                                 "logarithm this gives c2 = R c1 and so y = γ = 0.5, c1 = 1, c2 = R",
                  source_symbol="y",
                  meaning="what a bank holds in the short asset per unit of deposits; the rest, "
                          "x = 1 - y, is in the long asset. It sets the contract: c1 = y / γ early, "
                          "c2 = R x / (1 - γ) late"),
        ParamSpec(name="shock", symbol="ε", lower=0.0, upper=1.0, default=0.1, default_origin="chosen",
                  default_reason=_AG_CHOSEN + ". With the defaults a bank on its own survives a "
                                 "shock of up to 0.05",
                  source_symbol="ε",
                  meaning="extra share of consumers that withdraw early in the banks where the run "
                          "starts"),
        ParamSpec(name="deposit", symbol="z", lower=0.0, default=0.25, default_origin="chosen",
                  default_reason="the source's z = ω_H - γ, the smallest deposit that lets the ring "
                                 "of its Fig. 2 share liquidity (Sec. 4.2), with ω_H = 0.75 and "
                                 "γ = 0.5; its complete network (Sec. 4.1) uses z / 2 = 0.125 per link",
                  source_symbol="z",
                  meaning="size of the deposit a link stands for when the network has no weights "
                          "(with weights, each link's weight is the deposit)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1086/262109",
        implemented_from="F. Allen and D. Gale, 'Financial Contagion', working paper dated 'May "
                         "1998; revised October 1998' (37 pages), the authors' preprint of the "
                         "article with the registry's DOI (Journal of Political Economy 108, 1-33, "
                         "2000), from the open copy listed for it",
        url="http://www.dklevine.com/archive/fc-sim~1.pdf", read="full",
        locations="Sec. 2: assets, returns R and r, consumers, Table 1; Sec. 3: first best, Eqs. "
                  "1-5; Sec. 4: deposit contract, interbank deposits z/2 (complete) and z (ring), "
                  "budget constraints; Sec. 5: state S-bar (Table 2), bankruptcy rule and pro rata "
                  "liquidation, pecking order and condition 6, liquidation values Eq. 7, buffer "
                  "b(ω), conditions 8, 9, 11, bound Eq. 10, Proposition 2 and its proof; Sec. 6: "
                  "Eqs. 12-13; Sec. 7: the disconnected structure; Sec. 8.2-8.3: many regions, "
                  "other structures, deposits bought with deposits; Figs. 1-5",
        notes="The published article was not accessible and was not compared with the working "
              "paper. The text layer of the file is encoded with shifted characters; it was decoded "
              "and the equations were checked against page images. The source treats four regions "
              "and proves bounds; the engine applies its rules (Eq. 7, the buffer, the bankruptcy "
              "condition used in Step 2 of the proof of Proposition 2) to any number of banks and "
              "computes the outcome exactly. Of the continuation equilibria it finds the one with "
              "the fewest bankruptcies; Proposition 2 is about every equilibrium, and when it "
              "applies this one has all banks bankrupt too. The source does not give the "
              "utility function or any numbers, so every default is chosen. Not modelled: the "
              "normal states S1 and S2 (nothing fails in them) and the choice of the contract at "
              "date 0, which enters through the short asset y.",
    ),
    analytic=("deposit_run_buffer", "deposit_run_contract", "deposit_run_liquidation_value",
              "deposit_run_shock_threshold"),
    verification=(
        _AG + "test_defaults_are_the_constants_used_here",
        _AG + "test_ring_of_four_all_bankrupt_at_y_plus_rx",
        _AG + "test_complete_network_contains_the_run",
        _AG + "test_disconnected_pairs_contain_the_run",
        _AG + "test_small_shock_is_absorbed_by_the_buffer",
        _AG + "test_thresholds_follow_conditions_8_11_and_13",
        _AG + "test_the_scrap_values_tested_cover_all_three_regimes",
        _AG + "test_double_deposits_spill_more",
        _AG + "test_matches_enumeration_of_all_equilibria",
        _AG + "test_what_the_model_refuses",
    ),
    notes="An arrow u -> v of weight w means that bank v holds w of deposits in bank u (u owes v), "
          "as for the other models of engine E11; the arrows in the source's figures point the "
          "other way. An undirected link is a pair of equal deposits. Every bank must hold as much "
          "in other banks as they hold in it (deposits are paid for with deposits, source Secs. 4 "
          "and 8.3): any undirected network qualifies, a directed one must have equal weight in "
          "and out at every node. The source's structures: ring of four (Fig. 2) with z = 0.25; "
          "complete network of four (Fig. 1) with z = 0.125; two separate pairs (Fig. 3) with "
          "z = 0.25. The start nodes are the banks hit by the shock. The run has no randomness "
          "beyond the choice of start nodes. A bank exactly at the edge of its buffer survives.",
)

_LC_TABLE = "Table 2 ('Overview of simulation parameters for the variable equity model')"

LEVERAGE_CYCLE = ModelSpec(
    id="PM-252", name="Leverage cycle", engine="E4",
    summary="A bank borrows to hold an asset and sets its borrowing by the risk it has recently "
            "seen in the asset's price. Calm prices let it borrow and buy more, which lifts the "
            "price and looks calm again; the first sharp move makes it sell, which moves the price "
            "further. The result is a slow rise of price and leverage followed by a crash, over "
            "and over.",
    rule=LeverageCycleRule(
        riskiness="alpha", memory="delta", cyclicality="b", risk_offset="sigma0",
        equity_target="E0", initial_leverage="lambda0", bank_weight="w_B", initial_ownership="n0",
        equity_adjustment="xi", reversion="rho", noise="eta", policy_strength="theta",
        policy_relaxation="rho_alpha", policy_memory="delta_alpha", initial_variance="variance0"),
    params=(
        ParamSpec(name="alpha", symbol="α", lower=0.0, default=0.1, default_origin="source",
                  default_reason="the example runs of Fig. 5 ('Example path, α: 0.1, δ: 0.1'); the "
                                 "table says 'see run'. Sec. 2.1.4: a 99% value-at-risk gives about "
                                 "0.42 for normal returns and 0.14 for the heaviest tails",
                  source_symbol="α",
                  meaning="the bank's riskiness: its target leverage is α (σ² + σ0)^b. With the "
                          "policy rule switched on this is the level α0 the riskiness is pulled back to"),
        ParamSpec(name="delta", symbol="δ", lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason="the example runs of Fig. 5 ('δ: 0.1'), also the value of Table 1",
                  source_symbol="δ",
                  meaning="weight of the latest squared price change in the bank's estimate of the "
                          "variance; a small value is a long memory (a long risk horizon)"),
        ParamSpec(name="b", symbol="b", default=-0.5, default_origin="source",
                  default_reason="caption of Fig. 5: 'b = -0.5 and σ0 = 0' (leverage inversely "
                                 "proportional to the perceived standard deviation)",
                  source_symbol="b",
                  meaning="cyclicality: the power of the perceived variance in the target leverage. "
                          "Negative: leverage falls when risk rises (pro-cyclical); positive: it rises"),
        ParamSpec(name="sigma0", symbol="σ0", lower=0.0, default=0.0, default_origin="source",
                  default_reason="caption of Fig. 5: 'b = -0.5 and σ0 = 0'",
                  source_symbol="σ_0",
                  meaning="amount added to the perceived variance in the target leverage; with a "
                          "negative b it caps leverage at α σ0^b"),
        ParamSpec(name="E0", symbol="E0", lower=0.0, default=10.0, default_origin="source",
                  default_reason=_LC_TABLE + ": bank equity target 10",
                  source_symbol="E_0",
                  meaning="the bank's equity at the start, and the level its equity is steered "
                          "back to by transfers from or to the noise trader"),
        ParamSpec(name="lambda0", symbol="λ0", lower=0.0, default=5.0, default_origin="source",
                  default_reason=_LC_TABLE + ": initial bank leverage 5",
                  source_symbol="λ_0",
                  meaning="the bank's assets divided by its equity at the start; with E0, w_B and n0 "
                          "it fixes the starting price λ0 E0 w_B / n0"),
        ParamSpec(name="w_B", symbol="w_B", lower=0.0, upper=1.0, default=0.05, default_origin="source",
                  default_reason=_LC_TABLE + ": bank stock weight 0.05",
                  source_symbol="w_B",
                  meaning="share of its assets the bank keeps in the asset; the rest is cash"),
        ParamSpec(name="n0", symbol="n0", lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason=_LC_TABLE + ": initial stock ownership 0.1",
                  source_symbol="n_0",
                  meaning="share of the asset the bank owns at the start; the noise trader owns the rest"),
        ParamSpec(name="xi", symbol="ξ", lower=0.0, default=1.2, default_origin="source",
                  default_reason=_LC_TABLE + ": bank equity adjustment rate 1.2",
                  source_symbol="ξ",
                  meaning="each step the bank receives ξ times the gap between E0 and its equity "
                          "from the noise trader (0 switches the transfer off)"),
        ParamSpec(name="rho", symbol="ρ", lower=0.0, default=0.9, default_origin="source",
                  default_reason=_LC_TABLE + ": portfolio balance parameter 0.9",
                  source_symbol="ρ",
                  meaning="speed at which the noise trader's weight in the asset returns to 0.5"),
        ParamSpec(name="eta", symbol="η", lower=0.0, default=0.01, default_origin="source",
                  default_reason=_LC_TABLE + ": standard deviation Brownian motion 0.01. The source's "
                                 "'deterministic case' keeps the noise trader's weight fixed: η = 0",
                  source_symbol="η",
                  meaning="size of the random part of the relative change of the noise trader's "
                          "weight per step; 0 gives a run without randomness"),
        ParamSpec(name="theta", symbol="θ", lower=0.0, default=0.0, default_origin="source",
                  default_reason="Sec. 4.2: 'θ = 0 ... is equivalent to the case where α(t) is "
                                 "pre-determined and fixed', the case of all runs but those of "
                                 "Sec. 4.2.3 (which use θ up to 7, and 3.0 in Fig. 9)",
                  source_symbol="θ",
                  meaning="strength of the regulator's policy rule: each step the riskiness falls "
                          "by θ times the recent price trend (so it rises while prices fall). 0 "
                          "keeps the riskiness fixed. The source prints the term with the opposite "
                          "sign; see the notes"),
        ParamSpec(name="rho_alpha", symbol="ρ_α", lower=0.0, default=0.5, default_origin="source",
                  default_reason=_LC_TABLE + ": relaxation rate 0.5",
                  source_symbol="ρ_α",
                  meaning="share of the gap between the riskiness and its level α that closes each "
                          "step under the policy rule"),
        ParamSpec(name="delta_alpha", symbol="δ_α", lower=0.0, upper=1.0, default=0.2,
                  default_origin="source",
                  default_reason="the example of Sec. 4.2.3 and Fig. 9: 'δ_α = 0.2'; the table says "
                                 "'see run'. Has no effect while θ = 0",
                  source_symbol="δ_α",
                  meaning="weight of the latest price change in the regulator's estimate of the "
                          "price trend"),
        ParamSpec(name="variance0", symbol="σ²(0)", lower=0.0, default=0.0004, default_origin="chosen",
                  default_reason="the source does not give the starting value. 0.0004 is the "
                                 "variance at which the target leverage α σ^(2b) equals the initial "
                                 "leverage 5 for α = 0.1 and b = -0.5. The cycle that the run "
                                 "settles on does not depend on it",
                  meaning="the bank's perceived variance at the start"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jedc.2014.09.015",
        implemented_from="C. Aymanns and J. D. Farmer, 'The dynamics of the leverage cycle', "
                         "arXiv:1407.5305v2 (19 August 2014), the authors' preprint of the article "
                         "with the registry's DOI (Journal of Economic Dynamics and Control 50, "
                         "155-179, 2015); read from its TeX source and figure files",
        url="https://arxiv.org/abs/1407.5305v2", read="full",
        locations="Sec. 2 (the multi-asset model: accounting, variance estimate, value-at-risk "
                  "and target leverage, noise trader, market clearing); Sec. 3.1 (set-up, Table "
                  "1); Sec. 4.1 (constant equity model, its Jacobian); Sec. 4.2 (variable equity "
                  "model: its equations, the equity redistribution, the policy rule, Table 2, "
                  "Figs. 5-10 and the runs behind them); appendices A-C. Sections numbered as in "
                  "the preprint; figures by order of appearance",
        notes="All of the preprint was read. The publisher's copy was refused to an automated "
              "request (HTTP 403) and was not compared with the preprint. Implemented: the variable equity model of "
              "Sec. 4.2 (one bank, one noise trader, one asset), with the policy rule and the "
              "leverage cap. Not implemented: the multi-asset model of Sec. 2 with dividends and "
              "portfolio choice, and the constant equity map of Sec. 4.1. The registry lists a "
              "static network; the source has none. Misprint: the source's equation for p(t+1) "
              "has the noise trader's old weight w_N(t) in the denominator; the market-clearing "
              "condition it solves (Sec. 2.4) gives the new weight w_N(t+1), and only that "
              "reproduces the stochastic panel of Fig. 5: over 5000 steps the figure shows prices "
              "from about 21.5 to 28.7 and leverage from about 2.2 to 8.3; 20 runs with w_N(t+1) "
              "gave lowest prices 20.7 to 21.8, highest prices 28.3 to 29.6, lowest leverage 1.8 "
              "to 2.4 and highest leverage 7.7 to 8.8, while 20 runs with w_N(t) gave highest "
              "prices 32.0 to 34.0 and highest leverage 10.2 to 11.6. The deterministic panel, "
              "which does not depend on this, is reproduced to the reading accuracy of the figure (price 21.35 to 34.39, leverage "
              "1.33 to 14.36, about 73 steps per cycle). Second misprint: the policy rule is printed "
              "as dα(t+1) = ρ_α (α0 - α(t)) + θ q(t), which raises the riskiness while prices rise; "
              "the abstract, the introduction, Sec. 4.2 and the conclusion all say the opposite "
              "('increase α(t) when prices fall and decrease α(t) when prices rise'), so the term "
              "is taken with a minus sign. With α0 = 0.5, δ_α = 0.2, θ = 3 (Fig. 9) the minus "
              "sign lowered the variation of the price from 0.107 to 0.073 on average over 6 runs "
              "(highest price 48.7 to 44.4; the figure's 500 steps show about 48 and 42), the "
              "printed plus sign raised it to 0.157. Not reproduced, and not asserted: the border "
              "between bankruptcy and instability in Fig. 7. For b = -0.5 the figure shows "
              "bankruptcy up to a riskiness of about 35 and instability above; here, without "
              "noise, the bank goes bankrupt from 0.7 to 130 and the run is unstable from 150, "
              "and the lower border moves with the starting variance (bankruptcy from 3 with a "
              "starting variance of 0.01), which the source does not give. The order of the "
              "regions (cycles, bankruptcy, instability; a fixed point for b = 0.5 and low "
              "riskiness) is as in the figure. Derived, not stated: the starting price "
              "λ0 E0 w_B / n0 = 25 (the leverage the source plots is assets over equity) and the "
              "noise trader's starting weight 0.5, the level it reverts to. See REGISTRY_ISSUES "
              "15.E.2 to 15.E.4.",
    ),
    analytic=("leverage_cycle_initial_price", "leverage_cycle_market_price", "leverage_cycle_target"),
    verification=(
        _LC + "test_defaults_are_those_of_the_source",
        _LC + "test_first_step_by_hand",
        _LC + "test_every_step_clears_the_market_of_the_full_model",
        _LC + "test_deterministic_cycle_of_figure_5",
        _LC + "test_stochastic_ranges_of_figure_5",
        _LC + "test_leverage_cap_and_policy_rule",
        _LC + "test_bankruptcy_and_instability_end_the_run",
    ),
    notes="No network: one bank and one noise trader trade one asset. The run stops at the step "
          "limit (5000 steps unless set otherwise, the length of the source's runs), or earlier "
          "when the bank's equity is used up (bankrupt = 1) or the price stops being a positive "
          "finite number (unstable = 1). price_variation is the standard deviation of the price "
          "over its mean, leaving out the first fifth of the run, the measure of the source's "
          "Figs. 6-8. With η = 0 the run has no randomness.",
)

BANKING_SPECS = (DEPOSIT_RUNS, LEVERAGE_CYCLE)

BLOCKED_BANKING: dict[str, str] = {
    "PM-225": "Credit-network financial accelerator: the registry's source (Delli Gatti, Gallegati, "
              "Greenwald, Russo, Stiglitz, J. Econ. Dyn. Control 34, 1627-1650 (2010); the published "
              "article, read from the open copy at doi.org/10.7916/d82n5c4f, Secs. 1 to 8.2 in full "
              "and the tables of Sec. 8.3) does not state its simulation in full, and its equations "
              "read literally do not give its results. Open: the leverage in the trade-credit rate "
              "of Eq. 3; the interest rate and the profit of a firm that needs no loan (the leverage "
              "of Eqs. 7 and 9 is then negative and its power in Eqs. 8 and 10 undefined); the net "
              "worth of entrants ('uniform with mean 1'); the order of partner choice and "
              "production; what a bankrupt lender's borrowers owe. Trials with 500, 250 and 100 "
              "agents over 1000 periods, 3 runs each: with Eqs. 4 to 16 as printed (a loan "
              "of wage bill minus net worth even when negative, net worth plus 'profit' of Eqs. 11 "
              "to 15) aggregate output grows by a factor of 1.87 every period until it passes 1e200 "
              "at period 724, and no firm ever fails; with no loan for self-financed firms output "
              "grows by 4.1% a period to 7e20 and nothing ever fails. The source reports a mean "
              "growth rate of 0.001, a standard deviation of 0.078, skewness -0.45 and failure "
              "probabilities of 6.6% (downstream firms), 2.0% (upstream) and 0.8% (banks) per "
              "period (Table 3). A third reading that departs from the printed equations (wages "
              "always paid, interest only on the loan) came close on some of these (growth 0.0005 "
              "to 0.002, standard deviation 0.08 to 0.10, skewness -0.52 to -0.56, downstream "
              "failures 6.6%) but not on others (upstream 0.3% to 0.9%), and it is a guess at "
              "what the authors' program did. Nothing was implemented (D-050). See REGISTRY_ISSUES "
              "15.E.5.",
}
