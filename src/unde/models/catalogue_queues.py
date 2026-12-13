"""Spec of the zero-intelligence order book (PM-223, engine E9), and the
reasons why two other models of the same work package are not implemented:
packet routing with queues (PM-155) and the El Farol bar problem (PM-208).

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OrderBookRule, ParamSpec, SourceRef

_T = "tests/verification/test_batch14_queues.py::"
_NO_VALUE = ("the source runs no simulation of its own and prints no value of this parameter; "
             "chosen here: ")

ORDER_BOOK = ModelSpec(
    id="PM-223", name="Zero-intelligence order book", engine="E9",
    summary="A market in which nobody thinks. Orders to buy and to sell arrive at random: some "
            "trade at once against the best waiting order (market orders), others wait at a "
            "random price until they are hit or withdrawn (limit orders). The gap between the "
            "best buying and selling prices, and the way prices move, follow from the arrival "
            "rates alone.",
    rule=OrderBookRule(market_rate="market_rate", limit_density="limit_density",
                       cancel_rate="cancel_rate", order_size="order_size", tick="tick",
                       levels="levels"),
    params=(
        ParamSpec(name="market_rate", symbol="μ", source_symbol="μ", lower=0.0,
                  unit="shares per unit of time",
                  meaning="arrival rate of market orders, buying and selling together (half each)",
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUE + "1, which with the order size 1 makes the unit of "
                                 "time the mean time between market orders"),
        ParamSpec(name="limit_density", symbol="α", source_symbol="α", lower=0.0,
                  unit="shares per unit of price and of time",
                  meaning="arrival rate of limit orders of one side (buy, or sell) per unit of "
                          "price; buy orders arrive at every price below the best ask, sell "
                          "orders at every price above the best bid",
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUE + "1, which with μ = 1 makes the source's price scale "
                                 "p_c = μ/α the unit of price"),
        ParamSpec(name="cancel_rate", symbol="δ", source_symbol="δ", lower=0.0,
                  unit="per unit of time",
                  meaning="rate at which each waiting limit order is cancelled",
                  default=0.05, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.05, so that the granularity ε = σδ/μ is 0.05. "
                                 "The Supplementary Material ('Longitudinal vs. cross-sectional "
                                 "tests') says that for its stocks σ/μ is typically less than a "
                                 "minute and 1/δ a few minutes to a few hours, which puts ε "
                                 "between a few thousandths and a few tenths"),
        ParamSpec(name="order_size", symbol="σ", source_symbol="σ", lower=0.0, unit="shares",
                  meaning="size of every order, market or limit",
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUE + "1, the unit of shares"),
        ParamSpec(name="tick", symbol="dp", source_symbol="dp", lower=0.0, unit="price",
                  meaning="distance between neighbouring prices (prices are logarithms of money "
                          "prices in the source)",
                  default=0.01, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.01 of the price scale p_c. The source bases its "
                                 "predictions on the limit of a vanishing tick and says the tick "
                                 "matters much less than the granularity; here the mean spread "
                                 "with dp/p_c = 0.01 was within 4 per cent of that with 0.001"),
        ParamSpec(name="levels", symbol="L", lower=16.0, upper=1_000_000.0, unit="price levels",
                  meaning="number of price levels the simulation keeps around the best prices (a "
                          "whole number). The model's price axis has no end; levels beyond the "
                          "window are replaced by their undisturbed stationary state",
                  default=4000.0, default_origin="chosen",
                  default_reason="not a parameter of the source, whose price axis is infinite; "
                                 "chosen here: 4000 levels, 40 times the price scale p_c with the "
                                 "default tick. Mean spreads did not depend on the window from "
                                 "about 15 times the spread upwards (REGISTRY_ISSUES 17.C.2)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.2139/ssrn.483603",
        implemented_from="Farmer, Patelli, Zovko, 'The Predictive Power of Zero Intelligence in "
                         "Financial Markets' (the SSRN working paper the registry cites; later "
                         "PNAS 102, 2254 (2005)); read as the authors' arXiv version "
                         "cond-mat/0309233v2 (dated 9 February 2004, same title and authors), "
                         "from its TeX source",
        url="https://arxiv.org/abs/cond-mat/0309233", read="full",
        locations="Sec. I.A 'Continuous double auction' and Fig. 1 with caption: market and limit "
                  "orders, best bid and ask, where new orders may be placed; Sec. I.B 'Review of "
                  "model': order size σ, market order rate μ (shares per time), limit order rate "
                  "density α (shares per price per time), cancellation rate δ, tick dp, equal "
                  "rates for buying and selling, Poisson processes, buy limit orders on "
                  "-∞ < p < a(t) and sell limit orders on b(t) < p < ∞; Eq. (1) and the function "
                  "f(ε) = 0.28 + 1.86 ε^(3/4) below it; Eq. (2); Supplementary Material, "
                  "'Additional background information on the model': the scales p_c = μ/α, "
                  "N_c = μ/δ, t_c = 1/δ, the two ratios ε and dp/p_c, anti-correlated price "
                  "changes; 'Measurement of model parameters': μ counts the market orders of "
                  "both sides",
        notes="Read as the arXiv v2 preprint, not the SSRN or PNAS text; the whole TeX file "
              "(main text, references, Supplementary Material, table and captions). The paper "
              "tests the model of Daniels et al. (2003) and Smith et al. (2003) against London "
              "Stock Exchange data and restates that model in its Sec. I.B; the implementation "
              "follows that restatement and nothing from the two earlier papers, which were not "
              "read. The rule is stated in full. Points settled from the text: (1) μ is the rate "
              "of all market orders, half buying and half selling ('equal rates for buying and "
              "selling'; the Supplementary Material measures μ from the market orders 'for both "
              "buy and sell orders'), while α is stated for each side separately. Chosen here, "
              "the source being silent: (2) the price axis is cut to a window that follows the "
              "prices, levels beyond it being replaced by their exact undisturbed stationary "
              "state (see the engine); (3) a run starts from that state on every level, with "
              "buy orders below and sell orders above an empty middle level; (4) all defaults, "
              "the paper giving no parameter values for the model. Because all orders have one "
              "size, time priority among orders at one price does not matter. Checked: an "
              "exact calculation of a small book, the exact law of levels far from the best "
              "prices, the source's statement that only ε and dp/p_c matter, and its statements "
              "that the spread in units of p_c grows with ε and that price changes are "
              "anti-correlated. NOT reproduced: the value of Eq. (1). With ε = 0.002, 0.01, "
              "0.04, 0.1, 0.3 and dp/p_c = 0.001 the simulated mean spread was 0.225, 0.248, "
              "0.295, 0.376, 0.610 p_c, against 0.298, 0.339, 0.446, 0.611, 1.034 from Eq. (1): "
              "59 to 76 per cent of it. Reading μ as the rate of each side instead gives 0.438, "
              "0.463, 0.526, 0.623, 0.879, which does not follow Eq. (1) either. The source "
              "calls Eq. (1) a mean field prediction; no test asserts it. Eq. (2) (the price "
              "diffusion rate, with an unstated constant k and an unstated measuring interval) "
              "is not checked and no diffusion rate is reported. Not implemented: the "
              "measurements on stock exchange data, which are the paper's own subject. The "
              "registry lists no substrate and the source defines none: one market, no network.",
    ),
    analytic=("order_book_scales", "order_book_spread_approximation", "order_book_far_depth"),
    verification=(
        _T + "test_small_book_matches_the_exact_markov_chain",
        _T + "test_levels_far_from_the_best_prices_hold_poisson_numbers_of_orders",
        _T + "test_only_the_two_ratios_of_the_source_matter",
        _T + "test_spread_grows_with_granularity_and_price_changes_are_anticorrelated",
        _T + "test_mean_spread_does_not_depend_on_the_price_window",
    ),
    notes="There is no network: the model is one market. The process has no end of its own, so a "
          "run needs a time limit. One step of the engine is 1000 events. The scalars named "
          "'late' are taken over the second half of the run.",
)

QUEUES_SPECS: tuple[ModelSpec, ...] = (ORDER_BOOK,)

BLOCKED_QUEUES: dict[str, str] = {
    "PM-155": "Packet routing with queues: the registry's source (Ohira & Sawatari, 'Phase "
              "transition in a computer network traffic model', Physical Review E 58, 193 "
              "(1998)) could not be read. The publisher's pages answered HTTP 403 to a plain "
              "request (abstract page and PDF); OpenAlex, Unpaywall and Semantic Scholar list "
              "no open copy; arXiv has no version of it. The only other copy on record, "
              "CiteSeerX 10.1.1.37.5752, now redirects to an Internet Archive snapshot, which "
              "this session's network refused; the authors' former laboratory pages no longer "
              "exist. Later papers describe the model, but those are different papers. No "
              "substitute approved. Nothing was implemented; see REGISTRY_ISSUES 17.C.1.",
    "PM-208": "El Farol bar problem: the registry's source (Arthur, 'Inductive Reasoning and "
              "Bounded Rationality', American Economic Review 84(2), 406-411 (1994)) was read in "
              "full, as the scan of the journal pages on the author's own site. It leaves rules "
              "of the simulation open: the predictors are 'several dozen' of which six are "
              "named, followed by 'etc.'; how a predictor's accuracy is measured, how ties are "
              "broken, how the trend predictor is computed and what the attendance was before "
              "the first week are not stated; one of the worked examples (the four-week "
              "average, printed as 49) does not follow from the definition given (38). With the "
              "most literal reading (only the six named predictors, accuracy as the sum of "
              "absolute errors so far) the paper's central result did not appear: mean "
              "attendance was 51 to 56 instead of 60, attendance swung with a standard "
              "deviation of 31 to 49 where Fig. 1 stays within about 15 of 60, and it settled "
              "into repeating cycles, which the paper says do not persist. Choosing predictors "
              "by fit would be guessing. Nothing was implemented; the trial is kept outside the "
              "repository; see REGISTRY_ISSUES 17.C.3.",
}
