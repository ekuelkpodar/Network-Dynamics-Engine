"""Specifications of the order-up-to retailer with correlated demand (PM-141,
engine E4) and of adaptive walks on an uncorrelated fitness landscape
(PM-207, engine E12), and the reason why the generalized Bass model (PM-025)
is blocked.  Added to :data:`unde.models.catalogue.SPECS` and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import AdaptiveWalkRule, ModelSpec, OrderUpToRule, ParamSpec, SourceRef

_TB = "tests/verification/test_batch20_bullwhip.py::"
_TW = "tests/verification/test_batch20_adaptive_walk.py::"

_NO_VALUE = "the source works in symbols and prints no value; chosen here: "

BULLWHIP = ModelSpec(
    id="PM-141", name="Bullwhip: order-up-to retailer with correlated demand", engine="E4",
    summary="A retailer sells a product whose demand drifts: a period of high demand tends to "
            "be followed by another. Every period the retailer orders from a supplier, and the "
            "goods arrive some periods later. A rise in demand is therefore read as a sign of "
            "more to come: the retailer replaces what was sold and orders extra for the "
            "periods until the delivery arrives. The orders the supplier sees swing more "
            "widely than the sales themselves (the bullwhip effect), and the more so the "
            "longer the delivery takes.",
    rule=OrderUpToRule(mean="d", correlation="rho", noise="sigma", lead_time="lead_time",
                       periods="periods"),
    params=(
        ParamSpec(name="d", symbol="d", source_symbol="d",
                  meaning="constant part of the demand per period; the long-run mean demand is "
                          "d / (1 - ρ)",
                  default=100.0, default_origin="chosen",
                  default_reason=_NO_VALUE + "100, ten times the default σ, because the source "
                                 "asks that σ be 'significantly smaller than d, so that the "
                                 "probability of a negative demand is negligible' (Sec. 3.1)"),
        ParamSpec(name="rho", symbol="ρ", source_symbol="ρ", lower=-0.999999, upper=0.999999,
                  meaning="how much of one period's demand carries over to the next (strictly "
                          "between -1 and 1); 0 is demand without memory",
                  default=0.5, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.5, the middle of the range 0 < ρ < 1 of the "
                                 "source's Theorem 1"),
        ParamSpec(name="sigma", symbol="σ", source_symbol="σ", lower=0.0,
                  meaning="standard deviation of the random part of the demand of one period",
                  default=10.0, default_origin="chosen",
                  default_reason=_NO_VALUE + "10 (see d); with the other defaults the demand has "
                                 "mean 200 and standard deviation 11.5"),
        ParamSpec(name="lead_time", symbol="ν", source_symbol="ν", lower=0.0, upper=1000.0,
                  meaning="periods between placing an order and receiving the goods (a whole "
                          "number; 0 is delivery in the same period)",
                  default=3.0, default_origin="chosen",
                  default_reason="the source's analysis is for any ν; chosen here: 3, the 'three "
                                 "periods of replenishment lead time' it names for the beer "
                                 "game at the end of Sec. 3.1"),
        ParamSpec(name="periods", symbol="T", lower=1.0, upper=200000.0,
                  meaning="number of periods a run lasts after its first (a whole number)",
                  default=1000.0, default_origin="chosen",
                  default_reason="not a quantity of the source, which states long-run "
                                 "variances; chosen here: 1000 periods, with which the measured "
                                 "ratio of the two variances scatters by about 0.1 around its "
                                 "long-run value of 2.82 and a run takes about 15 ms"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1287/mnsc.43.4.546",
        implemented_from="Lee, Padmanabhan, Whang, 'Information Distortion in a Supply Chain: "
                         "The Bullwhip Effect', Management Science 43(4), 546-558 (1997); the "
                         "printed article, read in full as the scan (JSTOR copy, 13 pages) "
                         "hosted on a course page of Bilkent University; equations of Sec. 3.1 "
                         "read on the page images",
        url="https://courses.ie.bilkent.edu.tr/ie102/wp-content/uploads/sites/12/2019/02/"
            "Lee-Padmanabhan-Whang-1997-MS.pdf",
        read="full",
        locations="Sec. 3: the four conditions under which orders equal demand; Sec. 3.1: the "
                  "timing of a period, the demand process D_t = d + ρ D_(t-1) + u_t, the cost "
                  "problem, Theorem 1, the order-up-to level (Eqs. 3.1 and 3.2), the order "
                  "(Eq. 3.3), the variance of the orders (Eqs. 3.4 and 3.5), the remark on "
                  "costless returns; Secs. 3.2 to 3.4 (rationing game, order batching, price "
                  "variations) and Sec. 4 read, not implemented",
        notes="The publisher's page refused automated access (HTTP 403); the copy read is the "
              "printed article. Implemented: the model of Sec. 3.1 (demand signal processing), "
              "one retailer and its supplier: the demand process and the optimal order of "
              "Eq. 3.3. The source has no simulation and no numerical example; its result is "
              "the variance of Eq. 3.5, which the engine reports next to the measured one. "
              "The source defines no network and no chain of several stages: it says that the "
              "effect 'will propagate in an amplified form' if every member processes the "
              "orders from below, without giving the ordering rule of an upstream member "
              "(whose incoming orders are no longer of the form D_t = d + ρ D_(t-1) + u_t), so "
              "the registry's 'static graph' is not used and no chain is built. The beer game "
              "of the registry's name is Sterman's experiment (1989), which the source "
              "discusses but does not define; it is not implemented. Not simulated: the stock "
              "itself and the constant part of the order-up-to level (Eq. 3.2), which needs "
              "the costs h, π, c and β and cancels in the orders. Chosen here because the "
              "source is silent: the run starts with the demand in its long-run state. As in "
              "the source, orders may be negative ('excess inventory can be returned without "
              "cost') and the normal demand is not cut off at zero. The other three causes "
              "(Secs. 3.2 to 3.4) are separate models and are not implemented. Found in the "
              "source: the variance Σ printed above Eq. 3.2 leaves out the covariances "
              "between the demands of different periods (it is right for ν = 0 only; the "
              "orders do not depend on it), and the remark after Eq. 3.5 prints 2ρ for 2ρσ²; "
              "see REGISTRY_ISSUES 23.F.1.",
    ),
    analytic=("correlated_demand_mean", "correlated_demand_variance", "order_up_to_signal_weight",
              "order_up_to_order_variance", "order_up_to_amplification", "lead_time_demand_mean",
              "lead_time_demand_variance"),
    verification=(
        _TB + "test_orders_follow_from_the_order_up_to_levels",
        _TB + "test_demand_is_the_stated_process",
        _TB + "test_order_variance_matches_equation_3_5",
        _TB + "test_equation_3_5_by_hand",
        _TB + "test_theorem_1_amplification_and_lead_time",
        _TB + "test_no_memory_no_amplification",
        _TB + "test_printed_variance_of_lead_time_demand_omits_covariances",
    ),
    notes="The model has no network. Time is counted in periods; a run ends by itself "
          "('absorbed') after the given number of periods, and no time limit is needed. The "
          "variances reported are measured about the known long-run mean d / (1 - ρ). With ρ "
          "below 0 the orders vary less than the demand (the source's theorem covers 0 < ρ < 1 "
          "only).",
)

ADAPTIVE_WALK = ModelSpec(
    id="PM-207", name="Adaptive walk on an uncorrelated fitness landscape", engine="E12",
    summary="Evolution as hill climbing. Every possible sequence (of a protein, say) has a "
            "fitness, and here the fitness of each sequence is drawn at random, unrelated to "
            "that of similar sequences: the most rugged landscape there can be. A population "
            "sits at one sequence and moves to a neighbouring sequence, one that differs at a "
            "single position, whenever that one is fitter. It stops at a sequence that is "
            "fitter than all its neighbours. Such local peaks are very many, so walks are "
            "short and end far below the best sequence.",
    rule=AdaptiveWalkRule(sites="N", letters="B", move="move", start="start"),
    params=(
        ParamSpec(name="N", symbol="N", source_symbol="N", lower=1.0, upper=20.0,
                  meaning="number of positions of a sequence (a whole number); the landscape "
                          "has B^N sequences, at most 1 048 576",
                  default=10.0, default_origin="chosen",
                  default_reason="the source treats general N (its drawing, Fig. 1, has N = 4); "
                                 "chosen here: 10, which gives 1024 sequences with 10 neighbours "
                                 "each, about 93 local optima, and a run of about 15 ms"),
        ParamSpec(name="B", symbol="B", source_symbol="B", lower=2.0, upper=1024.0,
                  meaning="number of letters a position can hold (a whole number; 2 gives the "
                          "corners of an N-dimensional cube); a sequence has (B - 1) N neighbours",
                  default=2.0, default_origin="source",
                  default_reason="the source's concrete example: peptides 'constrained to use "
                                 "two amino acids', binary strings on the Boolean hypercube "
                                 "(text before Fig. 1 and Eqs. 1 to 3)"),
        ParamSpec(name="move", symbol="move", kind="choice", choices=("random", "fittest"),
                  meaning="which fitter neighbour the walk moves to: 'random' picks one of them "
                          "with equal probability, 'fittest' always takes the fittest (the "
                          "source's greedy walk)",
                  default="random", default_origin="source",
                  default_reason="'we assume that the process picks, with equal probability, any "
                                 "one of its fitter neighbors at each adaptive step' (first "
                                 "paragraph on walk lengths, p. 22)"),
        ParamSpec(name="start", symbol="start", kind="choice", choices=("random", "lowest"),
                  meaning="where the walk begins: at a sequence picked at random, or at the "
                          "least fit sequence of the landscape",
                  default="lowest", default_origin="source",
                  default_reason="'to get an upper bound, assume that we begin at the lowest "
                                 "rank entity, rank 1' (p. 22); the source's estimates of walk "
                                 "lengths are for this start"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/s0022-5193(87)80029-2",
        implemented_from="Kauffman, Levin, 'Towards a general theory of adaptive walks on rugged "
                         "landscapes', Journal of Theoretical Biology 128, 11-45 (1987); the "
                         "printed article, as the scan (35 pages) kept with the papers of the "
                         "public repository of the book 'Think Complexity' (2nd edition); text "
                         "layer of the scan read, the equations of pp. 21 to 23 read on the "
                         "page images",
        url="https://raw.githubusercontent.com/AllenDowney/ThinkComplexity2/master/papers/"
            "kauffman87towards.pdf",
        read="sections",
        locations="read from the text layer: abstract, introduction, framework, examples and "
                  "questions (pp. 11 to 19); 'Adaptation on an uncorrelated landscape' (pp. 19 to "
                  "23: rank orders, the walk through fitter neighbours, Eqs. 1 to 6, greedy "
                  "walks); 'Branching probabilities' (Eq. 7); 'Some implications' (pp. 24 to 27); "
                  "the long-jump theory (Eqs. 8a and 8b, pp. 27 to 29); correlated landscapes "
                  "(pp. 34 to 38, in part); 'Two limitations on adaptation' (pp. 38 to 43, "
                  "Table 1); the start of the Conclusions. Skimmed: the numerical tests with "
                  "genetic networks and the travelling salesman problem (pp. 29 to 34), the rest "
                  "of the Conclusions",
        notes="The publisher's page is closed; the copy read is the printed article. "
              "Implemented: the source's baseline case, walks through fitter one-mutant "
              "neighbours on a landscape whose fitness values are independent, with the "
              "source's two ways of moving and its generalisation from 2 to B letters. THE "
              "REGISTRY'S MODEL IS NOT IN THE SOURCE: the registry names the NK landscape, "
              "whose ruggedness is set by K interacting traits; the cited paper has no such "
              "parameter and no landscape of tunable ruggedness (its 'N' and 'K' are the genes "
              "and inputs of random Boolean networks, used as one of two numerical examples). "
              "What it states in full is the uncorrelated landscape, built here; the NK family "
              "is from later papers, which were not read and are not approved. See "
              "REGISTRY_ISSUES 23.F.2. Not implemented: long-jump adaptation (Eqs. 8a and 8b; "
              "on an uncorrelated landscape it is the waiting time for a new record and needs "
              "no landscape), the evolution of Boolean genetic networks and of travelling "
              "salesman tours (numerical examples of the source on other, correlated landscapes), the "
              "'random Boolean hypercube' with fitness equal to a share of 1 values (a "
              "different fitness distribution on the same uncorrelated landscape; walks "
              "depend on the order of the values only), and the population-genetic limits of "
              "the last section. Fitness is drawn uniformly on (0, 1), the source's stated "
              "assumption; equal values, which the source assumes away, have negligible "
              "probability and a neighbour of equal fitness does not count as fitter. Two "
              "estimates of the source do not hold as printed (REGISTRY_ISSUES 23.F.2): "
              "log2(D - 1), called an upper bound on the mean length of a walk from the least "
              "fit sequence, lies below the measured mean for D up to 12 (within 0.4 of a step "
              "for D from 12 to 28), and the chance of about 1/e that a greedy walk ends after "
              "one step is about 1/2 in runs and by an exact calculation.",
    ),
    analytic=("uncorrelated_optimum_probability", "uncorrelated_local_optima",
              "uncorrelated_optimum_probability_at_rank", "adaptive_walk_length_bound",
              "adaptive_walk_survival_bound", "greedy_walk_first_stop_probability",
              "greedy_walk_first_stop_exact", "accessible_optima_bound"),
    verification=(
        _TW + "test_number_of_local_optima_matches_equations_2_and_4",
        _TW + "test_counting_and_neighbours_against_plain_enumeration",
        _TW + "test_local_optimum_probability_by_rank_matches_equation_5b",
        _TW + "test_walk_length_matches_exact_enumeration",
        _TW + "test_walk_is_a_path_through_fitter_neighbours",
        _TW + "test_walks_from_the_least_fit_sequence_are_short",
        _TW + "test_walk_length_grows_with_the_logarithm_of_the_neighbours",
        _TW + "test_greedy_walks_are_shorter",
    ),
    notes="The model has no network: the walk is on the space of sequences, which is built "
          "from N and B and is not a network to choose. A run ends by itself ('absorbed') at "
          "a local optimum; no time limit is needed. A walk that starts at a local optimum "
          "has length 0. Every run draws a new landscape from its seed. Node values have one "
          "entry per position of the present sequence. The scalar 'local_optima' counts the "
          "local optima of the whole landscape of the run.",
)

SUPPLY_SPECS = (BULLWHIP, ADAPTIVE_WALK)

BLOCKED_SUPPLY = {
    "PM-025": "source not accessible: Bass, Krishnan and Jain, 'Why the Bass Model Fits without "
              "Decision Variables' (Marketing Science 13(3), 203-223, 1994) is closed at the "
              "publisher (HTTP 403); OpenAlex, Unpaywall, Semantic Scholar and CORE list no open "
              "copy, the first author's own site no longer answers, and ResearchGate refused "
              "automated access; the open texts found are other papers; see REGISTRY_ISSUES "
              "23.F.3",
}
