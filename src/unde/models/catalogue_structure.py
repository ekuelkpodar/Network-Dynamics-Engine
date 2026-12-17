"""Specifications of three structural models of engine E10: Cont–Bouchaud
herding (PM-193), limited path percolation (PM-277) and food-web co-extinction
(PM-162).  They are listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ClusterDemandRule,
    ExtinctionRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
    StructuralRule,
)

_T = "tests/verification/test_batch8_structure.py::"

CONT_BOUCHAUD = ModelSpec(
    id="PM-193", name="Cont–Bouchaud herding", engine="E10",
    summary="Traders fall into random groups; each group buys, sells or stays out as one, so a single "
            "large group can move the price.",
    rule=ClusterDemandRule(agents="agents", coordination="coordination", orders="orders",
                           depth="market_depth"),
    params=(
        ParamSpec(name="agents", symbol="N", meaning="number of traders", lower=2.0,
                  default=10_000.0, default_origin="chosen",
                  default_reason="the source works in the limit of very many traders and prints no "
                                 "number; 10 000 is ten times the default order flow and far above "
                                 "the typical group size at the default c"),
        ParamSpec(name="coordination", symbol="c", lower=0.0,
                  meaning="average number of other traders a trader is linked to: each pair of "
                          "traders is linked with probability c / N",
                  default=0.9, default_origin="source",
                  default_reason="Sec. 4, below Eq. (15): 'even for c = 0.9 and N_order = 1000'; "
                                 "the source wants c below and close to 1"),
        ParamSpec(name="orders", symbol="N_order", lower=0.0, source_symbol="N_order = 2aN",
                  meaning="average number of traders who buy or sell in one period; a group buys "
                          "with probability N_order / (2N) and sells with the same probability",
                  default=1000.0, default_origin="source",
                  default_reason="Sec. 4, below Eq. (15): 'c = 0.9 and N_order = 1000'; below "
                                 "Eq. (10) it gives 100 to 1000 as typical for 15 minutes on a "
                                 "liquid market"),
        ParamSpec(name="market_depth", symbol="λ", meaning="excess demand needed to move the price "
                  "by one unit", lower=1e-12, default=1.0, default_origin="chosen",
                  default_reason="sets the unit of price; the source gives no numerical value"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1017/s1365100500015029",
        implemented_from="Cont, Bouchaud, 'Herd behavior and aggregate fluctuations in financial "
                         "markets', Macroeconomic Dynamics 4, 170 (2000); read as the authors' arXiv "
                         "version cond-mat/9712318v2 (6 January 1998, same paper)",
        url="https://arxiv.org/abs/cond-mat/9712318", read="full",
        locations="Sec. 3: individual demands φ_i in {-1, 0, +1} with P(+1) = P(-1) = a, Eqs. (2)-(3) "
                  "(excess demand, price change = demand / λ); Sec. 4: clusters as the connected "
                  "components of a random graph with link probability c / N, one common demand per "
                  "cluster drawn independently of its size, Eq. (5), N_order = 2aN, Eqs. (11)-(15); "
                  "Appendix 2 (cluster sizes), Appendix 3 (number of clusters N(1 - c/2)), Appendix 4",
        notes="Read as the arXiv v2 preprint, not the journal text. The model has no input network: "
              "the random graph is part of the model and is drawn by the engine (the registry row "
              "claims a static network). The source describes one period and the distribution of its "
              "price change over both the random graph and the decisions; it does not say whether the "
              "groups persist from one period to the next ('the time evolution of the market "
              "structure' is named as an extension). Here every period draws a new random graph and "
              "new decisions, so that the price changes of a run are independent draws from the "
              "source's one-period distribution; an ensemble of one-period runs gives that "
              "distribution without this reading. The price starts at 0 (the source defines changes "
              "only). The parameter is the order flow N_order = 2aN, the quantity the source's "
              "results are written in; a = N_order / (2N). Eq. (15) with the normalisation A(c) as "
              "Appendix 2 defines it, A(c) = 1 / (1 - c/2), reduces to an excess kurtosis of "
              "(2c + 1) / (N_order (1 - c)^3). Simulated periods agree with it at c = 0.5, and the "
              "cluster sizes of random graphs with a million agents agree with it at c = 0.9 (within "
              "their standard error of about 12 %). The source's remarks that 'A(1) is close to "
              "1/2' and that the kurtosis is 'of order 10' at c = 0.9 and N_order = 1000 do not "
              "agree with its own definition (which gives A(1) = 2 and a kurtosis of 2.8) and are not "
              "used. The displayed formula above Eq. (15) prints μ2(X) where μ2(X)² is meant. The "
              "formulas are for infinitely many agents: with the default 10 000 agents at c = 0.9 "
              "the largest groups are missing and the kurtosis is about 1.8 instead of 2.8. Not "
              "implemented: the extensions of Sec. 5 (a time-dependent c, threshold response).",
    ),
    analytic=("herding_moments",),
    verification=(
        _T + "test_herding_matches_exact_enumeration",
        _T + "test_herding_cluster_statistics_of_the_appendices",
        _T + "test_herding_variance_and_kurtosis_of_eqs_13_and_15",
    ),
)

LIMITED_PATH = ModelSpec(
    id="PM-277", name="Limited path percolation", engine="E10",
    summary="Links are removed at random; two nodes still count as connected only if the shortest "
            "path left between them is not much longer than it was.",
    rule=StructuralRule(process="limited-path", occupation="occupation", stretch="length_factor",
                        origins="origins"),
    params=(
        ParamSpec(name="occupation", symbol="p", meaning="probability that a link is kept",
                  lower=0.0, upper=1.0, default=0.7, default_origin="source",
                  default_reason="Fig. 2(a): Erdős–Rényi networks with mean degree 3 and fixed p = 0.7"),
        ParamSpec(name="length_factor", symbol="a", lower=1.0,
                  meaning="a pair counts as connected if its shortest path after the removal is at "
                          "most a times its shortest path before",
                  default=1.2, default_origin="source",
                  default_reason="Fig. 2(a): one of the values 1.0, 1.1, 1.2, 1.4, 1.7 shown for p = 0.7"),
        ParamSpec(name="origins", symbol="M", lower=1.0,
                  meaning="number of nodes of the largest remaining cluster from which the "
                          "connected nodes are counted; the result is their average",
                  default=100.0, default_origin="source",
                  default_reason="note [18]: 'Typically, R = 1000 and M = 100'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.99.188701",
        implemented_from="López, Parshani, Cohen, Carmi, Havlin, 'Limited path percolation in complex "
                         "networks', Phys. Rev. Lett. 99, 188701 (2007); read as the authors' arXiv "
                         "version cond-mat/0702691v1 (28 February 2007, same paper)",
        url="https://arxiv.org/abs/cond-mat/0702691", read="full",
        locations="abstract and third to fifth paragraphs: the model (removal of a fraction 1 - p of "
                  "the links, a pair connected if its new shortest path is at most a times the old "
                  "one); Eqs. (1)-(5): S_a ~ N^δ, δ = a (1 - |log p| / log(κ_o - 1)), transition at "
                  "p = (κ_o - 1)^((1-a)/a); note [16] (construction of the networks), note [18] (how "
                  "S_a is measured); Fig. 2 and its caption; Table I; closing example (mean degree 3, "
                  "a = 1.5: breakdown at q = 0.31)",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text. Three "
              "points of wording were settled from the rest of the paper. (1) The paragraph that "
              "introduces the model says a fraction of the 'nodes' is removed; the abstract, the "
              "derivation and the sentence 'up to this point, we have only considered random removal "
              "of links' say links, and links are removed here. (2) The same paragraph says "
              "'shorter than a l'; Eq. (2)'s text and note [18] write l' <= a l, and the figure with "
              "a = 1.0 only makes sense with 'at most', which is used. (3) Note [18] measures S_a "
              "from M nodes chosen at random in the largest cluster; here they are chosen without "
              "repetition (all of them if the cluster has fewer than M), and a node counts itself, "
              "as in the tree count of note [15]. If several clusters are equally large, the one "
              "containing the lowest-numbered node is used. The comparison l' <= a l allows a "
              "rounding error of 1e-9. One run is one realisation of the removal on the given "
              "network; the paper also averages over R networks, which here is an ensemble over "
              "networks built by the caller. In the display of a single run the node states refer to "
              "the first origin. Of the paper's exponents only those for a = 1 are reproduced within "
              "statistical error (REGISTRY_ISSUES 11.F.2); for a above 1 the two phases are found "
              "where the paper puts them but the measured exponents are larger than Eq. (1). "
              "Not implemented: targeted removal of the best-connected nodes "
              "(Eq. 8, Table I columns 'SF targeted').",
    ),
    analytic=("limited_path_threshold", "limited_path_exponent"),
    verification=(
        _T + "test_limited_path_matches_exact_enumeration[1.0]",
        _T + "test_limited_path_matches_exact_enumeration[1.5]",
        _T + "test_limited_path_matches_exact_enumeration[2.0]",
        _T + "test_limited_path_exact_special_cases",
        _T + "test_limited_path_threshold_formula_and_printed_example",
        _T + "test_limited_path_exponent_of_eq_1[0.7]",
        _T + "test_limited_path_exponent_of_eq_1[0.5]",
        _T + "test_limited_path_two_phases",
    ),
)

FOOD_WEB = ModelSpec(
    id="PM-162", name="Food-web co-extinction", engine="E10",
    summary="Species are removed from a food web one at a time; a species that has lost everything it "
            "eats goes extinct as well, which can leave others without food.",
    rule=ExtinctionRule(order="order", level="loss_level"),
    params=(
        ParamSpec(name="order", symbol="order", kind="choice",
                  choices=("most-connected", "random", "most-connected-basal-protected",
                           "least-connected"),
                  meaning="which species is removed next: the one with the most links (to what it "
                          "eats and to what eats it) in the web that is left, a random one, the one "
                          "with the most links among species that eat something, or the one with "
                          "the fewest links",
                  default="most-connected", default_origin="chosen",
                  default_reason="the first of the four removal criteria the paper lists in Materials "
                                 "and Methods; the paper studies all four and prefers none"),
        ParamSpec(name="loss_level", symbol="level", lower=0.0, upper=1.0,
                  meaning="share of all species lost (removed or secondarily extinct) at which "
                          "robustness is read off",
                  default=0.5, default_origin="source",
                  default_reason="Materials and Methods: robustness is 'the fraction of species that "
                                 "had to be removed in order to result in a total loss of >= 50% of "
                                 "the species'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1046/j.1461-0248.2002.00354.x",
        implemented_from="Dunne, Williams, Martinez, 'Network structure and biodiversity loss in food "
                         "webs: robustness increases with connectance', Ecology Letters 5, 558 (2002)",
        url="https://theodatasci.github.io/biblio/dunne-2002.pdf", read="full",
        locations="Materials and Methods: the four removal criteria, degree recomputed in the web left "
                  "after every removal and counting both predator and prey links, the rule for "
                  "secondary extinction, the definition of robustness and its bounds 1/S and 0.50; "
                  "Results: the Scotch Broom and Grassland examples; Table 2; Fig. 2 and its caption "
                  "(logarithmic fits)",
        notes="Read as a copy of the published article hosted on a university course page (the open "
              "copy the registry's access list names, on Zenodo, is restricted). An arrow of the "
              "network points from a species to a species that eats it. The 16 food webs of the "
              "paper are not printed in it and are not included; its Fig. 1, Fig. 2 and Table 2 can "
              "therefore not be recomputed here, and the model is checked on webs built from the "
              "paper's verbal examples and on small webs worked out exactly. Points the paper leaves "
              "open: (1) which of several species with the same number of links is removed: here one "
              "of them at random; (2) cannibalism: the paper says a cannibal goes extinct when it "
              "has lost all prey other than itself; networks in this library carry no link from a "
              "node to itself, which gives exactly that rule, but such a link is then not counted in "
              "the number of links either; (3) when basal species are protected the run ends when "
              "only basal species are left (Fig. 1 caption), and robustness is undefined if the loss "
              "level is never reached. A species that eats nothing in the given web is basal and "
              "never goes secondarily extinct, as in the paper. Two species that eat only each other "
              "keep each other alive under the paper's rule; nothing was added to prevent that. "
              "The registry row lists an 'extinction threshold' as a parameter; the paper has none "
              "(a species goes when all its prey is gone), so there is none here.",
    ),
    analytic=("food_web_robustness_fit",),
    verification=(
        _T + "test_food_web_examples_described_in_the_paper",
        _T + "test_food_web_matches_the_procedure_written_with_sets[most-connected]",
        _T + "test_food_web_matches_the_procedure_written_with_sets[random]",
        _T + "test_food_web_matches_the_procedure_written_with_sets[most-connected-basal-protected]",
        _T + "test_food_web_matches_the_procedure_written_with_sets[least-connected]",
        _T + "test_food_web_random_removal_matches_exact_enumeration",
        _T + "test_food_web_fits_printed_with_fig_2",
    ),
)
