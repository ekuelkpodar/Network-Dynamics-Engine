"""Specification of the production-network shock model (PM-140, engine E3)
and the reasons why the firm-level supply-chain model (PM-142) and the
Brock-Hommes adaptive belief system (PM-222) are blocked.  They are added to
:data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec, ParamSpec, ProductionNetworkRule, SourceRef

_TP = "tests/verification/test_batch14_production_network.py::"

PRODUCTION_NETWORK = ModelSpec(
    id="PM-140", name="Production-network shock model", engine="E3",
    summary="An economy of many sectors that buy inputs from one another. Each sector is hit by its "
            "own random productivity shock. Total output moves by the sum of the shocks, each "
            "weighted by the sector's influence: its share of all sales, which counts the sectors "
            "it supplies, the sectors those supply, and so on. If a few sectors supply most of the "
            "others, their shocks do not average out and the whole economy fluctuates.",
    rule=ProductionNetworkRule(labour_share="alpha", shock_sd="sigma", shock_law="shock_law",
                               own_share="own_share"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="share of labour in every sector's production; the rest, 1 − α, is the "
                          "share of goods bought from sectors (strictly between 0 and 1)",
                  lower=0.0, upper=1.0, default=0.45, default_origin="source",
                  default_reason="Sec. 4: 'by averaging across years and sectors we find an "
                                 "intermediate input share of 0.55', and the model's intermediate "
                                 "input share is 1 − α"),
        ParamSpec(name="sigma", symbol="σ", source_symbol="σ̄",
                  meaning="standard deviation of every sector's log productivity shock",
                  lower=0.0, default=0.058, default_origin="source",
                  default_reason="Sec. 4: the average standard deviation of total factor productivity "
                                 "across 459 four-digit manufacturing industries, 1958 to 2005, "
                                 "'is estimated as 0.058'"),
        ParamSpec(name="shock_law", symbol="F", source_symbol="F_i", kind="choice",
                  choices=("normal", "uniform", "laplace"),
                  meaning="distribution of the sector shocks, all with mean 0 and standard deviation "
                          "σ: 'normal', 'uniform' (flat between −√3 σ and √3 σ) or 'laplace' "
                          "(two-sided exponential, heavier tails)",
                  default="normal", default_origin="chosen",
                  default_reason="the source fixes only the mean 0 and a bounded variance "
                                 "(Assumption 2); normal shocks are the case of its Theorem 1 (a), "
                                 "and the two other laws are the implementers' examples of the "
                                 "non-normal shocks of Theorem 1 (c)"),
        ParamSpec(name="own_share", symbol="w_ii", source_symbol="w_ii", kind="scalar-or-node-vector",
                  meaning="share of a sector's own product in the goods it buys (one number, or one "
                          "per node); the links share out the rest. A sector that no other sector "
                          "supplies uses its own product only, whatever this value",
                  lower=0.0, upper=1.0, default=0.0, default_origin="chosen",
                  default_reason="the source's matrix W has a diagonal, but a network here cannot "
                                 "hold a link from a node to itself, so own use is a parameter; 0 "
                                 "takes the network as drawn. The rule for sectors without a "
                                 "supplier is what the source's Assumption 1 (shares add up to one) "
                                 "leaves, and is what its Examples 1 and 2 do"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.3982/ECTA9623",
        implemented_from="Acemoglu, Carvalho, Ozdaglar, Tahbaz-Salehi, 'The Network Origins of "
                         "Aggregate Fluctuations', Econometrica 80, 1977-2016 (2012); read as the "
                         "authors' working paper of the same title dated October 2011 (Universitat "
                         "Pompeu Fabra Economics Working Paper 1291; the same text is Barcelona GSE "
                         "Working Paper 587 and MIT Department of Economics Working Paper 11-23)",
        url="https://econ-papers.upf.edu/papers/1291.pdf", read="full",
        locations="Sec. 2: preferences and technologies (Eqs. 1, 2), Assumption 1, the network and "
                  "the degree, aggregate output (Eq. 3), the influence vector (Eq. 4), sales shares "
                  "(Eq. 5); Sec. 3.1: Assumption 2, aggregate volatility (Eq. 6), Example 1; "
                  "Sec. 3.2: Theorem 1; Sec. 3.3: Definition 1, Theorem 2 (Eqs. 7, 8); Sec. 3.4: "
                  "Example 2 and Fig. 4, Definition 3 (Eq. 9), Theorem 3, second-order degree "
                  "(Eq. 11); Sec. 3.5: Definition 4, Theorem 4, Fig. 5; Sec. 4: the intermediate "
                  "input share 0.55, the sectoral volatility 0.058, the calculation "
                  "0.058/√2295 ≃ 0.001; Appendix A: the equilibrium; Appendix C: Eqs. 15 and 16",
        notes="Read in full (Secs. 1 to 5, Appendices A to C; Appendix D, the higher-order bounds, "
              "skimmed). Implemented: the static economy of Sec. 2 on a given network, its influence "
              "vector, aggregate output for one draw of independent sector shocks, aggregate "
              "volatility, and the structural quantities of Sec. 3 (degrees, second-order degrees, "
              "coefficient of variation, second-order interconnectivity coefficient). A link from i "
              "to j says that sector i supplies sector j, as the source draws its networks; the "
              "weights of the links into a sector are divided by their sum, as the source "
              "normalises its data in Sec. 4, so only shares matter. Not implemented: the "
              "asymptotic statements as such (they concern sequences of economies; run the model on "
              "networks of growing size), the power-law tail estimates of Sec. 4 and the U.S. "
              "input-output tables (no data are included, so the source's statement that the "
              "norm of the influence vector of the U.S. table is about twice 1/√n was not "
              "checked). The registry lists 'sector shock distribution' as a key parameter: the "
              "source leaves the distribution open, and the three laws offered are the "
              "implementers'. The registry's 'static' is kept: the model is an equilibrium, and the "
              "step axis of a run is the order of interconnection summed (the series of Eq. 15), "
              "one order per step. In the working paper's Definition 1 the deviation inside the "
              "sum is printed without its square; the proof of Theorem 2 uses the usual sample "
              "variance, which is implemented. See REGISTRY_ISSUES 17.B.1.",
    ),
    analytic=("production_influence_vector", "production_aggregate_volatility", "production_degrees",
              "production_second_order_interconnectivity", "production_star_influence",
              "production_volatility_lower_bound"),
    verification=(
        _TP + "test_influence_vector_is_the_effect_of_shocks_on_real_value_added[5-0.45-1]",
        _TP + "test_influence_vector_is_the_effect_of_shocks_on_real_value_added[8-0.2-2]",
        _TP + "test_influence_vector_is_the_effect_of_shocks_on_real_value_added[6-0.8-3]",
        _TP + "test_star_economy_of_example_1[0.45]",
        _TP + "test_two_economies_of_example_2_with_equal_degrees[10-10]",
        _TP + "test_balanced_economies_diversify_at_rate_root_n",
        _TP + "test_steps_add_one_order_of_interconnection_each",
        _TP + "test_lower_bound_of_theorem_2_holds[1]",
        _TP + "test_distribution_of_aggregate_output_over_shock_draws",
        _TP + "test_shock_laws_have_the_stated_standard_deviation",
        _TP + "test_defaults_are_those_of_the_source",
    ),
    notes="The model has no time: the step axis is the order of interconnection summed (step 1 adds "
          "the direct customers of every sector, step 2 their customers, and so on), and a run ends "
          "by itself when further orders no longer change the sum, after about 30/α steps. The "
          "scalars and node values are those of the exact equilibrium whatever the number of steps "
          "(series_gap says how far the summed series is from it). The only randomness is the draw "
          "of the sector shocks, one per sector and run: an ensemble gives the distribution of "
          "aggregate output, whose standard deviation is aggregate_volatility. On an undirected "
          "network every link is read in both directions: each of the two sectors supplies the "
          "other.",
)

ECONOMY_SPECS = (PRODUCTION_NETWORK,)

BLOCKED_ECONOMY: dict[str, str] = {
    "PM-142": "Firm-level supply-chain model: the published article (Inoue and Todo, Nature "
              "Sustainability 2, 841-847 (2019)) is behind the publisher's paywall. The authors' "
              "discussion paper listed as its open copy (MPRA Paper 82920 and RIETI Discussion Paper "
              "18-E-013, 'Firm-level simulation of supply chain disruption triggered by actual and "
              "predicted earthquakes', read in full) is an earlier text under another title. It leaves "
              "rules of the simulation open: it does not say when a firm counts as recovered, although "
              "its recovery rule never brings the damage to zero and the rule depends on that count; "
              "what a damaged firm does during the 'stop' days, the starting inventories, the order "
              "of the operations within a day and the split of output when even the smallest order "
              "ratio cannot be met are not stated. None of its results can be checked: all are "
              "computed on the licensed Tokyo Shoko Research data of about 890,000 firms, and it "
              "reports no case on a network that can be rebuilt. Nothing was built; see "
              "REGISTRY_ISSUES 17.B.2.",
    "PM-222": "Brock-Hommes adaptive beliefs: the source (Brock and Hommes, Journal of Economic "
              "Dynamics and Control 22, 1235-1274 (1998)) could not be read. The publisher's copy is "
              "closed and no open copy is listed; the authors' working paper (University of "
              "Wisconsin SSRI 9621) is served only behind an automated-access check; a copy on a "
              "course page could not be reached; the only other text found was a third person's "
              "lecture slides, which are a substitute. Nothing was built; see REGISTRY_ISSUES 17.B.3.",
}
