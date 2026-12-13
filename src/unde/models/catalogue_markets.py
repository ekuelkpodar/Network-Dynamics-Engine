"""Specs of the markets package: contagion through overlapping portfolios
(PM-136, engine E2), diffusion in the product space (PM-226, engine E2) and
the log-periodic power law (PM-192, engine E4, no network).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ActivationRule, ModelSpec, OdeRule, ParamSpec, PortfolioContagionRule, SourceRef

_OP = "tests/verification/test_e2_overlapping_portfolios.py::"
_PS = "tests/verification/test_e2_product_space.py::"
_LP = "tests/verification/test_e4_log_periodic.py::"

_OP_ALPHA = ("The paper's simulated figures are reproduced with a market impact constant of 1, "
             "not with the 1.0536 its Sec. 3.3 states: with N = M = 10,000 and 500 to 1,000 runs "
             "per point, 1.0536 gives a contagion probability of 0.757 at 7 assets per bank and "
             "0.313 at 8 (asset shock), where Fig. 2 shows 0.68 and 0.235 and a constant of 1 gives "
             "0.656 and 0.218; for a failed bank at 5 assets per bank 1.0536 gives 0.92 where "
             "Figs. 3 and 4 (left) show 0.87 and a constant of 1 gives 0.86. Fig. 4 (right), whose "
             "axis is the constant itself, is reproduced as printed, and its value at 1.0 equals "
             "the value Figs. 3 and 4 (left) give for the stated settings. Eq. 19 also holds for a "
             "constant of 1 only. See REGISTRY_ISSUES 14.E.1.")

OVERLAPPING_PORTFOLIOS = ModelSpec(
    id="PM-136", name="Overlapping-portfolio contagion", engine="E2",
    summary="Banks hold assets, and several banks hold the same ones. A bank that has lost more "
            "than its own capital fails and sells everything; the sale pushes down the prices of "
            "what it held, which can bring down the other holders. Whether one shock dies out or "
            "takes most banks with it depends on how many assets a bank holds, how many banks "
            "share an asset, and how much the banks have borrowed.",
    rule=PortfolioContagionRule(leverage="leverage", impact="market_impact", shock="shock",
                                shock_side="shock_side", banks="banks"),
    params=(
        ParamSpec(name="leverage", symbol="λ", kind="scalar-or-node-vector", lower=0.0,
                  default=20.0, default_origin="source",
                  default_reason="Sec. 3.3: equity of 4% of total assets, of which 80% are invested, "
                                 "'all banks having initial leverage λ = A0/E0 = 20'",
                  source_symbol="λ_i = A_i^0 / E_i^0",
                  meaning="what a bank has invested in assets divided by its equity: one number for "
                          "all banks or one per node (the entries of asset nodes are not used). A "
                          "bank fails when the fall in value of its holdings exceeds its holdings "
                          "divided by this number"),
        ParamSpec(name="market_impact", symbol="α", lower=0.0, default=1.0536, default_origin="source",
                  default_reason="Sec. 3.3: 'the price drops by 10% when 10% of the asset is "
                                 "liquidated, i.e. α = 1.0536'. The paper's simulated figures match "
                                 "α = 1 instead (see the notes)",
                  meaning="how hard sales hit a price: an asset of which the share x has been sold is "
                          "worth exp(-α x) of its initial price"),
        ParamSpec(name="shock", symbol="", lower=0.0, upper=1.0, default=0.35, default_origin="source",
                  default_reason="caption of Fig. 2: 'dropping the price of a random asset by 35%'",
                  meaning="share of its price a starting asset loses at the beginning (not used "
                          "for starting banks, which simply fail)"),
        ParamSpec(name="shock_side", symbol="", kind="choice", choices=("asset", "bank"),
                  default="asset", default_origin="source",
                  default_reason="Sec. 4.1: 'We begin with the case where the initial shock consists "
                                 "of devaluing a random asset'; Sec. 4.2 and Fig. 4 use a failed bank",
                  meaning="what a randomly drawn starting node is: an asset that is devalued, or a "
                          "bank that fails. Starting nodes given by number can be of either kind"),
        ParamSpec(name="banks", symbol="N", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="bookkeeping, not part of the model: 0 takes the number of banks "
                                 "recorded by the 'bank_asset_random' generator, and for any other "
                                 "network counts as banks the nodes that hold something",
                  meaning="number of banks: the nodes 0 to banks - 1 are banks, the others assets. "
                          "Needed for a hand-made network with banks that hold nothing, which "
                          "could otherwise not be told from assets; they count in the share of "
                          "banks that failed"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jbankfin.2014.05.021",
        implemented_from="Caccioli, Shrestha, Moore, Farmer, 'Stability analysis of financial "
                         "contagion due to overlapping portfolios', arXiv:1210.5987v1 (22 October "
                         "2012, 25 pages), the authors' preprint of the article with the "
                         "registry's DOI (Journal of Banking & Finance, 2014)",
        url="https://arxiv.org/abs/1210.5987v1", read="full",
        locations="Sec. 2.1: Eqs. 1-7, the two kinds of shock and the four-step algorithm; Sec. 3.3: "
                  "the random network, equal split of the investment, leverage 20, the impact "
                  "function exp(-α x) with α = 1.0536; Sec. 3.4: Eqs. 9-19 (branching number); "
                  "Sec. 4: the 5% rule for a global cascade, Figs. 2-4 (read as images); Sec. 5: "
                  "Figs. 5-7",
        notes="The journal article was not accessible and was not compared with the preprint, "
              "which is the only arXiv version. All sections were read; the figures were read "
              "from page images. Not implemented: the stability matrix of Sec. 3.2 and its "
              "largest eigenvalue for networks with unequal bank degrees (the paper computes it "
              "by a Monte Carlo method it does not describe), so Figs. 5-8 are not reproduced. "
              "The registry lists a multilayer substrate; the paper's network has one layer with "
              "two kinds of node. " + _OP_ALPHA,
    ),
    analytic=("portfolio_branching_number", "portfolio_largest_fatal_overlap",
              "portfolio_contagion_onset"),
    verification=(
        _OP + "test_hand_computed_cascade",
        _OP + "test_matches_a_direct_computation_of_the_fixed_point",
        _OP + "test_weighted_holdings_follow_equations_4_to_7",
        _OP + "test_first_round_matches_the_branching_number",
        _OP + "test_contagion_window",
        _OP + "test_figure_4_right_impact_sweep",
        _OP + "test_analytic_bounds",
    ),
    notes="Needs a directed two-sided network: an arrow from each bank to every asset it holds "
          "(the generator 'bank_asset_random' builds the paper's). Link weights, if any, are the "
          "amounts held at the initial price 1; without weights every bank has the same total, "
          "split equally (the paper's Sec. 3.3). A bank whose loss equals its equity exactly is "
          "solvent (Eq. 5); with the default values this is the case of a bank with 7 assets "
          "one of which loses 35%. An ensemble redraws the shock, not the network. "
          "global_cascade in the results is 1 when more than 5% of the banks failed. " + _OP_ALPHA,
)

PRODUCT_SPACE = ModelSpec(
    id="PM-226", name="Product-space diffusion", engine="E2",
    summary="Products are linked by how often countries that export one also export the other. "
            "A country starts with the products it exports now and, round after round, takes up "
            "every product that is close enough to one it already has. Whether it can reach the "
            "valuable products depends on where it starts and on how close 'close enough' is.",
    rule=ActivationRule(mechanism="edge-weight-cutoff", cutoff="proximity_threshold", default_steps=20),
    params=(
        ParamSpec(name="proximity_threshold", symbol="φ0", lower=0.0, upper=1.0, default=0.6,
                  default_origin="chosen",
                  default_reason="the source has no single value: its Fig. 4 simulates 0.55, 0.6 and "
                                 "0.65 and its conclusion says most diffusion occurs through links "
                                 "of proximity 0.6 or more; 0.6 is the middle value. The right "
                                 "value depends on the proximities of the network supplied",
                  source_symbol="φ_o",
                  meaning="a product is taken up when its proximity (link weight) to a product "
                          "already held is greater than this"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.1144581",
        implemented_from="Hidalgo, Klinger, Barabasi, Hausmann, 'The Product Space Conditions the "
                         "Development of Nations', arXiv:0708.2090v1 (13 pages), the authors' "
                         "preprint of Science 317, 482-487 (2007); arXiv notes that it is slightly "
                         "different from the published version",
        url="https://arxiv.org/abs/0708.2090v1", read="full",
        locations="the equation for the proximity φ_ij = min{P(RCAx_i | RCAx_j), P(RCAx_j | RCAx_i)}; "
                  "the equation for the density ω_j; the paragraph 'We study the impact of the "
                  "product space structure by simulating how the position of countries evolve if "
                  "they were allowed to repeatedly move to all products with proximities greater "
                  "than a certain φ_o ... after several iterations, 20 in our exercise'; the "
                  "paragraphs on Fig. 4 and its caption (φ = 0.55, 0.6, 0.65)",
        notes="The whole preprint was read (text, captions, notes); the published article and its "
              "Supplementary Material, which holds the definition of revealed comparative "
              "advantage and the data treatment, were not. The paper's product space is computed "
              "from world trade data (Feenstra et al., 775 products) that are not in the paper "
              "and were not used: no proximity network is shipped, the user supplies one as a "
              "weighted network, and none of the paper's results (Figs. 1-4) could be "
              "reproduced. Implemented: the diffusion rule on a given proximity network, and the "
              "formulas for proximity and density from a table of who exports what. Not "
              "implemented: PRODY and the inequality measure of Fig. 4B-C, which need income "
              "data. See REGISTRY_ISSUES 14.E.2.",
    ),
    analytic=("product_proximity", "product_density"),
    verification=(
        _PS + "test_hand_computed_diffusion",
        _PS + "test_reached_set_is_the_component_of_the_thresholded_network",
        _PS + "test_round_of_arrival_is_the_distance_in_the_thresholded_network",
        _PS + "test_proximity_and_density_by_hand",
    ),
    notes="Needs a weighted network: nodes are products, the weight of a link is the proximity of "
          "the two products (between 0 and 1). The starting nodes are the products the country "
          "exports now. Nothing is random once the start is fixed. A run without a limit of its "
          "own stops after 20 rounds, as in the source, or earlier when nothing more can be "
          "reached. The comparison is strict ('greater than', as the source words it): a link "
          "whose proximity equals the threshold does not carry. No paper result is checked, "
          "because the trade data are not available; the checks are exact calculations.",
)

_FIG3 = "caption of Fig. 3 (best fit of Eq. 18 to the S&P 500 index, July 1985 to the 1987 crash)"

LOG_PERIODIC = ModelSpec(
    id="PM-192", name="Log-periodic power law", engine="E4",
    summary="Before a crash, a price climbs faster and faster towards a critical time, with "
            "swings around the trend that come at ever shorter intervals. In the source's model "
            "the climb is what investors are paid for the growing risk of a crash, and the swings "
            "come from the way traders imitate each other across a hierarchy of scales.",
    rule=OdeRule(system="log-periodic", variables=("level", "date")),
    params=(
        ParamSpec(name="critical_level", symbol="A", default=412.0, default_origin="source",
                  default_reason=_FIG3 + ": A ≈ 412",
                  meaning="the level reached at the critical time if no crash happens before"),
        ParamSpec(name="power_law_amplitude", symbol="B", default=-165.0, default_origin="source",
                  default_reason=_FIG3 + ": B ≈ -165",
                  meaning="size of the power-law rise; negative for a price that climbs towards "
                          "the critical time"),
        ParamSpec(name="oscillation_amplitude", symbol="C", default=12.0, default_origin="source",
                  default_reason=_FIG3 + ": C ≈ 12",
                  meaning="size of the swings around the power law, in the same units as B"),
        ParamSpec(name="critical_time", symbol="t_c", default=87.74, default_origin="source",
                  default_reason=_FIG3 + ": t_c ≈ 87.74 (years since 1900)",
                  meaning="date at which the growth rate becomes infinite: the most probable time "
                          "of the crash. The model ends there"),
        ParamSpec(name="exponent", symbol="β", lower=0.0, upper=1.0, default=0.33,
                  default_origin="source",
                  default_reason=_FIG3 + ", which prints 'α ≈ 0.33'. It is the exponent of "
                                 "(t_c - t) in the fitted curve, β of Eq. 18: only this reading "
                                 "gives the level of the figure (186 at 85.5; the text's β = 0.57 "
                                 "gives 150 and 1 - 0.33 gives 126)",
                  meaning="exponent of the power law, strictly between 0 and 1"),
        ParamSpec(name="omega", symbol="ω", lower=0.0, default=7.4, default_origin="source",
                  default_reason=_FIG3 + ": ω ≈ 7.4",
                  meaning="angular frequency of the swings in the logarithm of the time left; "
                          "successive swings are shorter by the factor exp(2π/ω). 0: no swings"),
        ParamSpec(name="phase", symbol="φ", default=-2.0, default_origin="source",
                  default_reason=_FIG3 + ", which prints φ = 2.0. The curve drawn in the figure "
                                 "(peaks near 86.5, 87.2 and 87.5) is the one with -2.0 in "
                                 "Eq. 18's cos(ω log(t_c - t) + φ); with +2.0 the peaks fall at "
                                 "86.1, 87.0 and 87.4",
                  meaning="phase of the swings; it depends on the unit of time"),
        ParamSpec(name="start_time", symbol="", default=85.5, default_origin="source",
                  default_reason=_FIG3 + ": the data and the axis start in July 1985 (85.5)",
                  meaning="date at which the run starts, in the same units as the critical time"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0219024900000115",
        implemented_from="Johansen, Ledoit, Sornette, 'Crashes as Critical Points', "
                         "arXiv:cond-mat/9810071v2 (19 October 1998, 40 pages), the authors' "
                         "preprint of Int. J. Theor. Appl. Finance 3 (2000)",
        url="https://arxiv.org/abs/cond-mat/9810071v2", read="full",
        locations="Sec. 2.1: Eqs. 1-3 (the price grows at κ times the hazard rate); Sec. 2.2-2.3: "
                  "Eqs. 4-19 (hazard rate near the critical time, Eq. 17; the price, Eq. 18; the "
                  "ratio of successive intervals, Eq. 19); Sec. 3: Eqs. 20-22; Sec. 4.2-4.4 (the "
                  "fitting form A + B f + C g); caption of Fig. 3 and the figure itself (read as "
                  "an image)",
        notes="The journal article was not accessible and was not compared with the preprint. "
              "The whole preprint was read (text, appendices, captions; Tables 1-6 looked at, "
              "not used). Implemented: Eq. 18, as the solution of the growth law of Eq. 3 with "
              "the hazard rate of Eq. 17. Not implemented: the extended formula of Eq. 22 (the "
              "captions of Figs. 5 and 6 give no phase, so it has no complete set of published "
              "values), the fitting procedure, the imitation model on a network of Eq. 9 (the "
              "paper takes its critical behaviour from the literature and does not simulate "
              "it), the GARCH null model, and the crash itself: the jump of Eq. 2 is random "
              "and the source's results are all about the price before it. The registry lists "
              "no substrate, in agreement with this. Inconsistencies of the preprint, all in "
              "REGISTRY_ISSUES 14.E.3: the exponent of the Fig. 3 fit is printed as 'α ≈ 0.33' "
              "in the caption and as 'β = 0.57' in Sec. 4.3; the phase printed in the caption "
              "has the opposite sign to Eq. 18's; Figs. 3 and 4 fit the index itself, not its "
              "logarithm as in Eq. 18; and the fitted curve of Fig. 3 falls at times, which a "
              "price growing at κ times a hazard rate cannot do.",
    ),
    analytic=("log_periodic_level", "log_periodic_rate", "log_periodic_scaling_ratio",
              "log_periodic_hazard_constants"),
    verification=(
        _LP + "test_integration_matches_equation_18",
        _LP + "test_successive_peaks_shrink_by_equation_19",
        _LP + "test_curve_of_figure_3",
        _LP + "test_pure_power_law_of_equation_14",
        _LP + "test_hazard_constants_integrate_to_the_price",
    ),
    notes="Runs without a network. A run needs a time limit (max_time) smaller than "
          "critical_time - start_time (2.24 with the default values): the growth rate is infinite "
          "at the critical time and the source's model says nothing about what comes after. With "
          "the default values the level is the S&P 500 index in points and time is in years; "
          "the same equation describes the logarithm of a price (Eq. 18). There is no "
          "randomness: the crash of the source's model is not simulated.",
)

MARKETS_SPECS = (OVERLAPPING_PORTFOLIOS, PRODUCT_SPACE, LOG_PERIODIC)
