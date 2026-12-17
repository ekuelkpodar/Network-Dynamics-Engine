"""Specs of the mutualistic community of plants and animals (PM-201), the
epidemic with a water reservoir (PM-267) and the competition of two languages
(PM-175), all three systems of differential equations run by engine E4.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_LANG = "tests/verification/test_e4_language_competition.py::"
_SIWR = "tests/verification/test_e4_siwr.py::"
_MUT = "tests/verification/test_e4_mutualistic_network.py::"
_FIG2 = "caption of Fig. 2 (the reference SIWR curve)"
_SFIG1 = "caption of Supplementary Fig. 1"

LANGUAGE_COMPETITION = ModelSpec(
    id="PM-175", name="Abrams–Strogatz language competition", engine="E4",
    summary="Two languages compete for the speakers of one well-mixed population in which "
            "everybody speaks exactly one of them. A speaker switches at a rate that grows with "
            "the share of people speaking the other language and with its status. With the "
            "exponent the source fits to census data, the two languages cannot coexist: one of "
            "them loses all its speakers.",
    rule=OdeRule(system="language-competition", variables=("x",)),
    params=(
        ParamSpec(name="status", symbol="s", meaning="relative status of language X, between 0 and 1; "
                  "language Y has status 1 − s", lower=0.0, upper=1.0, default=0.33,
                  default_origin="source",
                  default_reason="Fig. 1a (Scottish Gaelic in Sutherland): the fitted s = 0.33; the "
                                 "other panels give 0.26, 0.40, 0.46 and 0.43"),
        ParamSpec(name="exponent", symbol="a", meaning="how strongly the rate of switching to a language "
                  "grows with its share of speakers (rate proportional to share^a)", lower=0.0,
                  default=1.31, default_origin="source",
                  default_reason="text: 'the exponent a was found to be roughly constant across "
                                 "cultures, with a = 1.31 ± 0.25'"),
        ParamSpec(name="rate", symbol="c", meaning="switching rate per unit of time of a speaker when "
                  "everybody else speaks the other language and it has full status", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason="the source fits c to each data set and prints no value; 1 sets the "
                                 "unit of time"),
        ParamSpec(name="share_0", symbol="x(0)", meaning="share of the population speaking X at the "
                  "start", lower=0.0, upper=1.0, default=0.8, default_origin="chosen",
                  default_reason="the source fits x(0) to each data set and prints no value; 0.8 is a "
                                 "large majority that still lies below the tipping point 0.908 of "
                                 "the default status and exponent, so that X declines as in Fig. 1a"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/424900a",
        implemented_from="D. M. Abrams, S. H. Strogatz, 'Modelling the dynamics of language death', "
                         "Nature 424, 900 (2003); the published one-page communication, as the copy "
                         "on the first author's page at Northwestern University",
        url="https://dmabrams.esam.northwestern.edu/pubs/"
            "Abrams%20and%20Strogatz%20-%20Modelling%20the%20dynamics%20of%20language%20death%20-%20Nature%202003.pdf",
        read="full",
        locations="Eq. 1 (dx/dt = y P_yx(x, s) − x P_xy(x, s), y = 1 − x); the symmetry "
                  "P_xy(x, s) = P_yx(1 − x, 1 − s); the fitted forms P_yx = c x^a s and "
                  "P_xy = c (1 − x)^a (1 − s); a = 1.31 ± 0.25; Fig. 1 and its caption (the "
                  "fitted s of five data sets)",
        notes="The whole communication was read (text, equation, caption; the figure's data points "
              "were not measured). The source defines one equation for a well-mixed population "
              "'with no spatial or social structure'; that is what is implemented, without a "
              "network. The source prints no value of c or x(0) and none of its census data, so "
              "its fitted curves cannot be recomputed. The source states that only x = 0 and x = 1 "
              "are stable; for an exponent below 1, outside its fitted range, the equation has a "
              "stable mixed state instead (own algebra, shown by the run). The extension with "
              "feedback on the status that the last paragraph mentions is not specified and not "
              "implemented. See REGISTRY_ISSUES 19.D.3.",
    ),
    analytic=("language_tipping_point", "language_logistic"),
    verification=(
        _LANG + "test_exponent_one_is_the_logistic_curve",
        _LANG + "test_only_the_two_pure_states_are_stable_for_the_fitted_exponent",
        _LANG + "test_symmetry_of_the_two_languages",
        _LANG + "test_rate_only_sets_the_unit_of_time",
        _LANG + "test_fig_1_statuses_all_lead_to_decline_from_their_plotted_start",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. A run "
          "needs a time limit, in units of 1/c.",
)

SIWR = ModelSpec(
    id="PM-267", name="Environmental-reservoir epidemic (SIWR)", engine="E4",
    summary="An epidemic in a well-mixed population with two routes of infection. Infected people "
            "infect susceptible people directly, and they shed the pathogen into a shared water "
            "source from which susceptible people are infected later. The pathogen in the water "
            "decays at its own rate. When it decays slowly the water route acts with a delay: the "
            "outbreak grows more slowly than a directly transmitted one with the same basic "
            "reproductive number, and reaches the same final size.",
    rule=OdeRule(system="siwr", variables=("s", "i", "w", "r")),
    params=(
        ParamSpec(name="person_rate", symbol="β_I", meaning="transmission rate from person to person",
                  unit="1/day", lower=0.0, default=0.6217, default_origin="source", default_reason=_FIG2),
        ParamSpec(name="water_rate", symbol="β_W", meaning="transmission rate of the route person to "
                  "water to person (it includes the shedding into the water)", unit="1/day", lower=0.0,
                  default=0.6217, default_origin="source", default_reason=_FIG2),
        ParamSpec(name="recovery_rate", symbol="γ", meaning="recovery rate; 1/γ is the mean infectious "
                  "period", unit="1/day", lower=0.0, default=0.1340, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="decay_rate", symbol="ξ", meaning="decay rate of the pathogen in the water; 1/ξ is "
                  "its mean lifetime there", unit="1/day", lower=0.0, default=0.0333,
                  default_origin="source",
                  default_reason=_FIG2 + "; Section 4.2.1: a lifetime in the water of 30 days"),
        ParamSpec(name="birth_rate", symbol="μ", meaning="birth rate, equal to the death rate from other "
                  "causes", unit="1/day", lower=0.0, default=0.0, default_origin="source",
                  default_reason=_FIG2 + ": a single outbreak without births and deaths"),
        ParamSpec(name="infected_0", symbol="i(0)", meaning="infected share of the population at the "
                  "start", lower=0.0, upper=1.0, default=0.01, default_origin="source",
                  default_reason=_FIG2 + ": s0 = 0.99, i0 = 0.01"),
        ParamSpec(name="water_0", symbol="w(0)", meaning="scaled pathogen level of the water at the start "
                  "(1 is the level kept up by a wholly infected population)", lower=0.0, default=0.0,
                  default_origin="source", default_reason=_FIG2 + ": w0 = 0"),
        ParamSpec(name="recovered_0", symbol="r(0)", meaning="recovered share of the population at the "
                  "start; the rest, 1 − i(0) − r(0), is susceptible", lower=0.0, upper=1.0, default=0.0,
                  default_origin="source", default_reason=_FIG2 + ": r0 = 0"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s11538-010-9507-6",
        implemented_from="J. H. Tien, D. J. D. Earn, 'Multiple transmission pathways and disease "
                         "dynamics in a waterborne pathogen model', Bulletin of Mathematical Biology "
                         "72, 1506–1533 (2010); the published article, as the copy on the second "
                         "author's page at McMaster University",
        url="https://ms.mcmaster.ca/earn/pdfs/TienEarn2010_BMB_WaterbornePathogens.pdf",
        read="full",
        locations="Section 2 (Eq. 1, the scaling w = ξW/(αN), β_W = b_W N α/ξ, β_I = b_I N and the "
                  "scaled system Eq. 2; Tables 1–2); Section 3.1 (R0, Eq. 7; the endemic state, Eq. "
                  "8); Section 3.2 (growth rate, Eqs. 9–10 and 12); Section 3.3 (global stability, "
                  "Proposition 3); Section 3.4 (final size, Eq. 27, Proposition 4 and its proof, "
                  "Remark 1 with Eq. 28); Section 4.1 (fast water: the SIR model with β_I + β_W, "
                  "Eq. 29); captions of Figs. 2 and 3; Section 4.2.1",
        notes="The whole article was read, with its appendix (the figures were not measured). The "
              "scaled system, Eq. 2, is implemented. The source defines it for a well-mixed "
              "population without a network; the registry lists a static network. What the source "
              "defines is implemented; no network version was invented. Not implemented: the "
              "unscaled system (Eq. 1, the same dynamics in other units), the generalisation with "
              "several infected stages (Appendix) and the fit of an SIR model to SIWR curves "
              "(Section 4.2: simulated annealing whose settings are only partly given). See "
              "REGISTRY_ISSUES 19.D.2.",
    ),
    analytic=("siwr_r0", "siwr_growth_rate", "siwr_r0_from_growth", "siwr_endemic_state",
              "siwr_final_size"),
    verification=(
        _SIWR + "test_conserved_quantity_of_proposition_4",
        _SIWR + "test_final_size_relation",
        _SIWR + "test_final_size_with_pathogen_in_the_water_at_the_start",
        _SIWR + "test_initial_growth_rate_of_eq_9",
        _SIWR + "test_endemic_state_of_eq_8_is_reached",
        _SIWR + "test_no_water_route_is_the_sir_model_and_fast_water_approaches_it",
        _SIWR + "test_published_numbers_of_figs_2_and_3",
        _SIWR + "test_water_route_slows_growth_at_fixed_r0",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. A run "
          "needs a time limit, in days for the default rates (the source's Fig. 2 runs 56 days).",
)

MUTUALISTIC_NETWORK = ModelSpec(
    id="PM-201", name="Mutualistic network dynamics", engine="E4",
    summary="Plant species and the animal species that pollinate them or disperse their seeds, on a "
            "two-sided network: a link joins a plant and an animal that benefit each other. Species "
            "of the same group compete; a species grows faster the more abundant its partners are, "
            "up to a limit set by a handling time. The abundances settle at a fixed point at which "
            "some species may have died out. Mutualism lets more species coexist than competition "
            "alone would.",
    rule=OdeRule(system="mutualistic-network", variables=("N",)),
    params=(
        ParamSpec(name="n_plants", symbol="S_P", meaning="how the nodes are split into plants and "
                  "animals: with a number above 0 the first that many nodes are plants and the rest "
                  "animals; with 0 the split is found from the links (in every connected part the "
                  "node with the lowest number is a plant)", lower=0.0, default=0.0,
                  default_origin="chosen",
                  default_reason="0 works on any two-sided network without knowing how its nodes are "
                                 "numbered; the source has no rule for this (it names the two sets)"),
        ParamSpec(name="growth_plants", symbol="α_P", meaning="intrinsic growth rate of a plant species "
                  "(centre of the interval it is drawn from)", unit="1/time", default=0.975,
                  default_origin="source",
                  default_reason=_SFIG1 + ": α uniform in (0.85, 1.1), whose centre is 0.975"),
        ParamSpec(name="growth_animals", symbol="α_A", meaning="intrinsic growth rate of an animal "
                  "species (centre of its interval); may be negative: an animal that dies out "
                  "without plants", unit="1/time", default=0.975, default_origin="source",
                  default_reason=_SFIG1 + ": α uniform in (0.85, 1.1), whose centre is 0.975"),
        ParamSpec(name="growth_spread", symbol="Δα", meaning="half-width of the interval of the growth "
                  "rates: each species draws its rate uniformly within ± this of the centre",
                  unit="1/time", lower=0.0, default=0.125, default_origin="source",
                  default_reason=_SFIG1 + ": α uniform in (0.85, 1.1), a half-width of 0.125"),
        ParamSpec(name="competition_plants", symbol="β0_P", meaning="competition of a plant species with "
                  "itself (β_ii)", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_SFIG1 + ": β_ii uniform in (0.99, 1.01), centre 1"),
        ParamSpec(name="competition_animals", symbol="β0_A", meaning="competition of an animal species "
                  "with itself (β_ii)", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_SFIG1 + ": β_ii uniform in (0.99, 1.01), centre 1"),
        ParamSpec(name="rho_plants", symbol="ρ_P", meaning="competition between two different plant "
                  "species as a share of the competition of a species with itself (β_ij = ρ β0)",
                  lower=0.0, upper=1.0, default=0.23, default_origin="source",
                  default_reason=_SFIG1 + ": β_ij uniform in (0.22, 0.24), centre 0.23, with β_ii "
                                          "centred on 1"),
        ParamSpec(name="rho_animals", symbol="ρ_A", meaning="competition between two different animal "
                  "species as a share of the competition of a species with itself", lower=0.0,
                  upper=1.0, default=0.23, default_origin="source",
                  default_reason=_SFIG1 + ": β_ij uniform in (0.22, 0.24), centre 0.23, with β_ii "
                                          "centred on 1"),
        ParamSpec(name="competition_spread", symbol="Δβ", meaning="half-width of the intervals of the "
                  "competition coefficients: β_ii is drawn within ± this of β0 and β_ij = β_ji "
                  "within ± this of ρ β0", lower=0.0, default=0.01, default_origin="source",
                  default_reason=_SFIG1 + ": β_ii in (0.99, 1.01) and β_ij in (0.22, 0.24), both a "
                                          "half-width of 0.01"),
        ParamSpec(name="mutualism_plants", symbol="γ0_P", meaning="benefit of a linked animal species to "
                  "a plant species: increase of the plant's growth rate per unit of animal "
                  "abundance, for small abundances", lower=0.0, default=0.2, default_origin="source",
                  default_reason=_SFIG1 + ": γ_ij uniform in (0.19, 0.21), centre 0.2"),
        ParamSpec(name="mutualism_animals", symbol="γ0_A", meaning="benefit of a linked plant species to "
                  "an animal species", lower=0.0, default=0.2, default_origin="source",
                  default_reason=_SFIG1 + ": γ_ij uniform in (0.19, 0.21), centre 0.2"),
        ParamSpec(name="mutualism_spread", symbol="Δγ", meaning="half-width of the interval of the "
                  "mutualistic strengths: every link draws its two strengths within ± this of γ0",
                  lower=0.0, default=0.01, default_origin="source",
                  default_reason=_SFIG1 + ": γ_ij uniform in (0.19, 0.21), a half-width of 0.01"),
        ParamSpec(name="handling_plants", symbol="h_P", meaning="handling time of plants: their benefit "
                  "from mutualism cannot exceed 1/h_P", unit="time", lower=0.0, default=0.1,
                  default_origin="source", default_reason=_SFIG1 + ": h(P) = h(A) = 0.1"),
        ParamSpec(name="handling_animals", symbol="h_A", meaning="handling time of animals: their benefit "
                  "from mutualism cannot exceed 1/h_A", unit="time", lower=0.0, default=0.1,
                  default_origin="source", default_reason=_SFIG1 + ": h(P) = h(A) = 0.1"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature07950",
        implemented_from="U. Bastolla, M. A. Fortuna, A. Pascual-García, A. Ferrera, B. Luque, "
                         "J. Bascompte, 'The architecture of mutualistic networks minimizes "
                         "competition and increases biodiversity', Nature 458, 1018–1020 (2009); the "
                         "published letter with its online Methods, as the copy on the last author's "
                         "laboratory page (bascompte.net), and its Supplementary Information from "
                         "the publisher's page",
        url="https://www.bascompte.net/s/Nature-09.pdf",
        read="full",
        locations="Methods, Eq. 7 (the model) and the definition of nestedness; Supplementary "
                  "Information: Section 1 (Eq. 1, the same model), Section 2 (competition of "
                  "mean-field type; fixed points: Eqs. 2–5; the fully connected case: Eqs. 6–10), "
                  "Section 3.4 (the soft mean field: equal strength on the links of a network; Eqs. "
                  "21 and 23), Section 6.2 and Supplementary Fig. 1 with its caption (the "
                  "simulation and its parameter values)",
        notes="The letter and its Methods were read in full. Of the Supplementary Information, "
              "Sections 1 to 5, the start of Section 6, Section 6.2 and Supplementary Fig. 1 were "
              "read; Section 6.1 (a variant with predation) and the appendices (a proof, the "
              "numerical procedure for Fig. 2, the table of real networks) were not. Eq. 7 is "
              "implemented with competition of the source's mean-field type and one strength for "
              "all links of the network (its soft mean field), each with the uniform spread of "
              "Supplementary Fig. 1. The caption gives one interval for γ_ij; the benefit to the "
              "plant and the benefit to the animal of a link are drawn separately here (the "
              "source's equations keep the two matrices apart; the caption does not say). The "
              "source integrates with a fourth-order Runge-Kutta scheme of unstated step; the "
              "engine's adaptive scheme is used. Not implemented: the predicted maximum number of "
              "species of the main text (Eqs. 1–6, a calculation on the matrix, not a dynamics; "
              "its ingredient, the effective competition matrix, is in unde.analytic), the "
              "assembly argument of Supplementary Section 5, the variant with predation, and the "
              "56 real networks, which the source lists by reference only. The source's example "
              "of Supplementary Fig. 1 (50 plants, 25 animals: 17 plants and 1 animal die out "
              "without mutualism) is one draw of unpublished random numbers; the numbers found "
              "here are in REGISTRY_ISSUES 19.D.1.",
    ),
    analytic=("mutualism_weak_fixed_point", "mutualism_effective_competition",
              "mutualism_weak_threshold", "mutualism_ratio", "mean_field_competition", "nestedness"),
    verification=(
        _MUT + "test_one_plant_and_one_animal_reach_the_root_of_the_quadratic",
        _MUT + "test_weak_mutualism_fixed_point_on_a_nested_network",
        _MUT + "test_pure_competition_reaches_the_solution_of_eq_2",
        _MUT + "test_fully_connected_threshold_between_weak_and_strong_mutualism",
        _MUT + "test_fixed_point_with_handling_time_agrees_with_a_root_finder",
        _MUT + "test_link_weights_and_drawn_coefficients_enter_as_in_eq_7",
        _MUT + "test_mutualism_lets_more_species_persist_as_in_supplementary_fig_1",
        _MUT + "test_nestedness_of_the_methods",
    ),
    notes="Needs a two-sided network: every link joins a plant and an animal (a star, a path, a ring "
          "with an even number of nodes, a square lattice, or an uploaded list of plant-animal "
          "links). Link weights, if any, multiply the strength of the link. With the default "
          "spreads the growth rates, the competition coefficients, the strengths and the initial "
          "abundances (uniform between 0 and 1, as in the source) are drawn afresh for every "
          "realisation; with the three spreads at 0 and given initial values a run has no "
          "randomness. A run needs a time limit (the source's example runs to time 200). In the "
          "equations an abundance never reaches zero: a species is counted as present while its "
          "abundance is above 0.000001, a convention of this library. At most 2000 species. With "
          "both handling times at 0 and mutualism above the weak regime the abundances become "
          "infinite in a finite time: the run then ends early with the reason size-limit, when an "
          "abundance reaches 1,000,000,000.",
)

ECOLOGY_SPECS = (MUTUALISTIC_NETWORK, SIWR, LANGUAGE_COMPETITION)

#: nothing of this package is blocked
BLOCKED_ECOLOGY: dict[str, str] = {}
