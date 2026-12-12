"""Specifications of collective-attention competition (PM-316, engine E4) and
the metabolic flux cascade (PM-278, engine E8) and self-organized bistability
(PM-291, engine E1).  They are listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ActivityEnergyRule, FluxCascadeRule, ModelSpec, OdeRule, ParamSpec, SourceRef

_T = "tests/verification/test_batch10_bistable.py::"
_METHODS = "Methods, 'Reducing dimensionality'"

ATTENTION_COMPETITION = ModelSpec(
    id="PM-316", name="Collective-attention competition", engine="E4",
    summary="Topics grow by imitation, wear out as their own recent content piles up, and compete "
            "with all other topics for a limited amount of attention.",
    rule=OdeRule(system="attention-competition", variables=("L", "Y")),
    params=(
        ParamSpec(name="topics", symbol="N", meaning="number of topics", lower=1.0,
                  default=300.0, default_origin="source",
                  default_reason=_METHODS + ": 'The parameters for our simulations for the Twitter "
                                 "dataset are N = 300, α = 0.005, c = 2.4, K = 1.0'"),
        ParamSpec(name="production_rate", symbol="r_p", unit="1/time", lower=0.0,
                  meaning="rate at which content on a topic breeds more content on it (imitation)",
                  default=12.0, default_origin="source",
                  default_reason=_METHODS + ": r_c = r_p = r, 'varied within a range r ∈ {9.0, 10.0, "
                                 "11.0, 12.0}'; 12.0 is the last of the four values (the source does "
                                 "not single one out)"),
        ParamSpec(name="consumption_rate", symbol="r_c", unit="1/time", lower=0.0,
                  meaning="rate at which the remembered content of a topic uses up the attention "
                          "available to it (boredom)",
                  default=12.0, default_origin="source",
                  default_reason=_METHODS + ": r_c = r_p = r, with r ∈ {9.0, 10.0, 11.0, 12.0}; kept "
                                 "equal to the production rate as the source does"),
        ParamSpec(name="memory_decay", symbol="α", unit="1/time", lower=0.0,
                  meaning="rate at which past content of a topic is forgotten",
                  default=0.005, default_origin="source", default_reason=_METHODS + ": α = 0.005"),
        ParamSpec(name="competition", symbol="c", lower=0.0,
                  meaning="how strongly every other topic's volume slows a topic's growth",
                  default=2.4, default_origin="source", default_reason=_METHODS + ": c = 2.4"),
        ParamSpec(name="capacity", symbol="K", lower=1e-12,
                  meaning="carrying capacity: scales how much remembered content a topic can bear",
                  default=1.0, default_origin="source",
                  default_reason=_METHODS + ": K = 1.0; main text below Eq. 1: 'we set this parameter "
                                 "to 1 throughout the numerical analysis'"),
        ParamSpec(name="transient", symbol="", unit="time", lower=0.0,
                  meaning="time before which peaks are not counted",
                  default=500.0, default_origin="source",
                  default_reason=_METHODS + ": 'we allow for a transient of 500 time units in our "
                                 "simulations before starting the measurement'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41467-019-09311-w",
        implemented_from="Lorenz-Spreen, Mønsted, Hövel, Lehmann, 'Accelerating dynamics of collective "
                         "attention', Nature Communications 10, 1759 (2019); the published open-access "
                         "article",
        url="https://www.nature.com/articles/s41467-019-09311-w.pdf", read="sections",
        locations="Results, 'Topics compete for finite collective attention': Eq. (1) and the meaning of "
                  "r_p, r_c, α, K and c; 'Faster communication causes temporal fragmentation'; caption "
                  "of Fig. 3; Methods, 'Reducing dimensionality': Eqs. (2)-(3), the parameter values, "
                  "the initial condition and the transient; Methods, 'Analytic solutions for a single "
                  "topic': Eqs. (4)-(14)",
        notes="Read: the model section of the Results, the caption of Fig. 3 and the two Methods "
              "sections on the model, in full. Not read closely: the empirical sections on the data "
              "sets. The Supplementary Information was not read, so Supplementary Table 11 and "
              "Supplementary Figs. 8-12 are not used. The model has no network: every topic competes "
              "with every other with the same strength c (the source says it uses 'a well-mixed "
              "modeling approach'); the registry row claims a static network, with low confidence. "
              "The equations are integrated in the form of Eqs. (2)-(3), with ln L_i as the state "
              "instead of L_i: between two peaks a volume falls far below the smallest number a "
              "double holds. The source starts with 'empty memory (Y_i(0) = L_i(0))'; that is what a "
              "run without starting values does, with L_i(0) uniform between 0 and 1. Eq. (13) prints "
              "2 K r_p / r_c for the largest volume of a single topic; Eq. (12), which it is derived "
              "from and which satisfies the differential equation, gives K r_p / (2 r_c), a quarter "
              "of that: read as a misprint. Not reproduced, and not tested: the distributions of "
              "Fig. 3e-h (averages over 100 realisations of 300 topics, fitted to data, with the "
              "relative gains measured at a time resolution the article does not state).",
    ),
    analytic=("attention_single_topic", "attention_peak_height", "attention_equal_state"),
    verification=(
        _T + "test_single_topic_follows_eqs_11_and_12",
        _T + "test_single_topic_peak_height_depends_on_the_ratio_of_the_rates",
        _T + "test_attention_matches_the_delay_form_of_eq_1",
        _T + "test_attention_equal_state_and_no_memory_limit",
    ),
)

FLUX_CASCADE = ModelSpec(
    id="PM-278", name="Metabolic flux cascade", engine="E8",
    summary="Removing a reaction can leave a metabolite that nothing produces or nothing consumes; "
            "every reaction that uses such a metabolite stops too, and so on.",
    rule=FluxCascadeRule(metabolites="metabolites", reservoirs="reservoirs", reversible="reversible"),
    params=(
        ParamSpec(name="metabolites", symbol="N_m", lower=1.0,
                  meaning="number of metabolite nodes: nodes 0 to N_m − 1 are metabolites, all "
                          "other nodes are reactions"),
        ParamSpec(name="reservoirs", symbol="", kind="vector", lower=-1.0,
                  meaning="node numbers of further metabolites treated as unlimited reservoirs "
                          "(the source's external metabolites), or −1 alone for none. Metabolites "
                          "that nothing produces or nothing consumes in the intact network are "
                          "always reservoirs",
                  default=(-1.0,), default_origin="chosen",
                  default_reason="the source takes the external metabolites from the compartments of "
                                 "each reconstruction, which a bare network does not carry; without a "
                                 "list only the metabolites the topology itself marks are exempt"),
        ParamSpec(name="reversible", symbol="", kind="choice", choices=("mirror-pairs", "none"),
                  meaning="'mirror-pairs': two reaction nodes whose arrows are exact mirror images are "
                          "the two directions of one reversible reaction; 'none': every reaction node "
                          "is a reaction of its own",
                  default="mirror-pairs", default_origin="source",
                  default_reason="'Reversible Reactions' and Fig. 1: each reversible reaction is 'a "
                                 "coupled pair of reaction half-nodes' (6f and 6r in Fig. 1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0803571105",
        implemented_from="Smart, Amaral, Ottino, 'Cascading failure and robustness in metabolic "
                         "networks', Proc. Natl. Acad. Sci. USA 105, 13223 (2008); the published "
                         "article as deposited in PubMed Central (PMC2533172), text, figures and "
                         "equation images",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC2533172/", read="full",
        locations="'Analysis': the directed two-sided graph; 'The Topological Flux Balance (TFB) "
                  "Criterion' (viable metabolite, reservoirs, 'a reaction is viable ... if and only if "
                  "each of its reactants and products are viable'); 'The Algorithm', steps 1-3; "
                  "'Reversible Reactions'; Fig. 1 and its caption; 'Results' (damage d); 'Rigid "
                  "Clusters in Metabolic Networks' (UU, BS and BN metabolites); Eqs. (1)-(15); Table 1",
        notes="Read in full from PubMed Central; the supporting information (one figure, S1) could "
              "not be fetched and was not read. The registry files the model under E8 (flow "
              "optimization); nothing is optimized: the rule is a removal cascade on the topology. "
              "Layout (a convention of this library): metabolites are the first N_m nodes, and the two "
              "halves of a reversible reaction are recognised as two reaction nodes with mirror-image "
              "arrows. Each step applies stage 2 of the algorithm (delete unbalanced metabolites; the "
              "source's direction rule for reversible reactions is applied at the same time, as in "
              "Fig. 1C) and then stage 3 (delete the reactions linked to them). The same stages are "
              "applied once to the intact network before any removal, so that the damage counts only "
              "what the removal causes; the source says that before deletions all metabolites meet the "
              "criterion and does not say when directions are first fixed. Damage d counts reactions, "
              "the removed one included, a reversible reaction once; a reaction that only loses one "
              "half is not counted. Fig. 1 of the source does not follow its own algorithm: in panels "
              "C-E reaction 2 survives the deletion of its product f, although step 3 deletes 'any "
              "reaction node that shares an edge with a nonoperational metabolite'; applied to the "
              "network of Fig. 1A the written algorithm removes all nine reactions, not three. The "
              "text is followed (it is stated twice, and the section on branched metabolites relies on "
              "it). The caption of Fig. 1 also swaps metabolites i and j in places. As a plausibility "
              "check outside the tests, the written rule was run on the four reconstructions as "
              "distributed by the BiGG database in 2026 (not the 2008 files): the share of cascades "
              "with d ≤ 10 was 0.80-0.92 and the largest cascades 68-233 reactions, against the "
              "source's 'about 90%' and '50 to 80'; the metabolite classes of Table 1 were matched "
              "only roughly. Not implemented: the degree-preserving rewiring of the null model and "
              "the supernode decomposition (Eqs. 4, 11-15).",
    ),
    analytic=("flux_metabolite_classes", "flux_rigid_cluster_parameter"),
    verification=(
        _T + "test_flux_cascade_matches_a_set_based_fixed_point",
        _T + "test_flux_cascade_on_the_network_of_fig_1",
        _T + "test_rigid_cluster_goes_as_a_whole",
        _T + "test_reversible_reaction_rules",
        _T + "test_rigid_cluster_parameters_of_table_1",
    ),
)

_FIG3 = "caption of Fig. 3: 'Parameter values: a = −1.3, ω = c = D = σ = 1'"

SELF_ORGANIZED_BISTABILITY = ModelSpec(
    id="PM-291", name="Self-organized bistability", engine="E1",
    summary="Activity feeds on a conserved energy; slow driving and loss at the edges bring the "
            "system to the point where an active and a quiet phase coexist, with many small "
            "avalanches and occasional system-wide ones.",
    rule=ActivityEnergyRule(ensemble="ensemble"),
    params=(
        ParamSpec(name="a", symbol="a", meaning="growth rate of activity where there is no energy "
                  "(negative: activity dies)", default=-1.3, default_origin="source", default_reason=_FIG3),
        ParamSpec(name="b", symbol="b", meaning="coefficient of the quadratic term −b ρ²; negative "
                  "values make activity help itself (facilitation) and the transition abrupt",
                  default=-2.0, default_origin="source",
                  default_reason="Fig. 3, third column (b = −2, the regime dominated by system-wide "
                                 "avalanches); the source also shows b = −0.1 and b = −1"),
        ParamSpec(name="c", symbol="c", meaning="coefficient of the cubic term −c ρ³, which keeps the "
                  "activity bounded", lower=0.0, default=1.0, default_origin="source", default_reason=_FIG3),
        ParamSpec(name="omega", symbol="ω", meaning="how strongly the local energy raises the growth "
                  "rate of activity", lower=0.0, default=1.0, default_origin="source", default_reason=_FIG3),
        ParamSpec(name="diffusion", symbol="D", meaning="diffusion constant: how fast activity spreads "
                  "to neighbouring sites, carrying energy with it", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_FIG3),
        ParamSpec(name="noise", symbol="σ", meaning="amplitude of the noise, which is proportional to "
                  "the square root of the local activity", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_FIG3),
        ParamSpec(name="side", symbol="L", meaning="side of the square lattice (L × L sites)", lower=2.0,
                  default=64.0, default_origin="source",
                  default_reason="caption of Fig. 3: 'System size in the first two rows is L² = 2^12'"),
        ParamSpec(name="kick", symbol="", meaning="activity and energy added at one random site to "
                  "start an avalanche (self-organized ensemble)", lower=1e-12, default=0.1,
                  default_origin="source",
                  default_reason="footnote on driving: 'increasing both ρ(x,t) and E(x,t) at a given "
                                 "point by some amount (0.1) to create a new avalanche when the "
                                 "absorbing state has been reached'"),
        ParamSpec(name="dt", symbol="Δt", unit="time", meaning="integration step", lower=1e-6,
                  default=0.01, default_origin="chosen",
                  default_reason="the source gives no step. The scheme is of first order: at b = −2 and "
                                 "mean energy 0.6 the stationary activity on 64 × 64 sites was 1.49, "
                                 "1.38, 1.31, 1.28 and 1.26 for Δt = 0.1, 0.05, 0.02, 0.01 and 0.005 "
                                 "(about 1.25 read from the source's Fig. 3); 0.01 is within 3% of the "
                                 "limit"),
        ParamSpec(name="initial_energy", symbol="E₀", meaning="energy on every site at the start",
                  default=0.5, default_origin="chosen",
                  default_reason="the source gives no starting energy; the self-organized state does "
                                 "not depend on it. 0.5 is just below the range in which the mean "
                                 "energy moves at the default b = −2 (about 0.45 to 0.82 in Fig. 3), so "
                                 "the approach is short; for b = −1 start near 1.1, for b = −0.1 near 1.35"),
        ParamSpec(name="initial_density", symbol="ρ₀", meaning="activity on every site at the start "
                  "(fixed-energy ensemble only)", lower=0.0, default=1.5, default_origin="chosen",
                  default_reason="the source starts 'by either low or high densities' and gives no "
                                 "numbers; 1.5 is a high density at the default b = −2"),
        ParamSpec(name="ensemble", symbol="", kind="choice", choices=("self-organized", "fixed-energy"),
                  meaning="'self-organized': open edges and slow driving, one avalanche per step; "
                          "'fixed-energy': closed (periodic) lattice with constant total energy, one "
                          "unit of time per step",
                  default="self-organized", default_origin="source",
                  default_reason="the self-organized ensemble is the subject of the source; the "
                                 "fixed-energy ensemble is its Fig. 3, upper row"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.116.240601",
        implemented_from="di Santo, Burioni, Vezzani, Muñoz, 'Self-organized bistability associated with "
                         "first-order phase transitions', Phys. Rev. Lett. 116, 240601 (2016); read as "
                         "the authors' arXiv version 1605.05161 (same paper; LaTeX source and figures)",
        url="https://arxiv.org/abs/1605.05161", read="full",
        locations="'SOC vs SOB: beyond mean-field': Eq. (2) (the two Langevin equations, the noise "
                  "correlations), the footnote on driving and dissipation, the fixed-energy ensemble "
                  "and the three regimes; Fig. 3 and its caption; 'SOC vs SOB: mean-field picture' and "
                  "Fig. 2 (the equation without space and noise). The integration scheme the source "
                  "names was read in Dornic, Chaté, Muñoz, Phys. Rev. Lett. 94, 100601 (2005), arXiv "
                  "cond-mat/0404105v2, Eqs. (2)-(6)",
        notes="Read as the arXiv preprint, not the journal text. Of the three things the source "
              "presents (a sandpile with facilitation, a mean-field equation, and the Langevin "
              "equations) the Langevin equations are implemented: they are the theory the source "
              "proposes and the only one whose parameters it prints. The model has no input network: "
              "the equations live on a square lattice, which the engine builds (the registry row "
              "claims a static network). The source leaves these points of the simulation open; "
              "each is read in the most literal way and marked: (1) the step Δt (see the parameter); "
              "(2) the scheme for the nonlinear terms (the cited scheme integrates its own −bρ² "
              "exactly; here −bρ² − cρ³ takes one Runge-Kutta step of order 4); (3) which site is "
              "driven ('a given point': here a site chosen uniformly at random each time); (4) the "
              "open boundary (here: no activity beyond the edge, so that what diffuses out is lost, "
              "energy included); (5) the size of an avalanche, which the source does not define for "
              "the Langevin equations (here: activity summed over sites and integrated over time; "
              "duration: time until no activity is left); (6) the starting energy. With these "
              "readings the source's central results were reproduced on 64 × 64 sites: at b = −2, "
              "100 000 avalanches (Δt = 0.02) gave regular avalanches up to a size of about 10³ and, "
              "separated by a gap of two decades, system-wide ones of size above 10⁵, while the mean "
              "energy moved between 0.46 and 0.72 (source: about 0.45 to 0.82, coexistence point "
              "about 0.6); at b = −0.1 the sizes filled every bin up to 3 × 10⁴ with no gap and the "
              "energy stayed between 1.35 and 1.40 (source: about 1.39 to 1.42). Not reproduced, and "
              "not tested: the exponents τ and τ_t (a rough estimate at b = −0.1 on 64 × 64 sites gave "
              "about 1.4 where the source reports 1.26; the size is not defined by the source and "
              "the lattice is small) and the size distributions for larger lattices. Not implemented: "
              "the facilitated sandpile of Fig. 1 (its rule is given by examples only) and the "
              "mean-field equations with rates h and ε as a model of their own (integrated literally "
              "they leave the quiet state late, at an energy well above the one drawn in Fig. 2B, "
              "because nothing restarts the activity). The registry's key parameters, a driving rate "
              "and a dissipation rate, are those of that mean-field equation; in the Langevin "
              "equations driving is infinitely slow and dissipation happens at the edges, so there "
              "are no such rates.",
    ),
    analytic=("sob_mean_field_density", "sob_mean_field_bistable_range", "linear_noise_moments"),
    verification=(
        _T + "test_linear_noise_step_has_the_exact_moments",
        _T + "test_without_noise_the_density_is_the_mean_field_branch",
        _T + "test_fixed_energy_conserves_energy_exactly",
        _T + "test_fixed_energy_density_of_fig_3",
        _T + "test_self_organized_avalanches_are_bimodal_at_b_minus_2",
    ),
)

BISTABLE_SPECS = (ATTENTION_COMPETITION, FLUX_CASCADE, SELF_ORGANIZED_BISTABILITY)

#: registry rows of this package that were attempted and not implemented
BLOCKED_BISTABLE: dict[str, str] = {}
