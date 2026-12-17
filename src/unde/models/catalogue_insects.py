"""Specs of the self-organizing hierarchy of Bonabeau, Theraulaz and
Deneubourg (PM-237) and of the Ant System (PM-066), both engine E12, and the
reason why the fixed-threshold model of division of labour (PM-306) is
blocked.  They are added to :data:`unde.models.catalogue.SPECS` and
``BLOCKED``.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, ParamSpec, SourceRef

_H = "tests/verification/test_e12_hierarchy.py::"
_A = "tests/verification/test_e12_ant_system.py::"

HIERARCHY = ModelSpec(
    id="PM-237", name="Self-organizing hierarchy (Bonabeau)", engine="E12",
    summary="Individuals wander over a lattice and fight when two meet. The winner becomes likelier "
            "to win its next fights and the loser likelier to lose, while everyone slowly forgets. "
            "When the individuals are sparse nobody stays ahead; above a certain density a stable "
            "ranking from constant winners to constant losers forms.",
    rule=AgentRule(model="contest-hierarchy"),
    params=(
        ParamSpec(name="individuals", symbol="N", source_symbol="N", lower=2.0,
                  meaning="number of individuals (a whole number)",
                  default=500.0, default_origin="source",
                  default_reason="Sec. 2, Fig. 6: 'N = 500 (diamonds) and N = 50 000 (crosses)', with "
                                 "similar curves; the smaller of the two"),
        ParamSpec(name="density", symbol="ρ", source_symbol="rho", lower=0.0, upper=2.0,
                  meaning="individuals per lattice site: the lattice is given the side L nearest to "
                          "√(N/ρ), and the run reports the density N/L² it actually has",
                  default=0.3, default_origin="chosen",
                  default_reason="the source varies it from 0.05 to 0.55 (Figs. 5 and 6); 0.3 lies "
                                 "above the critical density of about 0.1 it reports for the default "
                                 "η and μ, so the default run shows a hierarchy"),
        ParamSpec(name="eta", symbol="η", source_symbol="eta", lower=0.0,
                  meaning="how much a difference in force decides a fight: the stronger of two wins "
                          "with probability 1 / (1 + exp(−η × difference))",
                  default=5.0, default_origin="source",
                  default_reason="Sec. 2: 'The values used in these figures are η = 5 and μ = 0.1' "
                                 "(Figs. 1-4; also Figs. 5 and 6)"),
        ParamSpec(name="mu", symbol="μ", source_symbol="mu", lower=0.0,
                  meaning="forgetting: in every time step each force F moves towards zero by "
                          "μ tanh(F) (or by μ F, see relaxation)",
                  default=0.1, default_origin="source", default_reason="Sec. 2: 'η = 5 and μ = 0.1'"),
        ParamSpec(name="relaxation", symbol="", kind="choice", choices=("tanh", "linear"),
                  meaning="tanh: F → F − μ tanh(F), the rule of the source's simulations. linear: "
                          "F → F − μ F, the other rule it mentions",
                  default="tanh", default_origin="source",
                  default_reason="Sec. 2: 'The forces of all individuals relax towards 0 at each time "
                                 "step as follows: F → F − μ tanh(F)'; the linear rule is named at the "
                                 "end of Sec. 2"),
        ParamSpec(name="steps_per_record", symbol="", lower=1.0,
                  meaning="number of time steps in one step of the engine, after which the state is "
                          "recorded (a whole number)",
                  default=100.0, default_origin="chosen",
                  default_reason="not a quantity of the source: with the default limit of 1000 engine "
                                 "steps a run then covers 100 000 time steps (the source's Figs. 5 and "
                                 "6 use 1 000 000)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0378-4371(95)00064-e",
        implemented_from="Bonabeau, Theraulaz, Deneubourg, 'Phase diagram of a model of self-organizing "
                         "hierarchies', Physica A 217, 373-392 (1995): a scan of the published article "
                         "on the second author's page at CNRS",
        url="https://guy-theraulaz.cnrs.fr/wp-content/uploads/2026/05/12.pdf", read="full",
        locations="Sec. 1 (the fight and the force); Sec. 2 (the lattice simulation, the dominance "
                  "index X, the order parameter σ², Figs. 1-6); Sec. 3: Eqs. 2-5 and the statements "
                  "on the bifurcation; Sec. 4: Eqs. 6-9; Sec. 5: Eqs. 10-18",
        notes="Read in full (20 pages; Figs. 5 and 6 read from the page images). Implemented: the "
              "lattice simulation of Sec. 2. The mean-field equations of Sec. 3 (Eq. 2, deterministic "
              "with a small added noise) are not a model of the engine; their results are in "
              "unde.analytic. The source's own lattice is used, so there is no network to supply. "
              "The text leaves details of the simulation open, read here as follows: the lattice is "
              "periodic; a move goes to one of the four nearest sites; 'there are 0, 1, or 2 "
              "individuals at any particular site' is kept by refusing a move onto a site that holds "
              "two; the individuals move one after the other in a fixed order; they start at random "
              "places and with force zero; fights come after the moves and relaxation after the "
              "fights. With these readings the critical density of about 0.1 of Figs. 5 and 6 "
              "(η = 5) and the later, steeper rise for η = 0.05 are reproduced, though not every "
              "plotted point (REGISTRY_ISSUES 20.E.2). The quantity the figures call σ/N can only be "
              "σ²/N, and the lattice sizes in the captions of Figs. 2-4 (55, 70, 100 for 50 000 "
              "individuals) cannot be as printed (20.E.2).",
    ),
    analytic=("hierarchy_win_probability", "hierarchy_meeting_rate",
              "hierarchy_mean_field_critical_density", "hierarchy_tricritical_eta",
              "hierarchy_mean_field_profile", "hierarchy_linear_profile_variance"),
    verification=(
        _H + "test_two_individuals_on_one_site_follow_the_exact_chain",
        _H + "test_forces_after_one_fight_are_exact",
        _H + "test_bookkeeping_and_site_limit",
        _H + "test_meeting_rate_of_the_walk[0.1]",
        _H + "test_meeting_rate_of_the_walk[0.5]",
        _H + "test_meeting_rate_of_the_walk[1.5]",
        _H + "test_no_hierarchy_below_the_critical_density_of_fig_6",
        _H + "test_hierarchy_above_the_critical_density_of_fig_6",
        _H + "test_small_eta_needs_a_higher_density_as_in_fig_5",
        _H + "test_linear_profile_without_forgetting",
        _H + "test_mean_field_threshold_is_where_the_flat_state_loses_stability[2]",
        _H + "test_mean_field_threshold_is_where_the_flat_state_loses_stability[11]",
        _H + "test_mean_field_profile_of_eq_17",
    ),
    notes="There is no initial condition to choose: the individuals start at random places with force "
          "zero. One step of the engine is steps_per_record time steps, so the default limit of 1000 "
          "steps is 100 000 time steps; a run has no end of its own. Reported: the order parameter "
          "per individual σ²/N, with σ² = Σ (X − ½)² and X the share of its fights an individual has "
          "won since the start (½ for one that has not fought); the share of the individuals that "
          "fought per time step since the last record; and the spread (standard deviation) of the "
          "forces. σ²/N is 0 without a hierarchy and 1/12 ≈ 0.083 for a ranking in which the "
          "dominance indices are spread evenly from 0 to 1. Because X counts all fights since the "
          "start, σ²/N responds slowly: near the critical density it is still changing after 100 000 "
          "time steps. In a developed hierarchy the forces grow without bound, as in the source.",
)

ANT_SYSTEM = ModelSpec(
    id="PM-066", name="Ant colony stigmergy", engine="E12",
    summary="Ants look for a short round trip through a set of towns. Each ant builds a tour town by "
            "town, preferring near towns and roads that carry much trail; afterwards every ant lays "
            "trail on the roads it used, more for a shorter tour, and old trail evaporates. Over the "
            "cycles the trail gathers on the roads of short tours.",
    rule=AgentRule(model="ant-system"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="alpha", lower=0.0,
                  meaning="relative importance of the trail in an ant's choice of the next town",
                  default=1.0, default_origin="source",
                  default_reason="Sec. IV: 'The default value of the parameters was α = 1, β = 1, "
                                 "ρ = 0.5, Q = 100'"),
        ParamSpec(name="beta", symbol="β", source_symbol="beta", lower=0.0,
                  meaning="relative importance of the visibility 1/distance in that choice",
                  default=1.0, default_origin="source",
                  default_reason="Sec. IV, the same sentence (the best set found there for ant-cycle "
                                 "is α = 1, β = 5, ρ = 0.5, Table I)"),
        ParamSpec(name="rho", symbol="ρ", source_symbol="rho", lower=0.0, upper=1.0,
                  meaning="trail persistence: the share of the trail that is left after a cycle "
                          "(1 − ρ evaporates); below 1",
                  default=0.5, default_origin="source", default_reason="Sec. IV, the same sentence"),
        ParamSpec(name="Q", symbol="Q", source_symbol="Q", lower=0.0,
                  meaning="amount of trail an ant lays per cycle: Q / (length of its tour) on every "
                          "edge of the tour",
                  default=100.0, default_origin="source", default_reason="Sec. IV, the same sentence"),
        ParamSpec(name="c", symbol="c", source_symbol="c", lower=0.0,
                  meaning="trail on every edge at the start (above 0)",
                  default=1.0, default_origin="chosen",
                  default_reason="the source says only 'a small positive constant c' (Sec. II). 1 is "
                                 "of the order of what the ants add to an edge in the first cycle of "
                                 "the default problem; on the 4 × 4 grid values from 0.000001 to 1 "
                                 "gave the same number of cycles to the optimum within chance "
                                 "(REGISTRY_ISSUES 20.E.3)"),
        ParamSpec(name="ants", symbol="m", source_symbol="m", lower=0.0,
                  meaning="number of ants (a whole number); 0 stands for one ant per town",
                  default=0.0, default_origin="source",
                  default_reason="Sec. IV: 'The number m of ants has always been set equal to the "
                                 "number n of cities'"),
        ParamSpec(name="elitist_ants", symbol="e", source_symbol="e", lower=0.0,
                  meaning="number of elitist ants (a whole number): in every cycle each edge of the "
                          "best tour found so far gains e × Q / (its length) more trail",
                  default=0.0, default_origin="source",
                  default_reason="the ant-cycle algorithm of Sec. III has none; the elitist strategy "
                                 "is the modification of Sec. V-C, which found e = 8 good for 30 "
                                 "towns"),
        ParamSpec(name="placement", symbol="", kind="choice", choices=("uniform", "random"),
                  meaning="uniform: the same number of ants starts at every town (the number of ants "
                          "must be a multiple of the number of towns). random: every ant starts at a "
                          "town drawn at random. An ant starts every cycle at the same town",
                  default="uniform", default_origin="source",
                  default_reason="Sec. V-B, footnote 5: 'Uniform distribution was the default starting "
                                 "configuration in the experiments'"),
        ParamSpec(name="grid_side", symbol="T", source_symbol="T", lower=2.0,
                  meaning="the towns are the T × T points of a square grid (a whole number)",
                  default=4.0, default_origin="source",
                  default_reason="Sec. V-A and Fig. 11: 'a 4 × 4 grid of evenly spaced points', the "
                                 "test problem with a known shortest tour (160)"),
        ParamSpec(name="grid_edge", symbol="", lower=0.0, unit="length",
                  meaning="distance between neighbouring points of the grid",
                  default=10.0, default_origin="source",
                  default_reason="Sec. V-A: '160 if each edge has length 10'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/3477.484436",
        implemented_from="Dorigo, Maniezzo, Colorni, 'Ant System: optimization by a colony of "
                         "cooperating agents', IEEE Transactions on Systems, Man, and Cybernetics - "
                         "Part B 26(1), 29-41 (1996): the published article, read from a copy on a "
                         "university course page",
        url="https://sci2s.ugr.es/sites/default/files/files/Teaching/GraduatesCourses/Metaheuristicas/"
            "Bibliography/Ant_System_Dorigo_IEEE_SMC_1996.pdf", read="full",
        locations="Sec. II: formulas 1-4, the tabu list and the visibility; Sec. III: the ant-cycle "
                  "algorithm (steps 1-6) and the stagnation behaviour; Sec. IV: default parameters, "
                  "Table I; Sec. V-A: the grid problems, Figs. 11-13; Sec. V-B: placement of the "
                  "ants; Sec. V-C: elitist ants; Sec. V-D: Table II",
        notes="Read in full (13 pages). Implemented: the ant-cycle algorithm on a symmetric "
              "travelling salesman problem with Euclidean distances, with the elitist strategy as an "
              "option. Not implemented: ant-density and ant-quantity (Sec. III states what an ant "
              "lays in them but not when the trail evaporates, and refers to earlier reports), the "
              "asymmetric problem, quadratic assignment and job-shop scheduling (Sec. VII). The "
              "towns are a complete graph with distances, so there is no network to supply: the "
              "catalogue offers the source's grid problems, and from Python any list of town "
              "coordinates. The source's main benchmark, Oliver30, cannot be offered: its "
              "coordinates are in another paper. Two points the source does not settle: the initial "
              "trail c (see the parameter), and what an ant does when every trail it could follow "
              "has evaporated to exactly zero, where formula 4 is 0/0; the choice is then made by "
              "visibility alone, which is formula 4 for equal trails. Table II's numbers of cycles "
              "are given without the parameters used and are not asserted (REGISTRY_ISSUES 20.E.3).",
    ),
    analytic=("ant_transition_probabilities", "ant_repeated_tour_trail", "ant_grid_shortest_tour"),
    verification=(
        _A + "test_tours_follow_formula_4",
        _A + "test_trail_update_is_formulas_1_to_3",
        _A + "test_trail_budget_is_exact",
        _A + "test_three_towns_exact",
        _A + "test_vanished_trails_fall_back_on_visibility",
        _A + "test_shortest_tour_of_the_three_by_three_grid_by_enumeration",
        _A + "test_grid_optima_of_table_2[4]",
        _A + "test_grid_optima_of_table_2[5]",
        _A + "test_grid_optima_of_table_2[6]",
        _A + "test_communication_helps_as_in_fig_12",
        _A + "test_stagnation_ends_the_run",
        _A + "test_elitist_ants_add_trail_on_the_best_tour",
    ),
    notes="One step of the engine is one cycle: every ant builds a complete tour, then the trail is "
          "updated. A run ends when all ants make the same tour (the source's stagnation; reported as "
          "absorbed) or at the step limit, the source's NC_MAX. With three towns, or a single ant, "
          "that happens in the first cycle. Reported per cycle: the length of the best tour found so "
          "far, the shortest and the mean tour of the cycle, and the spread (standard deviation) of "
          "the tour lengths of the cycle, which stays above zero while the ants still explore. For "
          "each town the run returns its coordinates and its place in the best tour. From Python, "
          "initial=[x1, ..., xn, y1, ..., yn] replaces the grid by any towns. The work per cycle "
          "grows as ants × towns². The shortest tour of the T × T grid is T² × edge for even T "
          "(160 for the default) and (T² − 1 + √2) × edge for odd T.",
)

INSECTS_SPECS = (HIERARCHY, ANT_SYSTEM)

BLOCKED_INSECTS: dict[str, str] = {
    "PM-306": "Response-threshold division of labour: the source (Bonabeau, Theraulaz, Deneubourg, "
              "Proc. R. Soc. Lond. B 263, 1565-1569 (1996), read in full) does not say what happens "
              "when its Eq. 3 takes the stimulus below zero, which it does with the published "
              "parameters. Read literally (the response s²/(s² + θ²) of Eq. 1 then grows with the "
              "negative stimulus) the stimulus runs away to minus infinity: in 100% of 40 runs with "
              "10 individuals for major fractions up to 0.6 and in 80%, 47% and 12% of runs with 100 "
              "individuals at fractions 0.1, 0.2 and 0.3, so the curve of Fig. 2 does not appear. "
              "Holding the stimulus at zero, or letting nobody respond below zero, neither of which "
              "the text says, both give the shape of Figs. 2 and 4. Fig. 3 (5 to 10 majors at work) "
              "is not reproduced by any reading (0.26). Built, measured and removed; see "
              "REGISTRY_ISSUES 20.E.1.",
}
