"""Specs of two models in which what happens at a node depends on its place in
the network: the metapopulation reaction-diffusion process (PM-159, engine E4)
and lateral inhibition by Delta-Notch signalling (PM-311, engine E4); and the
reason why a third model of the same work package, airport delay propagation
(PM-215), is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, ReactionDiffusionRule, SourceRef

_RD = "tests/verification/test_batch11_metapopulation.py::"
_LI = "tests/verification/test_e4_lateral_inhibition.py::"
_EQ5 = "Eq. (5): 'a = 0.01, b = 100, v = 1, k = h = 2'"
_RATES = ("The source gives only the ratio µ/β = 2 (caption of Fig. 2) and never the two "
          "probabilities themselves. ")

METAPOPULATION = ModelSpec(
    id="PM-159", name="Metapopulation reaction–diffusion", engine="E4",
    summary="Particles of two kinds, A and B, sit on the nodes of a network, any number to a node. "
            "Inside a node a B turns back into an A by itself, and an A that meets a B becomes a B; "
            "then particles hop to neighbouring nodes. Read as an epidemic, nodes are towns, "
            "particles are people, B is infected and hopping is travel. Whether B survives depends "
            "on how many particles there are, and on a network with hubs it survives at much lower "
            "numbers when the A particles travel too.",
    rule=ReactionDiffusionRule(states=("A", "B"), decay="mu", contact="beta", density="density",
                               active_share="active_share", reaction="reaction",
                               passive_moves="a_moves"),
    params=(
        ParamSpec(name="mu", symbol="µ", source_symbol="µτ",
                  meaning="probability per time step that a B particle turns into an A particle "
                          "(B → A)", lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason=_RATES + "With µ = 0.5 and β = 0.25 the simulation reproduces the "
                                 "heights of the curves of Figs. 2 and 3 (see the notes); with "
                                 "µ = 0.1 or µ = 1 at the same ratio it does not"),
        ParamSpec(name="beta", symbol="β", source_symbol="βτ",
                  meaning="probability per time step that an A particle reacts with one given B "
                          "particle of its node (A + B → 2B). In a type II reaction it is divided "
                          "by the number of particles in the node", lower=0.0, upper=1.0,
                  default=0.25, default_origin="chosen",
                  default_reason=_RATES + "β = µ/2 with the chosen µ = 0.5"),
        ParamSpec(name="density", symbol="ρ", meaning="particles per node, of both kinds together: "
                  "the run holds ρ times the number of nodes, rounded", unit="particles per node",
                  lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="Fig. 2 shows ρ from 0 to 4; 3 is inside that range and above the "
                                 "threshold µ/β = 2, so that the default run stays active with "
                                 "either setting of a_moves (Fig. 3, for type II, uses ρ = 20)"),
        ParamSpec(name="active_share", symbol="ρB(0)/ρ", meaning="share of the particles that are B "
                  "at the start (rounded to whole particles)", lower=0.0, upper=1.0, default=0.5,
                  default_origin="chosen",
                  default_reason="Methods: 'The results are independent of the particular initial "
                                 "ratio ρA(0)/ρB(0), apart from very early time transients'; the "
                                 "source does not state the ratio it used"),
        ParamSpec(name="reaction", symbol="", kind="choice", choices=("type-I", "type-II"),
                  meaning="how A + B → 2B works inside a node holding b particles B. 'type-I': an "
                          "A particle can react with each of them, and becomes B with probability "
                          "1 − (1 − β)^b. 'type-II': every particle has a limited number of "
                          "contacts, and an A becomes B with probability 1 − (1 − β/ρ_i)^b, ρ_i "
                          "being the number of particles in the node",
                  default="type-I", default_origin="chosen",
                  default_reason="the source treats both; type I comes first and is the one whose "
                                 "threshold depends on the network"),
        ParamSpec(name="a_moves", symbol="D_A", kind="choice", choices=("yes", "no"),
                  meaning="whether A particles hop to a neighbouring node at every step as B "
                          "particles do ('yes', the source's D_A = 1) or stay where they are "
                          "('no', D_A = 0)",
                  default="yes", default_origin="chosen",
                  default_reason="the source treats both; D_A = 1 is the case 'used in epidemic "
                                 "models which consider all individuals diffusing with the same "
                                 "rate' and the one in which the network changes the threshold"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys560",
        implemented_from="Colizza, Pastor-Satorras, Vespignani, 'Reaction-diffusion processes and "
                         "metapopulation models in heterogeneous networks', Nature Physics 3, 276 "
                         "(2007); read as the authors' arXiv version cond-mat/0703129v1 (5 March "
                         "2007, same paper)",
        url="https://arxiv.org/abs/cond-mat/0703129", read="full",
        locations="'Reaction-diffusion processes in complex networks': the reactions (1)-(2), unit "
                  "diffusion of B, D_A = 1 or 0, type I and type II reactions, the mean-field "
                  "thresholds ρc = µ/β and β/µ = 1; Eqs. (3)-(6): densities per degree class and "
                  "the threshold ρc = (<k>²/<k²>) µ/β for diffusing A; Materials and Methods, "
                  "'Monte-Carlo simulations': the update rule (reaction in all nodes with "
                  "probabilities µτ and 1 − (1 − βτ)^b or 1 − (1 − βτ/ρ_i)^b, then diffusion) and "
                  "the initial condition; Figs. 2 and 3 with captions",
        notes="Read as the arXiv v1 preprint, not the journal text: all 22 pages (text, Methods, "
              "references, captions, figures). The online supplementary information, which holds "
              "the solution of the stationary equations, is not part of the preprint and was not "
              "read; nothing implemented depends on it. The simulation rule is stated in full in "
              "the Methods and is implemented as written, with every particle followed "
              "individually. Not stated in the source, and what is done here: (1) the values of "
              "µτ and βτ (only µ/β = 2): see the defaults; (2) the initial ratio of B to A: a "
              "parameter; (3) the length of the runs and how the stationary density is measured: "
              "a run reports the average share of B over its second half; (4) a particle on a "
              "node without links stays there (the source's networks have none). The source's "
              "networks are uncorrelated scale-free networks from the configuration model with "
              "degrees below sqrt(V); the model here runs on any undirected network without link "
              "weights. Measured on a Barabási-Albert network (10 000 nodes, 2 links per new "
              "node, <k>²/<k²> = 0.414) with µ = 0.5, β = 0.25, runs of 1500 steps: type I with "
              "A at rest gives a share of B of 0 at ρ = 2.2, 0.23 at ρ = 3 and 0.37 at ρ = 4 "
              "(read from Fig. 2: about 0.22 and 0.37); with A moving the share is 0 at ρ = 0.6 "
              "and 0.10 at ρ = 1.0, the mean-field threshold of Eq. (6) being 0.83. Type II at "
              "ρ = 20 gives 0, 0.07, 0.22 and 0.35 at β/µ = 1.0, 1.2, 1.5 and 1.9 with A at rest "
              "(Fig. 3: about 0, 0.07, 0.23 and 0.35). The source's statement that the type II "
              "threshold β/µ = 1 does not depend on the density is a mean-field one: on 2000 "
              "nodes the simulated threshold lies below β/µ = 1.1 at ρ = 80, near 1.1 at "
              "ρ = 20 and between 1.2 and 1.5 at ρ = 5. With µ = 0.1 the type I share at ρ = 4 is "
              "0.47 and with µ = 1 it is 0.31, so the figure heights do depend on µ; the "
              "thresholds do not. The simulated thresholds lie somewhat off the mean-field "
              "values in the source's own Fig. 2 as well (A at rest: activity starts a little "
              "above ρ = 2; A moving, V = 10⁴: first activity near ρ = 0.5 against 0.64 from "
              "Eq. 6). The registry files this stochastic particle model under the differential-"
              "equation engine E4; the source's rate equations (7)-(10) are a mean-field "
              "description and are used here only for the threshold hints. The registry lists "
              "temporal and multilayer networks as well; the source has static networks only. "
              "The data-driven model of 500 US urban areas in the source's Fig. 4 needs air "
              "travel and census data and is not implemented.",
    ),
    analytic=("metapopulation_critical_density", "metapopulation_mean_field_active_share"),
    verification=(
        _RD + "test_three_particles_on_four_nodes_follow_the_exact_markov_chain[type-I-yes]",
        _RD + "test_three_particles_on_four_nodes_follow_the_exact_markov_chain[type-I-no]",
        _RD + "test_three_particles_on_four_nodes_follow_the_exact_markov_chain[type-II-yes]",
        _RD + "test_three_particles_on_four_nodes_follow_the_exact_markov_chain[type-II-no]",
        _RD + "test_particles_are_conserved_and_settle_in_proportion_to_degree",
        _RD + "test_step_function_keeps_every_particle",
        _RD + "test_type_one_thresholds_of_the_source",
        _RD + "test_type_two_threshold_of_the_source",
        _RD + "test_density_per_degree_class_as_in_figure_2",
        _RD + "test_active_shares_read_from_figures_2_and_3",
    ),
    notes="Time is in steps. A run ends when no B particle is left ('absorbed'); otherwise at the "
          "step limit (1000 steps unless another is given). The share of B averaged over the "
          "second half of the run is the scalar late_mean_active_share. At most 20 million "
          "particles.",
)

LATERAL_INHIBITION = ModelSpec(
    id="PM-311", name="Lateral inhibition (Delta-Notch)", engine="E4",
    summary="Every node is a cell with two levels: Notch activity (how much inhibition it "
            "receives) and Delta activity (how much it delivers). Delta in the neighbours raises "
            "a cell's Notch, and Notch lowers the cell's own Delta. If this feedback is strong "
            "enough, cells that start almost alike drift apart into a fine pattern: cells with "
            "low Notch and high Delta, each surrounded by cells with high Notch and low Delta.",
    rule=OdeRule(system="lateral-inhibition", variables=("notch", "delta")),
    params=(
        ParamSpec(name="a", symbol="a", meaning="half-saturation constant of Notch production, "
                  "f(x) = x^k / (a + x^k): the smaller, the less neighbouring Delta is needed",
                  lower=0.0, default=0.01, default_origin="source", default_reason=_EQ5),
        ParamSpec(name="b", symbol="b", meaning="strength with which Notch activity suppresses "
                  "Delta production, g(x) = 1 / (1 + b x^h)", lower=0.0, default=100.0,
                  default_origin="source", default_reason=_EQ5),
        ParamSpec(name="v", symbol="v", source_symbol="v = ρ/µ",
                  meaning="decay rate of Delta activity divided by the decay rate of Notch "
                          "activity; time is counted in lifetimes of Notch activity", lower=0.0,
                  default=1.0, default_origin="source", default_reason=_EQ5),
        ParamSpec(name="k", symbol="k", meaning="exponent of Notch production f", lower=1.0,
                  default=2.0, default_origin="source", default_reason=_EQ5 + "; the source "
                  "requires k ≥ 1"),
        ParamSpec(name="h", symbol="h", meaning="exponent of Delta production g", lower=1.0,
                  default=2.0, default_origin="source", default_reason=_EQ5 + "; the source "
                  "requires h ≥ 1"),
        ParamSpec(name="contacts", symbol="r", meaning="number of contacts per cell, by which the "
                  "summed Delta of the neighbours is divided. 0: each cell's own number of "
                  "neighbours (the mean over its neighbours). A whole number r: the same for "
                  "every cell; a cell with fewer than r neighbours then borders on cells without "
                  "Delta, the source's zero boundary condition (r = 2 for a line of cells, 6 for "
                  "an array of hexagonal cells)", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="the source defines the mean over 'the immediate neighbours of "
                                 "cell P' and uses two boundary conditions, periodic and zero "
                                 "Delta outside; 0 is the plain mean and the periodic case, and "
                                 "works on any network"),
        ParamSpec(name="start_low", symbol="", meaning="lower end of the range from which the "
                  "initial Notch and Delta levels of every cell are drawn (uniformly, "
                  "independently), when no initial values are given", lower=0.0, default=0.95,
                  default_origin="source",
                  default_reason="caption of Fig. 6: 'n(0) and d(0) have arbitrary values between "
                                 "0.95 and 1.0'"),
        ParamSpec(name="start_high", symbol="", meaning="upper end of that range", lower=0.0,
                  default=1.0, default_origin="source",
                  default_reason="caption of Fig. 6: 'n(0) and d(0) have arbitrary values between "
                                 "0.95 and 1.0'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1006/jtbi.1996.0233",
        implemented_from="Collier, Monk, Maini, Lewis, 'Pattern formation by lateral inhibition "
                         "with feedback: a mathematical model of Delta-Notch intercellular "
                         "signalling', J. theor. Biol. 183, 429-446 (1996); the journal's pages as "
                         "deposited in the Oxford University Research Archive",
        url="https://ora.ox.ac.uk/objects/uuid:d18e2570-90fd-47d5-94ad-3a4df1c0fe4c", read="full",
        locations="Section 2: assumptions (1)-(5), Eq. (1), the mean over neighbours, the "
                  "dimensionless form Eq. (2); Section 3: the instability condition Eq. (3), the "
                  "functions f and g Eq. (4), the parameter values Eq. (5), boundary and initial "
                  "conditions, the results for a line of cells and for hexagonal arrays, Figs. "
                  "3-6 with captions; Appendix A: steady states of the two-cell system; "
                  "Appendix B: growth rates of perturbations on a line and on a hexagonal array, "
                  "Eq. (B.5)",
        notes="Read in full: all 18 journal pages, appendices included. The model is the source's "
              "Eq. (2) with the functions of Eq. (4), integrated with an adaptive Runge-Kutta "
              "method of order 8 (the source used Runge-Kutta-Merson). The source has lines and "
              "hexagonal arrays of cells; here the cells are the nodes of any undirected network "
              "without link weights, and the mean over a cell's neighbours is as the source "
              "defines it. The source ties a cell's fate to its level of Notch activity ('low "
              "levels lead to adoption of the primary fate') without a number; the counts of "
              "low-Notch cells reported here take the level of the homogeneous steady state as "
              "the dividing line, which is this library's choice (the two levels of a pattern lie "
              "on either side of it, Appendix A). No misprint was found: the growth rates of "
              "Appendix B on a line and on a hexagonal array are reproduced to four digits. "
              "Measured with the values of Eq. (5): the homogeneous state is n* = 0.3538, "
              "d* = 0.0740 with f'g' = −2.39; two cells in contact end at Notch 0.0101 and "
              "0.9899; the two cells of Fig. 3 end at 0.0029 and 0.9615 with cell 1 low, as "
              "the source says; ten lines of 70 cells from random starts never had two "
              "adjacent low-Notch cells; a 6 × 6 hexagonal array with periodic boundaries gave "
              "the period-three pattern (12 low-Notch cells) from each of five random starts. "
              "A 7 × 7 periodic array, where the source reports that pattern with defects "
              "(Fig. 6b), had not settled by time 100 here and is not tested. The hints give the "
              "instability condition for the network at hand from the smallest eigenvalue of the "
              "neighbour-averaging matrix, which is the source's Appendix B applied to a general "
              "network (own derivation; it reduces to Eq. 3 on a ring and to |f'g'| > 2 on a "
              "hexagonal array). The registry's key parameters 'feedback strength, activation "
              "thresholds' are not parameters of the source: the feedback strength is the "
              "product f'(d*) g'(n*), which follows from a, b, k and h.",
    ),
    analytic=("lateral_inhibition_homogeneous_state", "lateral_inhibition_feedback",
              "lateral_inhibition_growth_rate", "lateral_inhibition_two_cell_states",
              "lateral_inhibition_network_mode"),
    verification=(
        _LI + "test_right_hand_side_is_equation_2_on_a_small_network",
        _LI + "test_two_cells_settle_on_the_steady_states_of_appendix_a",
        _LI + "test_growth_rate_on_a_ring_is_the_eigenvalue_of_appendix_b[1.0]",
        _LI + "test_growth_rate_on_a_ring_is_the_eigenvalue_of_appendix_b[0.3]",
        _LI + "test_growth_rate_on_a_ring_is_the_eigenvalue_of_appendix_b[4.0]",
        _LI + "test_growth_rate_on_a_hexagonal_array_is_the_eigenvalue_of_appendix_b",
        _LI + "test_homogeneous_state_is_stable_below_the_feedback_threshold",
        _LI + "test_two_cells_with_zero_boundary_as_in_figure_3",
        _LI + "test_line_of_70_cells_has_no_adjacent_low_notch_cells",
        _LI + "test_hexagonal_array_forms_the_period_three_pattern",
    ),
    notes="Needs an end time; time is in mean lifetimes of Notch activity, and with the default "
          "values a pattern has formed by time 30 to 60. The equations are deterministic: "
          "realisations differ only in the initial levels. Explicit initial values are the Notch "
          "level of every cell followed by the Delta level of every cell. Cells that start "
          "exactly alike stay alike, whatever the feedback.",
)

SPATIAL_SPECS = (METAPOPULATION, LATERAL_INHIBITION)

#: PM-215, read and not implemented
BLOCKED_SPATIAL: dict[str, str] = {
    "PM-215": "Airport delay propagation: the registry's source (Fleurquin, Ramasco, Eguiluz, "
              "'Systemic delay propagation in the US airport network', Sci. Rep. 3, 1159 (2013)) "
              "was read in full from the publisher's open-access PDF, with its Supplementary "
              "Information. The model is a replay of one day of real operations: its inputs are "
              "the schedule of every flight of a day in 2010 (aircraft tail number, airline, "
              "airports, scheduled and actual times; 6.45 million flights from the US Bureau of "
              "Transportation Statistics), the share of connecting passengers of each of 305 "
              "airports (from two further data sets of the same office) and the primary delays "
              "of the day. None of these data come with the paper, and the model defines nothing "
              "apart from them: without a schedule there are no aircraft rotations, no "
              "connections and no airport capacities (the capacity is the scheduled arrival rate "
              "itself). The library has no substrate for a timetable either. In addition the "
              "Supplementary Information (Sec. 2.3.3 and the flowchart of Sec. 2.5) leaves the "
              "airport queue open: how an hourly capacity, the scheduled arrivals of that hour "
              "times β, decides which aircraft in a first-in-first-served queue may start their "
              "30 minutes of service, what happens in an hour with no scheduled arrival, and "
              "how the 'initial delay' of a rotation is taken from the data. Every published "
              "result (the size of the largest cluster of congested airports hour by hour on "
              "named days of 2010, the fitted α per day) can only be checked with the 2010 data. "
              "Inventing a schedule would be inventing data. Nothing was implemented; see "
              "REGISTRY_ISSUES 14.F.1.",
}
