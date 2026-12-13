"""Specifications of greedy navigation in a small world (PM-158, engine E10),
headway control against bus bunching (PM-279, engine E4) and diffusion with a
source and a leak, the 'insulated heat diffusion' of the registry (PM-147,
engine E3).  They are added to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    GreedyNavigationRule,
    HeadwayControlRule,
    ModelSpec,
    ParamSpec,
    PumpedDiffusionRule,
    SourceRef,
)

_TN = "tests/verification/test_batch16_greedy_navigation.py::"
_TH = "tests/verification/test_batch16_headway_control.py::"
_TD = "tests/verification/test_batch16_pumped_diffusion.py::"

GREEDY_NAVIGATION = ModelSpec(
    id="PM-158", name="Greedy navigation", engine="E10",
    summary="A message has to reach a target on a square lattice in which every node also knows "
            "one far-away node, picked with a probability that falls with distance as a power "
            "law. Each holder passes the message to the acquaintance closest to the target. "
            "Delivery is fast only when the power is 2: then the far contacts are spread evenly "
            "over all length scales.",
    rule=GreedyNavigationRule(exponent="alpha", contacts="q"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="clustering exponent: a node's long-range contact is a node at lattice "
                          "distance r with probability proportional to r^-α (0: any node, equally "
                          "likely; large: almost always a nearby node)",
                  lower=0.0, default=2.0, default_origin="source",
                  default_reason="main text: 'When α = 2, so that long-range connections follow an "
                                 "inverse-square distribution, there is a decentralized algorithm "
                                 "that achieves a very rapid delivery time'; the only exponent at "
                                 "which the delivery time is bounded by a power of log N"),
        ParamSpec(name="q", symbol="q", source_symbol="q",
                  meaning="number of long-range contacts of every node (a whole number; 0: the "
                          "lattice alone)",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="caption of Fig. 1a: each node has 'a long-range connection to a "
                                 "randomly chosen node'; the simulation of Fig. 1c uses 'random "
                                 "long-range connections as in a'. The general model has q ≥ 1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/35022643",
        implemented_from="Kleinberg, 'Navigation in a small world', Nature 406, 845 (24 August "
                         "2000); read as the published one-page article in the copy on the "
                         "author's Cornell page",
        url="https://www.cs.cornell.edu/home/kleinber/nat00.pdf", read="full",
        locations="main text: the network model, the decentralised algorithm and the greedy "
                  "heuristic, the delivery time T, the results for α = 2 and α ≠ 2; Fig. 1a (the "
                  "model: n × n lattice, short-range connections to the nearest neighbours, a "
                  "long-range connection with probability proportional to r^-α, r the lattice "
                  "('Manhattan') distance; more generally p and q); Fig. 1b (the lower bound "
                  "exponents (2 − α)/3 and (α − 2)/(α − 1)); Fig. 1c (simulation on a 20,000 × "
                  "20,000 toroidal lattice, each point the average of 1,000 runs)",
        notes="Read in full (one page; the figure was read from the page image). Implemented: the "
              "model of Fig. 1a with short-range connections to the nearest neighbours (p = 1) "
              "and q long-range contacts per node, on a lattice with or without wrap-around, "
              "which need not be square. Not implemented: short-range connections to all nodes "
              "within p > 1 lattice steps, and lattices of other dimensions (the source mentions "
              "both as generalisations). The long-range contacts are directed, as in the source: "
              "a node can use its own contacts, not those that point to it. The source does not "
              "say which connection is taken when several lead equally close to the target; here "
              "one of them is picked uniformly (our choice). Since the distance to the target "
              "falls at every step, no node holds the message twice, and a node's contacts are "
              "drawn when the message reaches it; this is the same in distribution as drawing "
              "all contacts first. Fig. 1c is reproduced in shape (the delivery time is smallest "
              "at α ≈ 1.8 to 1.9 on that lattice, as in the figure, with the same value there) "
              "but not point by point: see REGISTRY_ISSUES 19.F.1.",
    ),
    analytic=("greedy_lower_bound_exponent", "greedy_delivery_time_exact"),
    verification=(
        _TN + "test_without_contacts_the_message_takes_the_lattice_distance[True]",
        _TN + "test_without_contacts_the_message_takes_the_lattice_distance[False]",
        _TN + "test_contacts_follow_the_inverse_power_of_distance[shape0-True-0.0]",
        _TN + "test_contacts_follow_the_inverse_power_of_distance[shape1-True-2.0]",
        _TN + "test_contacts_follow_the_inverse_power_of_distance[shape2-False-1.0]",
        _TN + "test_contacts_follow_the_inverse_power_of_distance[shape3-False-3.5]",
        _TN + "test_expected_delivery_time_matches_the_exact_value[shape0-True-1.0-1]",
        _TN + "test_expected_delivery_time_matches_the_exact_value[shape1-False-0.0-1]",
        _TN + "test_expected_delivery_time_matches_the_exact_value[shape2-True-2.0-2]",
        _TN + "test_expected_delivery_time_matches_the_exact_value[shape3-False-2.0-1]",
        _TN + "test_random_pairs_match_the_exact_mean_delivery_time",
        _TN + "test_one_run_is_a_greedy_path",
        _TN + "test_delivery_is_fastest_near_exponent_two_as_in_figure_1c",
        _TN + "test_growth_with_lattice_size_respects_the_bounds_of_figure_1b",
    ),
    notes="Build the network with the lattice generator (two sides; 'periodic' gives the toroidal "
          "lattice of the source's simulation). The lattice links are the short-range connections; "
          "the long-range contacts are not part of the stored network: they are drawn during the "
          "run and reported per node ('first_contact') for the nodes that held the message. Start: "
          "'random' draws a source and a different target uniformly; with chosen nodes, give two: "
          "the source and the target. Time counts forwarding steps; the run ends when the message "
          "is delivered, after at most as many steps as the lattice distance between the two.",
)

BUS_BUNCHING = ModelSpec(
    id="PM-279", name="Bus bunching", engine="E4",
    summary="Buses of one line run behind each other. A bus that falls behind finds more "
            "passengers waiting, loses more time and falls further behind, while the bus after it "
            "catches up: buses end up in bunches. Holding each bus at control points for a time "
            "that depends on its distance to the bus ahead reverses this and keeps the headways "
            "even.",
    rule=HeadwayControlRule(buses="buses", control="control", gain="alpha", attraction="beta",
                            noise="sigma", headway="headway"),
    params=(
        ParamSpec(name="buses", symbol="N", kind="scalar",
                  meaning="number of bus runs that follow the first run, which keeps its schedule",
                  lower=1.0, default=100.0, default_origin="chosen",
                  default_reason="the source simulates 'several thousand consecutive bus runs' "
                                 "(Sec. 3.1) without giving the number; 100 runs keep a single "
                                 "run quick, and the headway of a run depends only on the few "
                                 "runs just ahead of it (equilibrium is reached within 30 "
                                 "segments of the boundary, Table II)"),
        ParamSpec(name="control", symbol="", kind="choice", choices=("headway", "none"),
                  meaning="'headway': buses are held at every control point for a time that "
                          "shrinks when the bus ahead is far and grows when it is close (the "
                          "source's proposal); 'none': uncontrolled motion",
                  default="headway", default_origin="source",
                  default_reason="Sec. 2.2, 'The Proposed Strategy and its Dynamic Equations' "
                                 "(Eqs. 6 to 8); 'none' is the uncontrolled motion of Sec. 2.1.1 "
                                 "(Eq. 5)"),
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="sensitivity of the control: the share of a deviation in headway that "
                          "is corrected per segment (used with control 'headway')",
                  lower=0.0, upper=1.0, default=0.2, default_origin="source",
                  default_reason="Sec. 4.1 (the worked example): 'For α = 0.2 we find σh ≈ 36 s "
                                 "and d ≈ 25 s'; the source requires 0 < α < 1 (Eq. 6)"),
        ParamSpec(name="beta", symbol="β", source_symbol="β_s",
                  meaning="attraction parameter: extra travel time over a segment per unit of "
                          "extra headway, that is the number of passengers arriving in the "
                          "segment during the time one boarding takes",
                  lower=0.0, default=0.03, default_origin="source",
                  default_reason="Sec. 4.1: 'On each of these segments the attraction parameter is "
                                 "β = 0.03'; Sec. 2.1.1 gives the range 0.01 to 1 and about 0.1 "
                                 "in the rush hour for one-stop segments of a San Francisco line"),
        ParamSpec(name="sigma", symbol="σ", source_symbol="σ_s", unit="min",
                  meaning="standard deviation of the random part of the travel time over one "
                          "segment",
                  lower=0.0, default=0.25, default_origin="source",
                  default_reason="Sec. 4.1: the uncontrolled travel time of a segment has 'a "
                                 "standard deviation, σ = 0.25 min'"),
        ParamSpec(name="headway", symbol="H", source_symbol="H", unit="min",
                  meaning="scheduled headway: the time between consecutive buses",
                  lower=0.0, default=5.0, default_origin="source",
                  default_reason="Sec. 4.1: 'frequent service with H = 5 min'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.trb.2009.04.002",
        implemented_from="Daganzo, 'A headway-based approach to eliminate bus bunching: "
                         "Systematic analysis and comparisons', Transportation Research Part B "
                         "43(10), 913-921 (2009); read as the author's working paper of 12 August "
                         "2008, 'How to Improve Bus Service', UCB-ITS-VWP-2008-6 (14 pages), the "
                         "earlier version of the article under its first title, from the "
                         "University of California eScholarship repository",
        url="https://escholarship.org/uc/item/6m707144", read="full",
        locations="Sec. 2.1: the schedule (Eq. 1); Sec. 2.1.1: uncontrolled motion (Eqs. 2 to 5), "
                  "the attraction parameter β and Table I; Sec. 2.1.2: schedule control; Sec. 2.2: "
                  "the holding time (Eq. 6), the law of motion (Eq. 7), the deviations (Eq. 8), "
                  "the kernel form (Eqs. 9 and 10); Sec. 3.1: Eqs. 11 to 13, Proposition 1, "
                  "Result 1 (Eq. 14); Sec. 3.2: Eqs. 15 and 16, Proposition 2, Result 2 "
                  "(Eqs. 17), Table II; Sec. 4.1: the worked example and Table III",
        notes="The published article could not be fetched (no open copy; the publisher's page is "
              "closed). The working paper was read in full, equations from the page images. That "
              "it is the same paper is inferred, not seen: same author, eight months earlier, an "
              "abstract that opens with the same sentences, and a later working paper by the "
              "same author (Daganzo and Pilachowski, UCB-ITS-VWP-2009-12) cites the article for "
              "exactly what the working paper contains (holding at discrete control points, "
              "'Proposition 2' on the headway variance, 19 s/km of added time against 60 s/km "
              "for schedule control). The article is longer (its title adds 'systematic analysis "
              "and comparisons' and it has ten references against one), so it may contain "
              "material not seen here; see REGISTRY_ISSUES 19.F.2. Implemented: the deviations "
              "from the schedule under headway control with the two-term ('Bernoulli') kernel "
              "(Eq. 8) and without control (Eq. 5 written for the deviations). Not implemented: "
              "kernels that look at several buses ahead (Eq. 10; the exact variances for them "
              "are in unde.analytic), schedules and parameters that vary along the line or "
              "between runs (Sec. 2.3), and schedule-based control (Sec. 2.1.2). The source "
              "defines no network: the buses form a line, each watching the one ahead; the "
              "registry's 'static graph' is not used. The source gives the noise a mean of 0 and "
              "a variance but no distribution; a normal distribution is used (our choice; the "
              "variances of Eqs. 13 and 16 hold for any). The source's equations hold 'as long "
              "as the headways are not allowed to deviate much from H'; a run is ended when a "
              "headway reaches 0 (our choice). The slack d of Eq. 6 shifts all arrival times "
              "equally and does not enter the deviations; the run reports how much slack would "
              "have kept every holding time at 0 or more. The printed numbers of Tables I and II "
              "and of Eq. 17 agree with the exact series to within the few per cent expected of "
              "two printed digits and simulations of unstated length; details in REGISTRY_ISSUES "
              "19.F.2. The registry lists the parameters as passenger arrival rate, boarding "
              "time and target headway; in the source the first two enter only through their "
              "product β.",
    ),
    analytic=("headway_kernel", "headway_deviation_variance", "headway_variance",
              "headway_variance_limit", "schedule_deviation_amplification", "headway_sd_fit",
              "headway_recommended_slack"),
    verification=(
        _TH + "test_two_segments_by_hand",
        _TH + "test_table_1_amplification_without_control",
        _TH + "test_variances_of_the_engine_match_equations_13_and_16[headway]",
        _TH + "test_variances_of_the_engine_match_equations_13_and_16[none]",
        _TH + "test_result_1_square_root_growth_of_the_schedule_deviations",
        _TH + "test_headway_variance_stays_bounded_proposition_2_and_result_2",
        _TH + "test_table_2_headway_variances",
        _TH + "test_worked_example_of_section_4_1",
        _TH + "test_without_control_buses_bunch_and_with_control_they_do_not",
    ),
    notes="The model has no network. Time counts control points (segments travelled); all runs "
          "are shown at the same control point, not at the same clock time. Times are in the "
          "unit of σ and H (minutes with the defaults). Every run starts on schedule. With "
          "control 'headway' a run has no natural end and stops at the step limit (150 control "
          "points unless another limit is given, the length of the source's simulation); it ends "
          "earlier ('absorbed') only if two buses bunch. Node values have one entry per bus run, "
          "the first run first.",
)

INSULATED_HEAT_DIFFUSION = ModelSpec(
    id="PM-147", name="Insulated heat diffusion", engine="E3",
    summary="Fluid is pumped into one node at a constant rate, spreads along the links and "
            "drains away from every node at a rate proportional to the amount there. The amounts "
            "settle; how much ends up at another node measures the influence of the source on "
            "it. Nodes are influenced strongly if they are close to the source and few "
            "paths lead elsewhere.",
    rule=PumpedDiffusionRule(leak="gamma"),
    params=(
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ",
                  meaning="leak: the first-order rate at which fluid is lost from every node",
                  lower=0.0, default=8.0, default_origin="source",
                  default_reason="Sec. 3: 'The results presented below are obtained by fixing the "
                                 "parameter γ = 8, which is approximately the average degree of a "
                                 "node in HPRD'; 'Similar results were obtained with γ = 1 or "
                                 "γ = 30'. The value is tied to that network: for another network "
                                 "the same reasoning suggests its mean degree"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1089/cmb.2010.0265",
        implemented_from="Vandin, Upfal, Raphael, 'Algorithms for Detecting Significantly Mutated "
                         "Pathways in Cancer', Journal of Computational Biology 18(3), 507-522 "
                         "(2011); read as the published article in the copy on the first "
                         "author's University of Padua page",
        url="https://www.dei.unipd.it/~vandinfa/papers/VandinUR_JCB2011.pdf", read="sections",
        locations="Sec. 2.2 'Influence graph': the diffusion process (fluid pumped into the source "
                  "at a constant rate, lost from each node at the first-order rate γ), "
                  "L_γ = L + γI, df/dt = −L_γ f + b_s u(t), the equilibrium f = L_γ^-1 b_s, the "
                  "influence i(g_j, g_k) and footnote 1 (L = −A + D); Fig. 1 (chain against "
                  "star); Sec. 3: the network (HPRD, 18796 nodes, 37107 links), γ = 8 and the "
                  "direct inverse (footnote 2)",
        notes="Read: the abstract, Secs. 1, 2.1 to 2.5 and the opening of Sec. 3 in full; the "
              "results on the cancer data (Secs. 3.1 to 3.3), the discussion and the appendix "
              "(proofs) were skimmed. Implemented: the diffusion process of Sec. 2.2 and its "
              "equilibrium, for one source. Not implemented: what the source builds on top of "
              "it, which is statistics on mutation data and not a process on the network: the "
              "influence graph restricted to tested genes, the combinatorial model (Sec. 2.3), "
              "the enhanced influence model (Sec. 2.4) and the two-stage test (Sec. 2.5). The "
              "source takes the diffusion process from Qi et al. (2008), which was not read; "
              "the equations used here are those printed in the source itself. The source "
              "states no stopping rule and no way of following the process in time (it computes "
              "the equilibrium directly); here the time course is exact (matrix exponential) "
              "and a run ends when every amount is within 1e-12 of its steady value, relative "
              "to the largest (our choice). The source's network is undirected and unweighted; "
              "link weights are accepted and enter L as the source's discussion proposes "
              "('adding weights, or reliabilities, on the edges'). The source says that 'in "
              "general the influence is not symmetric'; with the L it defines, on an undirected "
              "network, (L + γI)^-1 is symmetric, so the influence is: REGISTRY_ISSUES 19.F.3. "
              "The source's own numbers come from its network and mutation data, which are not "
              "part of this package: no published number could be compared. The registry's name "
              "'insulated heat diffusion' is not the source's, which speaks of a diffusion "
              "process with fluid lost at every node.",
    ),
    analytic=("pumped_diffusion_influence", "pumped_diffusion_amounts", "pumped_diffusion_total",
              "pumped_diffusion_complete_graph", "pumped_diffusion_star"),
    verification=(
        _TD + "test_two_nodes_by_hand",
        _TD + "test_steady_state_is_the_inverse_of_the_leaky_laplacian",
        _TD + "test_time_course_matches_the_eigenvector_solution",
        _TD + "test_time_course_matches_a_numerical_integration_of_the_equation",
        _TD + "test_complete_graph_closed_form",
        _TD + "test_total_amount_is_the_same_on_every_network",
        _TD + "test_influence_is_larger_along_a_chain_than_through_a_hub",
        _TD + "test_influence_matrix_is_symmetric_on_an_undirected_network",
        _TD + "test_large_networks_use_sparse_methods_with_the_same_result",
        _TD + "test_weights_and_refusals",
    ),
    notes="The source node is the initial condition: one node, chosen or drawn uniformly. All "
          "nodes start empty. Time is continuous; one step of the display covers the time "
          "1/(4γ), and the amounts shown are exact at those times. A run ends by itself when the "
          "steady state is reached (after a time of about 28/γ); no time limit is needed. The "
          "node value 'steady_state' is the influence of the source on every node.",
)

NAVIGATION_SPECS = (GREEDY_NAVIGATION, BUS_BUNCHING, INSULATED_HEAT_DIFFUSION)
