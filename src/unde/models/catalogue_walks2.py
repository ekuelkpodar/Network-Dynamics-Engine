"""Specifications of three walk models: extreme events of random walkers
(PM-204, engine E3), fractional diffusion (PM-033, engine E3) and the
self-avoiding walk (PM-168, engine E1).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    LinearRule,
    ModelSpec,
    ParamSpec,
    SelfAvoidingWalkRule,
    SourceRef,
    WalkerLoadRule,
)

_TX = "tests/verification/test_e3_walker_extremes.py::"
_TF = "tests/verification/test_e3_fractional.py::"
_TS = "tests/verification/test_e1_self_avoiding.py::"

EXTREME_WALKERS = ModelSpec(
    id="PM-204", name="Extreme events of random walkers", engine="E3",
    summary="Many independent walkers hop between neighbouring nodes. A node has an extreme event "
            "when it holds far more walkers than it usually does; nodes with few links have them "
            "more often than hubs.",
    rule=WalkerLoadRule(states=("ordinary load", "extreme load"), walkers_per_link="walkers_per_link",
                        threshold="threshold", start="start"),
    params=(
        ParamSpec(name="walkers_per_link", symbol="W/E", source_symbol="W",
                  meaning="number of walkers W divided by the number of links E (W is rounded to a "
                          "whole number)",
                  lower=0.0, default=2.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'W = 2E walkers' (N = 5000 nodes, E = 19815)"),
        ParamSpec(name="threshold", symbol="m", source_symbol="m",
                  meaning="a node has an extreme event when its load exceeds its own mean by more "
                          "than m standard deviations: q = <f> + m σ",
                  default=4.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'The threshold for EE is q = <f> + 4σ'"),
        ParamSpec(name="start", symbol="start", kind="choice", choices=("stationary", "uniform"),
                  meaning="where the walkers start: 'stationary' draws each walker's node with "
                          "probability K / 2E (the long-run distribution), 'uniform' with equal "
                          "probability for every node",
                  default="stationary", default_origin="chosen",
                  default_reason="the source says only that each realisation has 'a new set of "
                                 "randomly chosen initial conditions'; its formulas are for the "
                                 "stationary state, which this start gives from step 0 on, so no "
                                 "steps have to be thrown away"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.106.188701",
        implemented_from="Kishore, Santhanam, Amritkar, 'Extreme events on complex networks', "
                         "Phys. Rev. Lett. 106, 188701 (2011); read as the authors' arXiv version "
                         "arXiv:1102.1789v1 (9 February 2011, same paper)",
        url="https://arxiv.org/abs/1102.1789", read="full",
        locations="model: W non-interacting walkers, transition probability A_ij / K_i, Eqs. (1)-(2) "
                  "(stationary probability K / 2E); Eq. (3) binomial load, Eq. (4) mean and "
                  "variance; definition of the threshold q = <f> + m σ; Eqs. (8)-(9) probability of "
                  "an extreme event F(K); text below Eq. (10): recurrence times, <τ> = 1 / F(K); "
                  "Fig. 1 caption (N = 5000, E = 19815, W = 2E, m = 4, 100 realisations)",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text. "
              "Implemented: the standard random walk of W independent walkers and the count of "
              "extreme events per node, for a fixed number of walkers (the source's Δ = 0). "
              "Not implemented, because the source does not state the rules: (1) a fluctuating "
              "number of walkers (Eqs. 5-7, Fig. 1b-c): the source says the total is uniform on "
              "[W - Δ, W + Δ] but not when it is redrawn nor where walkers enter and leave; "
              "(2) walkers that follow shortest paths (Fig. 4): how source-destination pairs are "
              "drawn and what happens on arrival is not stated. The scaling collapse of Eq. (10) "
              "is an empirical fit of the source and is not used. The source does not say how the "
              "walkers are placed at the start nor how long a run is: both are settings here "
              "('start', and the step limit, 1000 steps by default). Eq. (9) prints the second "
              "argument of the incomplete Beta function as 'w - floor(q)'; it is W - floor(q). "
              "The formulas hold step by step in the stationary state; on a bipartite network "
              "(a tree, a square lattice) a 'uniform' start never reaches it, because the two "
              "sides keep the walkers they started with. The network must be undirected, "
              "unweighted and connected, as in the source.",
    ),
    analytic=("walker_load_moments", "extreme_event_probability", "extreme_event_recurrence_time"),
    verification=(
        _TX + "test_step_is_the_standard_random_walk",
        _TX + "test_load_distribution_matches_exact_markov_chain",
        _TX + "test_load_mean_and_variance_of_eq_4",
        _TX + "test_event_probability_formula_is_eq_9",
        _TX + "test_simulated_event_rate_matches_eq_9",
        _TX + "test_low_degree_nodes_have_more_extreme_events_as_in_fig_1",
        _TX + "test_mean_recurrence_time_is_one_over_f",
    ),
    notes="One step moves every walker once. A run has no end of its own and stops at the step "
          "limit (1000 steps unless set). Events are counted from step 1 on; step 0 is the start "
          "configuration. The recurrence time of a node is the mean number of steps between its "
          "successive extreme events within the run (empty for nodes with fewer than two).",
)

FRACTIONAL_DIFFUSION = ModelSpec(
    id="PM-033", name="Fractional diffusion", engine="E3",
    summary="Diffusion driven by a fractional power of the network's Laplacian matrix: content "
            "spreads, and a walker hops, directly to distant nodes, not only along links.",
    rule=LinearRule(operator="L-left", mode="flow", conserves_sum=True,
                    reweight="fractional-laplacian", reweight_param="gamma", simple_graph=True),
    variants={
        "walker": LinearRule(operator="T-left", mode="walker", reweight="fractional-laplacian",
                             reweight_param="gamma", simple_graph=True),
        "distribution": LinearRule(operator="T-left", mode="iterate", conserves_sum=True,
                                   reweight="fractional-laplacian", reweight_param="gamma",
                                   simple_graph=True),
    },
    params=(
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ",
                  meaning="power of the Laplacian matrix, above 0 and at most 1 (1: ordinary "
                          "diffusion along links; smaller: more weight on long jumps)",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source prefers no value; 0.5 is one of the values of its "
                                 "Figs. 2 and 3 (1, 0.75, 0.5, 0.25) and the one for which it gives "
                                 "a closed form (below Eq. 20)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.90.032809",
        implemented_from="Riascos, Mateos, 'Fractional dynamics on networks: Emergence of anomalous "
                         "diffusion and Lévy flights', Phys. Rev. E 90, 032809 (2014); read as the "
                         "authors' arXiv version arXiv:1506.06167v1 (19 June 2015, same paper)",
        url="https://arxiv.org/abs/1506.06167", read="full",
        locations="Eq. (3): L^γ ψ = -dψ/dt, 0 < γ < 1; Eq. (4): L^γ from the eigenvalues and "
                  "eigenvectors of L; Eq. (6): transition probabilities "
                  "w_(i->j) = δ_ij - (L^γ)_ij / (L^γ)_ii; Eq. (7): stationary distribution; "
                  "Eqs. (13), (15), (16), (17): the ring; Eqs. (18)-(20): return probability; "
                  "Eq. (23): global time; Fig. 2 (walker on a tree, γ = 1, 0.75, 0.5)",
        notes="Read as the arXiv v1 preprint (the only arXiv version; posted after the journal "
              "article), not the journal text. The main rule is the fractional diffusion equation, "
              "Eq. (3): dψ/dt = -L^γ ψ, solved exactly with the matrix exponential; it is ordinary "
              "Laplacian diffusion on the complete graph whose link i-j has weight -(L^γ)_ij. The "
              "'walker' variant samples the discrete-time walk of Eq. (6) (the source's Fig. 2), "
              "the 'distribution' variant iterates its master equation. The source's continuous-"
              "time walk, Eq. (18) (the generator I - W^(γ) instead of L^γ), is not a separate "
              "variant; its return probability (Eq. 19) and global time (Eq. 23) are available as "
              "formulas. γ = 1 is allowed and gives ordinary diffusion and the ordinary random "
              "walk on the network itself. L^γ is computed from a full eigendecomposition and "
              "stored for every pair of nodes: O(N^3) time, and limited to 5000 nodes, the size of "
              "the source's networks. The network must be undirected, unweighted and connected, "
              "as in the source.",
    ),
    analytic=("fractional_degree", "fractional_transition_matrix", "fractional_walk_stationary",
              "fractional_ring_transition", "fractional_return_probability", "fractional_global_time"),
    verification=(
        _TF + "test_fractional_laplacian_is_the_matrix_power",
        _TF + "test_ring_transition_probabilities_of_eq_13",
        _TF + "test_long_ring_approaches_eq_16_and_power_law_of_eq_17",
        _TF + "test_flow_solves_the_fractional_diffusion_equation",
        _TF + "test_walker_visits_follow_the_fractional_degree_of_eq_7",
        _TF + "test_return_probability_closed_forms_below_eq_20",
        _TF + "test_global_time_is_kemeny_constant_and_falls_with_long_jumps",
        _TF + "test_gamma_one_is_the_ordinary_walk_and_diffusion",
    ),
)

SELF_AVOIDING_WALK = ModelSpec(
    id="PM-168", name="Self-avoiding walk", engine="E1",
    summary="A walker moves from node to neighbouring node and never enters a node twice. Sooner or "
            "later the loops of the network stop it; how far it gets measures how open the "
            "network is.",
    rule=SelfAvoidingWalkRule(states=("unvisited", "visited", "walker"), growth="kinetic"),
    variants={"non-reversal": SelfAvoidingWalkRule(states=("unvisited", "visited", "walker"),
                                                   growth="non-reversal")},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.71.016103",
        implemented_from="Herrero, 'Self-avoiding walks on scale-free networks', Phys. Rev. E 71, "
                         "016103 (2005); read as the author's arXiv version cond-mat/0412658v1 "
                         "(23 December 2004, same paper)",
        url="https://arxiv.org/abs/cond-mat/0412658", read="full",
        locations="Sec. II and Fig. 1: the two growing walks (non-reversal self-avoiding walk, "
                  "kinetic growth walk), random start nodes; Eqs. (5)-(6): number of walks and "
                  "connective constant; Sec. IV, Eqs. (12)-(17): self-intersection length; Sec. V, "
                  "Eqs. (18)-(23): attrition length; Figs. 3, 4, 6, 7",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text. The "
              "main rule is the kinetic growth walk (the walker picks among unvisited neighbours "
              "and stops when none is left); the 'non-reversal' variant is the source's other "
              "walk (it picks among all neighbours except the one it came from and stops if that "
              "node was visited). The length reported is the number of steps made; the source "
              "does not say whether its self-intersection length counts the step that fails, a "
              "difference of one step. The source's networks have a smallest degree of 3 or more; "
              "for a node with a single neighbour the non-reversal rule has no node to pick, the "
              "source does not say what then happens, and such networks are refused for that "
              "variant. The source's results are for random networks with a power-law degree "
              "distribution and no degree correlations; the walks themselves run on any "
              "undirected, unweighted network. Not implemented: counting all self-avoiding walks "
              "of a given length (the source's s_n is given as a formula only).",
    ),
    analytic=("saw_connective_constant", "saw_loop_parameter", "self_intersection_survival",
              "self_intersection_length_mean", "attrition_length_scale", "attrition_length_mean"),
    verification=(
        _TS + "test_length_distribution_matches_exact_enumeration[kinetic]",
        _TS + "test_length_distribution_matches_exact_enumeration[non-reversal]",
        _TS + "test_exact_special_cases",
        _TS + "test_walk_never_revisits_and_single_run_equals_ensemble_member",
        _TS + "test_self_intersection_length_of_eqs_15_and_17",
        _TS + "test_attrition_length_of_eq_23",
    ),
    notes="One step of the run is one step of the walk; the run ends by itself when the walk can "
          "go no further. The start node is drawn at random unless one is given. The series "
          "'separation from start' is the number of links on the shortest path between the "
          "walker and its start node (the source's Fig. 2).",
)

WALKS2_SPECS = (EXTREME_WALKERS, FRACTIONAL_DIFFUSION, SELF_AVOIDING_WALK)
