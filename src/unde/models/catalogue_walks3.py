"""Specifications of three walk models: the continuous-time quantum walk
(PM-148, engine E3), the non-backtracking random walk (PM-167, engine E3) and
the rotor walk (PM-321, engine E1).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import LinearRule, ModelSpec, ParamSpec, RotorWalkRule, SourceRef

_TQ = "tests/verification/test_e3_quantum_walk.py::"
_TN = "tests/verification/test_e3_non_backtracking.py::"
_TR = "tests/verification/test_e1_rotor_walk.py::"

QUANTUM_WALK = ModelSpec(
    id="PM-148", name="Continuous-time quantum walk", engine="E3",
    summary="A quantum particle spreads over the network as a wave: every node holds a complex "
            "amplitude that evolves under a Hamiltonian given by the network's links, and the "
            "probability of finding the particle on a node is the squared size of its amplitude. "
            "Unlike a random walk it never settles down.",
    rule=LinearRule(operator="L-left", mode="flow", rate="gamma", conserves_sum=True, coherent=True,
                    simple_graph=True),
    variants={"classical": LinearRule(operator="L-left", mode="flow", rate="gamma", conserves_sum=True,
                                      simple_graph=True)},
    params=(
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ",
                  meaning="coupling of linked nodes: the Hamiltonian is γ times the connectivity "
                          "matrix (for the 'classical' variant, the transfer rate along every link)",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Sec. 2.4 and all later closed forms are written with γ = 1 (the "
                                 "ring's energies are 'E_θ = 2 − 2 cos θ'); time is then in units "
                                 "of 1/γ"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.physrep.2011.01.002",
        implemented_from="Mülken, Blumen, 'Continuous-time quantum walks: Models for coherent "
                         "transport on complex networks', Physics Reports 502, 37-87 (2011); read as "
                         "the authors' arXiv version arXiv:1101.2572v1 (12 January 2011, same paper)",
        url="https://arxiv.org/abs/1101.2572", read="sections",
        locations="Sec. 2.1: connectivity matrix A (number of bonds f_j on the diagonal, −1 for "
                  "every bond); Sec. 2.2: classical walk, transfer matrix T = −γA, "
                  "p_kj(t) = <k|exp(−γAt)|j>, long-time limit 1/N; Sec. 2.3: Hamiltonian H = γA, "
                  "amplitudes α_kj(t) = <k|exp(−iHt)|j>, probabilities π_kj(t) = |α_kj(t)|², "
                  "long-time average χ_kj; Sec. 2.4: the ring (amplitudes, χ for even and odd N); "
                  "Sec. 3: average return probabilities and the lower bound from the eigenvalues, "
                  "ring and star; Sec. 4.1.2: star (π_11, π_22, χ); Sec. 4.1.3: complete graph",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text. Read in "
              "full: Secs. 1 to 3, the star and complete-graph parts of Sec. 4.1 and the opening "
              "of Sec. 6 (absorption); the remaining sections (other networks, long-range "
              "interactions, disorder, traps, phase space, master equations) apply or extend the "
              "same definition and were only skimmed by their headings. Implemented: the walk of "
              "Sec. 2.3, started on one node, and as the 'classical' variant the random walk of "
              "Sec. 2.2 on the same network, which the source compares it with. The source notes "
              "that 'the initial state can be any distribution involving all the nodes' but "
              "defines only the start on one node (a spread-out quantum start would also need "
              "phases); the main rule therefore starts on exactly one node. Not implemented: "
              "long-range couplings (Sec. 5.1), disorder (Sec. 5.2), absorption at trap nodes "
              "(Sec. 6, H − iΓ) and coupling to an environment (Sec. 7.2). Misprints and slips "
              "found: (1) in the star's average return probabilities (Sec. 3.1) the last term is "
              "printed as exp(−(N−2)t) and, in the quantum lower bound, exp(−i(N−2)t); with the "
              "eigenvalues the source itself gives (0, 1 with multiplicity N−2, and N) both "
              "exponents are N t; (2) the long-time averages of the ring (end of Sec. 2.4) are "
              "printed as 1/N² for k ≠ j and 1/N for k = j (odd N), or 1/2N for k = j and "
              "k = j + N/2 (even N); these do not sum to 1 over k. The exact values are (2N−1)/N² "
              "at k = j and (N−1)/N² elsewhere for odd N, and (2N−2)/N² at k = j and k = j + N/2 "
              "and (N−2)/N² elsewhere for even N (see REGISTRY_ISSUES 14.A.1); (3) the uniform "
              "eigenstate is printed with the factor 1/N instead of 1/√N; "
              "(4) the average χ̄ lacks the sum over nodes j. The network must be undirected and "
              "unweighted, as in the source. The solution is computed with the action of the "
              "matrix exponential, exact at the requested times; the work grows in proportion to "
              "γ × time × the largest number of links at a node.",
    ),
    analytic=("ctqw_transition_probabilities", "ctrw_transition_probabilities",
              "ctqw_long_time_average", "ctqw_average_return", "ctqw_long_time_return",
              "ctqw_ring_amplitude", "ctqw_star_return_probability",
              "ctqw_complete_graph_probability"),
    verification=(
        _TQ + "test_engine_matches_exact_eigendecomposition",
        _TQ + "test_star_return_probabilities_of_the_source[3]",
        _TQ + "test_star_return_probabilities_of_the_source[6]",
        _TQ + "test_star_return_probabilities_of_the_source[13]",
        _TQ + "test_complete_graph_probabilities_of_the_source[2]",
        _TQ + "test_complete_graph_probabilities_of_the_source[5]",
        _TQ + "test_complete_graph_probabilities_of_the_source[9]",
        _TQ + "test_ring_amplitudes_of_the_source[5]",
        _TQ + "test_ring_amplitudes_of_the_source[8]",
        _TQ + "test_ring_amplitudes_of_the_source[21]",
        _TQ + "test_long_time_averages_of_the_star_and_the_ring",
        _TQ + "test_average_return_probability_and_its_lower_bound",
        _TQ + "test_classical_variant_reaches_equipartition_and_the_quantum_walk_does_not",
    ),
    notes="A run has no end of its own: give a time limit (max_time). The values reported are the "
          "probabilities of finding the particle on each node; they always sum to 1. The start is "
          "one node (drawn at random unless given).",
)

NON_BACKTRACKING_WALK = ModelSpec(
    id="PM-167", name="Non-backtracking random walk", engine="E3",
    summary="A random walker that never goes straight back along the link it has just used. On "
            "well-connected regular networks it forgets its start up to twice as fast as the "
            "ordinary random walk and spreads its visits more evenly.",
    rule=LinearRule(operator="T-left", mode="walker", no_return=True, simple_graph=True),
    variants={"distribution": LinearRule(operator="T-left", mode="iterate", conserves_sum=True,
                                         no_return=True, simple_graph=True)},
    params=(),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0219199707002551",
        implemented_from="Alon, Benjamini, Lubetzky, Sodin, 'Non-backtracking random walks mix "
                         "faster', Communications in Contemporary Mathematics 9, 585-603 (2007); read "
                         "as the authors' arXiv version arXiv:math/0610550v1 (18 October 2006, same "
                         "paper)",
        url="https://arxiv.org/abs/math/0610550", read="full",
        locations="Sec. 1.2: definition (a uniformly chosen walk with w_(t-1) ≠ w_(t+1); "
                  "equivalently a Markov chain on the directed edges with first step "
                  "Pr[X_0 = (w_0, u)] = 1/deg(w_0) and P_((u,v),(v,w)) = 1/(deg(v) − 1) for "
                  "w ≠ u); Eqs. (1) and (4) mixing rates; Theorem 1.1 and Eqs. (5)-(6); "
                  "Corollary 1.2 and Eq. (7); Sec. 2: Eq. (10) recurrence for the number of walks, "
                  "Eqs. (11)-(12) Chebyshev form, Eq. (13), Claim 2.2 (Eq. 15), Remark 2.6 (complete "
                  "graph); Theorem 1.3 and Sec. 3 (largest number of visits)",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text; "
              "equation and theorem numbers are those of the preprint. The main rule samples "
              "the walk; the 'distribution' variant follows its exact probabilities, kept for "
              "every directed link (the state of the chain) and reported per node. The source "
              "states the definition for any undirected graph and proves its results for regular "
              "graphs of degree d ≥ 3 that are connected and not bipartite; here the walk runs on "
              "any undirected, unweighted network without self-loops in which every node has at "
              "least two neighbours (with one neighbour the rule 1/(deg(v) − 1) has nothing to "
              "choose from, and the source does not say what then happens). On a ring (degree 2) "
              "the walker just circles, as the source notes. The theorem on the largest number "
              "of visits (Theorem 1.3: (1 + o(1)) log n / log log n on regular expanders of high "
              "girth) is a statement for n → ∞ and is not asserted as a number; an ensemble "
              "reports the largest number of visits of each walk.",
    ),
    analytic=("nonbacktracking_walk_counts", "nonbacktracking_transition_matrix",
              "nonbacktracking_mixing_rate", "simple_walk_mixing_rate", "regular_graph_spectrum"),
    verification=(
        _TN + "test_walk_never_backtracks_and_first_step_is_uniform",
        _TN + "test_end_point_distribution_matches_exact_enumeration",
        _TN + "test_distribution_variant_matches_walk_counts_of_eq_10[petersen]",
        _TN + "test_distribution_variant_matches_walk_counts_of_eq_10[complete]",
        _TN + "test_distribution_variant_matches_walk_counts_of_eq_10[prism]",
        _TN + "test_distribution_variant_matches_walk_counts_of_eq_10[random]",
        _TN + "test_chebyshev_form_of_eqs_11_and_12",
        _TN + "test_mixing_rate_of_theorem_1_1[petersen]",
        _TN + "test_mixing_rate_of_theorem_1_1[prism]",
        _TN + "test_mixing_rate_of_theorem_1_1[complete]",
        _TN + "test_mixing_rate_of_theorem_1_1[random]",
        _TN + "test_visits_are_spread_more_evenly_than_by_the_simple_walk",
    ),
    notes="One step of the run is one step of the walk. A run has no end of its own and stops at "
          "the step limit (10,000 steps unless set). The start node is drawn at random unless one "
          "is given. The 'distribution' variant ends when the probabilities stop changing (to "
          "within numerical precision) or at the iteration limit.",
)

ROTOR_WALK = ModelSpec(
    id="PM-321", name="Rotor-router walk", engine="E1",
    summary="Every node keeps an arrow pointing along one of its links. A walker turns the arrow "
            "of its node to the next link and leaves along it, so each node sends its visitors "
            "out by its links in strict rotation. Nothing is random, yet the walker organises the "
            "arrows until it travels every link once in each direction, over and over.",
    rule=RotorWalkRule(states=("unvisited", "visited", "walker"), arrows="arrows"),
    variants={"open": RotorWalkRule(states=("unvisited", "visited", "walker"), arrows="arrows",
                                    sink="sink")},
    params=(
        ParamSpec(name="arrows", symbol="arrows", kind="choice", choices=("random", "first"),
                  meaning="the arrows at the start: 'random' points every arrow along one of its "
                          "node's links with equal probability, 'first' along the link to the "
                          "neighbour with the smallest number",
                  default="random", default_origin="source",
                  default_reason="captions of Figs. 2 and 3: 'a random initial state', 'random "
                                 "initial conditions'; the text: 'a random initial configuration "
                                 "of arrows'"),
        ParamSpec(name="sink", symbol="sink", kind="vector", lower=0.0,
                  meaning="'open' variant only: numbers of the nodes at which a walker leaves the "
                          "system",
                  default=(0.0,), default_origin="chosen",
                  default_reason="the source's sink is the boundary of a lattice ('all the "
                                 "external perimeter sites are identified with a single sink "
                                 "site'); a general network has no boundary, so node 0 is the sink "
                                 "unless other nodes are listed"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.77.5079",
        implemented_from="Priezzhev, Dhar, Dhar, Krishnamurthy, 'Eulerian walkers as a model of "
                         "self-organized criticality', Phys. Rev. Lett. 77, 5079 (1996); read as the "
                         "authors' arXiv version cond-mat/9611019v1 (4 November 1996, same paper)",
        url="https://arxiv.org/abs/cond-mat/9611019", read="full",
        locations="definition (graph with τ_j outgoing and τ_j incoming bonds at j, bonds labelled "
                  "1 to τ_j, arrow n_j; rules (i) n_j → n_j + 1 mod τ_j and (ii) move along the new "
                  "arrow); limit cycles are Euler circuits of length Σ τ_j; walk on a line "
                  "(Eq. 1, R ~ t^(1/2)) and on the square lattice (Fig. 3, R ~ t^(1/3)); open "
                  "graph with a sink, operators a_i, Eqs. (2)-(3), number of recurrent "
                  "configurations Det(Δ), spanning trees; Eq. (4) G = Δ^(-1) and the mean number "
                  "of steps",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text. The "
              "source calls the model the Eulerian walkers model; the registry's name is the "
              "later common one. The main rule is the walker on a closed graph; the 'open' "
              "variant has sink nodes, where a walker leaves and the next is added. The source "
              "lets the labels of a node's links be any fixed numbering; here they follow the "
              "numbers of the neighbouring nodes. On the generated square lattice that order is "
              "not the clockwise turn by 90 degrees of the source's Fig. 3 (the network carries "
              "no geometry); the exact results hold for any order. The source adds a walker at "
              "site i with a probability p_i it leaves general; here all nodes that are not "
              "sinks are equally likely ('a particle is dropped at random on a lattice'), and "
              "the first walker starts on the given node if one is given. The run on a closed "
              "graph is ended once the walker has completed one Euler circuit, since it then "
              "repeats it for ever (our choice of where to stop; the dynamics is the source's). "
              "On a directed network every node needs as many incoming as outgoing links, as in "
              "the source. Not implemented: the generalisation in which r walkers wait at a "
              "node and leave together (r = τ_j is the sandpile model; the source's Fig. 4), "
              "and the arrow correlation function (Eq. 5). The exponent 1.75 of the durations "
              "of cyclic intervals is a private communication cited by the source and was not "
              "checked.",
    ),
    analytic=("rotor_circuit_length", "rotor_toppling_matrix", "rotor_recurrent_count",
              "rotor_expected_rotations", "rotor_mean_moves"),
    verification=(
        _TR + "test_walk_matches_a_direct_implementation[random]",
        _TR + "test_walk_matches_a_direct_implementation[first]",
        _TR + "test_closed_graph_ends_in_an_euler_circuit[small]",
        _TR + "test_closed_graph_ends_in_an_euler_circuit[lattice]",
        _TR + "test_closed_graph_ends_in_an_euler_circuit[torus]",
        _TR + "test_closed_graph_ends_in_an_euler_circuit[random]",
        _TR + "test_closed_graph_ends_in_an_euler_circuit[directed]",
        _TR + "test_recurrent_configurations_are_the_spanning_trees",
        _TR + "test_addition_operators_commute_and_satisfy_eq_3",
        _TR + "test_mean_moves_match_the_inverse_of_delta",
        _TR + "test_visited_region_on_a_line_grows_as_the_square_root_of_time",
        _TR + "test_single_run_equals_ensemble_member",
    ),
    notes="One step of the run is one move of the walker. On a closed graph the run ends when the "
          "walker has travelled every link once in each direction without a repeat (an Euler "
          "circuit); if that takes more than the step limit (200,000 steps unless set) the run "
          "stops there. The 'open' variant has no end of its own and stops at the step limit. No "
          "run makes more than 2,000,000 moves (an engineering limit: a single run keeps a row of "
          "its series for every move); it then ends with the reason 'size-limit'. The start node "
          "is drawn at random unless one is given.",
)

WALKS3_SPECS = (QUANTUM_WALK, NON_BACKTRACKING_WALK, ROTOR_WALK)
