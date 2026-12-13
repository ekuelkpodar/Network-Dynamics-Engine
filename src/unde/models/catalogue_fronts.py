"""Specifications of the reinforced random walk (PM-322, engine E1), the wave
equation on graphs (PM-041, engine E4) and the first arrival time of a front
(PM-043, engine E10).  They are added to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    FastMarchingRule,
    GraphWaveRule,
    ModelSpec,
    ParamSpec,
    ReinforcedWalkRule,
    SourceRef,
)

_TR = "tests/verification/test_e1_reinforced_walk.py::"
_TW = "tests/verification/test_e4_graph_wave.py::"
_TM = "tests/verification/test_e10_fast_marching.py::"

_WALK_STATES = ("unvisited", "visited", "walker")

REINFORCED_WALK = ModelSpec(
    id="PM-322", name="Reinforced random walk", engine="E1",
    summary="A walker moves from node to node, choosing each link with a probability proportional "
            "to the link's weight, and every crossing makes the crossed link heavier. The walk "
            "therefore remembers its own past: links it has used are used again more readily.",
    rule=ReinforcedWalkRule(states=_WALK_STATES, increment="increment", scheme="every"),
    variants={"once": ReinforcedWalkRule(states=_WALK_STATES, increment="increment", scheme="once")},
    params=(
        ParamSpec(name="increment", symbol="c", source_symbol="c (δ in the 'once' variant)",
                  meaning="amount added to the weight of a link when the walker crosses it (at "
                          "every crossing; in the 'once' variant only at the first)",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Sec. 5, definition: the weight of an edge 'is one more than the "
                                 "number of times the edge has been traversed in either direction' "
                                 "(W(e, 0) = 1, raised by 1 per crossing); Sec. 5.1 generalises the "
                                 "reinforcement 'from 1 to an arbitrary constant c > 0'. For the "
                                 "'once' variant the source gives no particular δ ('for any δ > 0'); "
                                 "the same default is used"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/07-ps094",
        implemented_from="Pemantle, 'A survey of random processes with reinforcement', Probability "
                         "Surveys 4, 1-79 (2007); read as the author's arXiv version "
                         "arXiv:math/0610076v2 (23 February 2007; the same paper in the journal's "
                         "layout, pages 1-79)",
        url="https://arxiv.org/abs/math/0610076", read="sections",
        locations="Sec. 2.1 'Reinforced random walk': Eqs. (2.1)-(2.3) transition rule, Lemma 2.4; "
                  "Sec. 5: definition (W(e, 0) = 1, W raised by 1 on the edge just crossed, next "
                  "vertex with probability W({X_n, w}, n) / sum_z W({X_n, z}, n)), Theorem 5.1 "
                  "(mixture of Markov chains); Sec. 5.1: walk on a tree as independent Pólya urns, "
                  "reinforcement c, urn at a vertex other than the start with initial composition "
                  "(1 + c, 1, ..., 1) and reinforcement 2c, Dirichlet limit, Theorem 5.2; Sec. 5.2: "
                  "sequence type, once-reinforced walk (a_1 = δ, a_n = 0 for n ≥ 2), Remark 5.4 "
                  "(arbitrary initial weights)",
        notes="Read as the arXiv version v2, which carries the journal's header and page "
              "numbers (the publisher's own file was not retrievable). Read in full: Sec. 1, the "
              "reinforced-walk part of Sec. 2.1, the start of Sec. 2.2 (exchangeability of "
              "Pólya's urn) and Sec. 5 (5.1 to 5.4), and the once-reinforced passage that opens "
              "Sec. 6.1; the sections on urn models and their applications (Secs. 3 and 4), the "
              "methods of Secs. 2.3 to 2.5 and the rest of Sec. 6 (continuous processes, "
              "self-avoiding walks) concern other processes and were not read. The source is a survey; the walk's rule is stated in it in full, so it is "
              "implemented from the survey itself. Implemented: the edge-reinforced walk with "
              "increment c (main rule) and the once-reinforced walk (variant 'once'). On a "
              "network with link weights the weights are the weights at the start (the source's "
              "Remark 5.4 allows arbitrary initial weights); without them every link starts at 1 "
              "('initially fair'). Not implemented: the vertex-reinforced walk (Sec. 5.3; its "
              "Eq. 2.4 counts visits from time 1 on and so leaves open whether the start node "
              "counts as visited), general sequence-type reinforcement F(n), and the "
              "continuous-time jump process of Sec. 5.4. Misprint found: Eq. (2.2) sums the "
              "crossings from k = 1, which leaves out the first step; the text beside it ('one "
              "plus the number of previous times the edge has been traversed') and the definition "
              "in Sec. 5 count every crossing, and that is what is implemented (REGISTRY_ISSUES "
              "16.F.1). The density of the limiting weights on a general graph (Eq. 5.1) and the "
              "recurrence threshold c_0 ≈ 4.29 on the infinite binary tree (Theorem 5.2) are not "
              "asserted by a test: the first needs the homology basis of the graph, the second "
              "an infinite tree.",
    ),
    analytic=("reinforced_walk_path_probability", "reinforced_walk_tree_urn",
              "polya_urn_draws_pmf"),
    verification=(
        _TR + "test_ensemble_matches_exact_path_enumeration[every]",
        _TR + "test_ensemble_matches_exact_path_enumeration[once]",
        _TR + "test_star_visits_follow_the_polya_urn_of_the_source[1.0]",
        _TR + "test_star_visits_follow_the_polya_urn_of_the_source[0.5]",
        _TR + "test_star_visits_follow_the_polya_urn_of_the_source[3.0]",
        _TR + "test_urn_of_a_vertex_other_than_the_start_has_the_parent_ball",
        _TR + "test_path_probability_depends_only_on_the_transition_counts",
        _TR + "test_weights_follow_the_definition_step_by_step[False]",
        _TR + "test_weights_follow_the_definition_step_by_step[True]",
        _TR + "test_zero_increment_is_the_simple_random_walk",
        _TR + "test_single_run_equals_ensemble_member",
    ),
    notes="One step of the run is one step of the walk. The walk has no end of its own and stops "
          "at the step limit (10,000 steps unless set). No run makes more than 2,000,000 steps (an "
          "engineering limit: a single run keeps a row of its series for every step); it then ends "
          "with the reason 'size-limit'. The start node is drawn at random unless one is given. A "
          "single run lists, for every link, how often it was crossed and its final weight.",
)

_WAVE_STATES = ("at rest", "above", "below")

GRAPH_WAVE = ModelSpec(
    id="PM-041", name="Wave equation on graphs", engine="E4",
    summary="A disturbance spreads over the network as a wave. In the vertex-based equation the "
            "nodes are masses joined by springs and every node feels a disturbance at once; in "
            "the edge-based equation the links are taut strings joined at the nodes and the wave "
            "travels along them at a finite speed, one link per unit of time.",
    rule=GraphWaveRule(form="vertex", speed="c", states=_WAVE_STATES),
    variants={"edge": GraphWaveRule(form="edge", speed="c", states=_WAVE_STATES)},
    params=(
        ParamSpec(name="c", symbol="c", source_symbol="c (γ ≤ c²β)",
                  meaning="wave speed: the vertex-based equation is d²u/dt² = −c² Δ_V u; in the "
                          "'edge' variant a wave needs the time 1/c to travel one link",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Sec. 4: the vertex-based wave equation has 'coefficients "
                                 "α = γ = 1 and β = 0', the edge-based one 'β = γ = 1 and α = 0', "
                                 "with 'finite wave speed equal to 1'; c² is the constant ratio "
                                 "γ/α (vertex) or γ/β (edge) of Definition 4.1"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.2140/pjm.2004.216.229",
        implemented_from="Friedman, Tillich, 'Wave equations for graphs and the edge-based "
                         "Laplacian', Pacific Journal of Mathematics 216(2), 229-266 (2004); the "
                         "journal's own file",
        url="https://msp.org/pjm/2004/216-2/pjm-v216-n2-p03-s.pdf", read="full",
        locations="Sec. 1: the two wave equations, u_tt dV = −Δu (vertex-based) and u_tt dE = −Δu "
                  "(edge-based: Δ_V u = 0 and u_tt = −Δ_E u); Eq. (2.5): (Δf)(v) = V(v)^-1 "
                  "sum a_e (f(v) − f(u)) / l_e for edgewise linear f; Sec. 3.4, Theorem 3.5: "
                  "edge-based eigenvalues from the normalised adjacency matrix; Definition 4.1 "
                  "(coefficients α, β, γ); Sec. 4: vertex-based solution cos(t sqrt(Δ_V)) f and its "
                  "small-time form t^(2d) N_(x,v) / (2d)! (printed with a factor (−1)^d, see the "
                  "notes); Sec. 4.1: energy, Theorem 4.2, "
                  "Proposition 4.3 (finite speed); Proposition 4.8 (Eq. 4.3); Theorem 4.9: "
                  "u(v, k) = T_k(A~) g at the vertices and whole times; Sec. 4.6 and Theorem 4.10 "
                  "(a wave through a vertex of degree d: 2/d transmitted, 2/d − 1 reflected)",
        notes="Read in full (Secs. 1 to 5). The source's subject is the edge-based wave equation; "
              "it states the vertex-based one (the usual one of graph theory, which is what the "
              "registry describes: 'coupled mass-spring networks', 'Laplacian L') in order to show "
              "that it has no finite speed of propagation. Both are implemented: the main rule is "
              "the vertex-based equation, the 'edge' variant the edge-based one (REGISTRY_ISSUES "
              "16.F.2). Every link has length 1; link weights, if the network has them, are the "
              "weights a_e of the source's edge measure; the node measure is the counting measure "
              "for the vertex-based equation, as in the source's default. The run starts at rest "
              "(u_t = 0), the case of the source's Theorem 4.9 and of its vertex-based solution; "
              "the initial displacement is 1 on the initial nodes (the source's characteristic "
              "function χ_v) or the values given. The 'edge' variant follows the displacements of "
              "the nodes at whole multiples of 1/c only, by Theorem 4.9: between those times, and "
              "along the links, the solution depends on the initial shape along every link ('one "
              "needs to know f along the edges'), which a network does not carry. Not "
              "implemented: boundary vertices with Dirichlet or mixed conditions, links of "
              "unequal length, variable coefficients and the mixed equations. Misprint found: "
              "Sec. 4.6 says that '(2/d) − 2 of the wave comes back'; Theorem 4.10, stated just "
              "below, and the computation by Theorem 4.9 give (2/d) − 1. Second misprint: the small-time "
              "form of the vertex-based solution is printed with the factor (−1)^d; the leading "
              "term is +t^(2d) N_(x,v) / (2d)! (the (−1)^d of the cosine series cancels the "
              "(−1)^d of (Δ_V^d χ_v)(x)), as the source's own next words, 'u(x, t) > 0', "
              "require; the test uses the positive sign. The applications of "
              "Sec. 5 (bounds relating eigenvalues, distances and diameters) are inequalities "
              "about graphs, not properties of a run, and are not tested.",
    ),
    analytic=("vertex_wave_solution", "edge_wave_solution", "edge_wave_frequencies"),
    verification=(
        _TW + "test_vertex_equation_matches_the_cosine_of_the_laplacian[ring]",
        _TW + "test_vertex_equation_matches_the_cosine_of_the_laplacian[random]",
        _TW + "test_vertex_equation_matches_the_cosine_of_the_laplacian[weighted]",
        _TW + "test_vertex_equation_small_time_form_of_the_source",
        _TW + "test_vertex_equation_keeps_its_energy_and_its_sum",
        _TW + "test_edge_equation_matches_the_chebyshev_polynomials[petersen]",
        _TW + "test_edge_equation_matches_the_chebyshev_polynomials[random]",
        _TW + "test_edge_equation_matches_the_chebyshev_polynomials[weighted]",
        _TW + "test_edge_equation_on_a_path_is_the_solution_of_dalembert",
        _TW + "test_wave_through_a_vertex_of_theorem_4_10[3]",
        _TW + "test_wave_through_a_vertex_of_theorem_4_10[4]",
        _TW + "test_wave_through_a_vertex_of_theorem_4_10[7]",
        _TW + "test_edge_equation_has_speed_one_and_the_vertex_equation_none",
        _TW + "test_edge_frequencies_of_theorem_3_5_on_a_ring",
        _TW + "test_speed_rescales_time",
    ),
    notes="The main (vertex-based) rule runs in continuous time and has no end of its own: give a "
          "time limit (max_time). The 'edge' variant advances one time unit 1/c per step and stops "
          "at the step limit (200 steps unless set) or the time limit; no run of it makes more "
          "than 1,000,000 steps (it then ends with 'size-limit'). The start is a displacement 1 on "
          "the initial nodes (one node drawn at random unless given) or a list of values, one per "
          "node. A node is shown as 'at rest' only while its displacement is exactly zero.",
)

_MARCH_STATES = ("far away", "narrow band", "alive")
_SPEED = ParamSpec(
    name="speed", symbol="F", source_symbol="F", kind="scalar-or-node-vector",
    meaning="speed of the front at every point (one value for all, or one per node), greater than 0",
    lower=0.0, default=1.0, default_origin="source",
    default_reason="Sec. 5.2 (deposition above a trench): 'speed function F = 1'; also the speed "
                   "of the cosine-curve example of Fig. 1")
_SPACING = ParamSpec(
    name="spacing", symbol="h", source_symbol="dy",
    meaning="distance between neighbouring points of the lattice",
    lower=0.0, default=1.0, default_origin="chosen",
    default_reason="the source works in a unit box, so its spacing is 1 over the number of "
                   "intervals; a network carries no lengths, so one link counts as length 1 "
                   "unless set")

EIKONAL = ModelSpec(
    id="PM-043", name="Eikonal (first arrival)", engine="E10",
    summary="A front sweeps over a lattice, moving at each point with that point's own speed. The "
            "model computes when the front first reaches every point, accepting the points one by "
            "one in the order of their arrival times.",
    rule=FastMarchingRule(front="row", speed="speed", spacing="spacing", states=_MARCH_STATES),
    variants={"sources": FastMarchingRule(front="nodes", speed="speed", spacing="spacing",
                                          states=_MARCH_STATES)},
    params=(_SPEED, _SPACING),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.93.4.1591",
        implemented_from="Sethian, 'A fast marching level set method for monotonically advancing "
                         "fronts', Proc. Natl. Acad. Sci. USA 93, 1591-1595 (1996); read as the "
                         "author's manuscript of the same paper (dated Oct. 20, 1995, 'Submitted "
                         "for Publication: Proceedings of the National Academy of Sciences', 17 "
                         "pages), the file the author's publication list gives for the article",
        url="https://math.berkeley.edu/~sethian/Papers/sethian.fastmarching.pdf", read="full",
        locations="Eq. (6): |grad T| F = 1; Eq. (7) and Eq. (8) (the upwind difference scheme "
                  "used); Sec. 3.2: the algorithm (alive, narrow band and far away points; "
                  "initialisation T = 0 on the first row and T = dy/F on the second; accept the "
                  "narrow-band point with the smallest T, tag its neighbours, recompute them "
                  "'selecting the largest possible solution to the quadratic equation'); Sec. 4 and "
                  "Eqs. (9)-(10): proof that the accepted values never decrease and satisfy the "
                  "difference equation; Sec. 4.1: heap; Sec. 5: examples (Eq. 11, Figs. 6-8)",
        notes="Read as the author's manuscript, not the journal text (the open copy listed for "
              "the article could not be fetched; see REGISTRY_ISSUES 16.F.3); section and equation "
              "numbers are those of the manuscript. Read in full (the text is 14 pages; the rest "
              "is references). The source defines the method on a rectangular grid, not on a "
              "general network, and so does this model: it runs on a square or cubic lattice "
              "built by the 'lattice' generator, whose points it addresses by their coordinates "
              "(REGISTRY_ISSUES 16.F.3). The main rule is the source's set-up: a flat front on the "
              "first row (all points whose last coordinate is 0). The 'sources' variant starts "
              "the front on the given points instead, as alive points with T = 0; this replaces "
              "the source's Sec. 4.2 (a front that is an arbitrary curve between the grid points, "
              "initialised with a narrow-band level set method the paper only refers to), which "
              "is not implemented. The lattice may wrap around (the source uses periodic "
              "boundaries 'where required') or be open; beyond an open side there is no "
              "neighbour and the corresponding difference is left out (our reading; the source "
              "does not say what it does at an open side). The speed must be positive "
              "everywhere; regions the front cannot enter (the walls of the trench of Fig. 8) "
              "are not available. The source reports no arrival times, only timings on its "
              "machine and pictures (Figs. 6 and 8), so no published number is asserted; the "
              "tests check the method against the difference equation it is proved to solve, "
              "against an independent solver of that equation, and against the exact solution of "
              "the Eikonal equation for a flat and a point front.",
    ),
    analytic=("eikonal_upwind_residual", "eikonal_flat_front_time"),
    verification=(
        _TM + "test_flat_front_arrives_row_by_row",
        _TM + "test_second_row_starts_at_spacing_over_speed",
        _TM + "test_matches_an_independent_solver_of_the_difference_equation[square-open]",
        _TM + "test_matches_an_independent_solver_of_the_difference_equation[square-periodic]",
        _TM + "test_matches_an_independent_solver_of_the_difference_equation[cube-open]",
        _TM + "test_matches_an_independent_solver_of_the_difference_equation[cube-periodic]",
        _TM + "test_difference_equation_holds_at_every_point",
        _TM + "test_points_are_accepted_in_the_order_of_their_arrival_times",
        _TM + "test_point_front_converges_to_the_distance",
        _TM + "test_time_limit_stops_the_front_and_the_run_can_go_on",
    ),
    notes="Runs on a lattice with two or three sides (build the network with the 'lattice' "
          "generator). One step of the run accepts one point, and the time of the run is that "
          "point's arrival time. The run ends when every point the front can reach has been "
          "accepted; with a time limit (max_time) it stops before the first point that would "
          "arrive later. The main rule has no free initial condition (the front starts on the "
          "first row); the 'sources' variant starts it on the initial nodes.",
)

FRONTS_SPECS = (REINFORCED_WALK, GRAPH_WAVE, EIKONAL)
