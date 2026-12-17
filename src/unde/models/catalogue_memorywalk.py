"""Specifications of two walks with memory from batch B01, both on engine E1:
the node2vec second-order walk (PM-389) and the elephant random walk
(PM-390).  They are listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ElephantWalkRule, ModelSpec, ParamSpec, SecondOrderWalkRule, SourceRef

_T = "tests/verification/test_b01_memorywalk.py::"

NODE2VEC = ModelSpec(
    id="PM-389", name="Second-order biased walk (node2vec)", engine="E1",
    summary="A walker moves along links, but where it goes next depends on where it just came "
            "from. Going straight back is weighted by 1/p, moving to a node that is also a "
            "neighbour of the previous node by 1, and moving further away by 1/q. Small p keeps "
            "the walk close to home; small q sends it outward.",
    rule=SecondOrderWalkRule(return_param="p", inout_param="q"),
    params=(
        ParamSpec(name="p", symbol="p", lower=1e-9, source_symbol="p",
                  meaning="return parameter: the weight of stepping straight back is 1/p",
                  default=1.0, default_origin="source",
                  default_reason="Grover & Leskovec 2016, Sec. 4.1 and Fig. 3 (top): p = 1, q = 0.5"),
        ParamSpec(name="q", symbol="q", lower=1e-9, source_symbol="q",
                  meaning="in-out parameter: the weight of stepping to a node two links from the "
                          "previous node is 1/q",
                  default=0.5, default_origin="source",
                  default_reason="Grover & Leskovec 2016, Sec. 4.1 and Fig. 3 (top): p = 1, q = 0.5"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/2939672.2939754",
        implemented_from="A. Grover, J. Leskovec, 'node2vec: Scalable Feature Learning for Networks', "
                         "KDD 2016, 855-864: the authors' version arXiv:1607.00653v1 (all pages read)",
        url="https://arxiv.org/pdf/1607.00653",
        read="full",
        locations="Sec. 3.2.1 (the walk as a chain with unnormalised probabilities pi_vx), Sec. 3.2.2 "
                  "(alpha_pq(t, x) by the distance d_tx in {0, 1, 2}, Fig. 2, the meaning of p and q), "
                  "Sec. 3.2.3 and Algorithm 1 (node2vecWalk, walk length l), Sec. 4.1 (p = 1, q = 0.5 and "
                  "q = 2 on Les Miserables), Sec. 4.2 (r = 10, l = 80, grid of p and q)",
        notes="Only the walk is implemented; the feature learning (skip-gram, SGD) is not a "
              "spreading process. The source defines alpha through the step that was just made, so "
              "the first step, which has none, uses pi_vx = w_vx, the source's first-order case. "
              "The source's walks have length l = 80 (Sec. 4.2); here a run takes as many steps as "
              "its step limit allows (max_steps = 80 gives the source's walks). The engine draws "
              "each step directly from the normalised weights rather than through alias tables, "
              "which gives the same distribution. A walker on a node without neighbours stops.",
    ),
    analytic=("node2vec_transition", "node2vec_stationary"),
    verification=(
        _T + "test_node2vec_three_step_paths_match_the_source_weights",
        _T + "test_node2vec_long_run_visits_match_the_edge_chain",
        _T + "test_node2vec_p_q_one_is_the_simple_walk",
        _T + "test_node2vec_small_p_returns_and_small_q_explores",
    ),
)

ELEPHANT = ModelSpec(
    id="PM-390", name="Elephant random walk", engine="E1",
    summary="A walker steps one node right or left along a line. Each new step copies a step it "
            "made at a random earlier time, with probability p, or does the opposite. With p "
            "above 1/2 the walker drifts away in the direction of its first steps, and above 3/4 "
            "it spreads faster than ordinary diffusion.",
    rule=ElephantWalkRule(memory_param="p", first_param="q"),
    params=(
        ParamSpec(name="p", symbol="p", lower=0.0, upper=1.0, source_symbol="p",
                  meaning="probability that a step repeats the remembered step (else it reverses it)",
                  default=0.75, default_origin="chosen",
                  default_reason="the source gives no default; p = 3/4 is the critical value it names, "
                                 "where the walk becomes marginally superdiffusive (Eq. 16)"),
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0, source_symbol="q",
                  meaning="probability that the first step goes right",
                  default=0.5, default_origin="chosen",
                  default_reason="the source gives no default; q = 1/2 is its case (iii), a first step "
                                 "without bias"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.70.045101",
        implemented_from="G. M. Schuetz, S. Trimper, 'Elephants can always remember: Exact long-range "
                         "memory effects in a non-Markovian random walk', Phys. Rev. E 70, 045101(R) "
                         "(2004): the authors' version arXiv:cond-mat/0406593v2 (all pages read)",
        url="https://arxiv.org/pdf/cond-mat/0406593",
        read="full",
        locations="Eq. (1) and rules D1, D2, D3; Eq. (4); Eq. (5) to (7) (conditional law of a step); "
                  "Eq. (8) (alpha = 2p - 1, beta = 2q - 1); Eq. (10), (11) (mean displacement); Eq. (14) "
                  "to (16) (second moment and its three regimes); Eq. (18), (19) (the equivalent "
                  "time-inhomogeneous hopping); Eq. (20) to (29) (continuum limit, Gaussian)",
        notes="The source's walk is on the infinite line Z. Here it runs on a line of nodes: a ring "
              "(unde.substrates.ring(n)) or a path (unde.substrates.path(n)) whose node i is linked "
              "to i - 1 and i + 1. The steps never depend on the network, and the displacement is "
              "counted on the unrolled line, so on a ring the steps and the displacement are the "
              "source's walk for any number of steps and only the node wraps round; on a path the "
              "run stops if the next step would leave it. The source's d-dimensional generalisation "
              "is sketched only (one memory per direction, without the rule for choosing the "
              "direction) and is not implemented.",
    ),
    analytic=("elephant_mean", "elephant_second_moment", "elephant_second_moment_eq15",
              "elephant_distribution"),
    verification=(
        _T + "test_elephant_distribution_matches_rules_d1_to_d3",
        _T + "test_elephant_mean_and_second_moment_match_eq_11_and_15",
        _T + "test_elephant_second_moment_regimes_of_eq_16",
        _T + "test_elephant_runs_on_a_ring_and_stops_at_the_end_of_a_path",
    ),
)

MEMORYWALK_SPECS = (NODE2VEC, ELEPHANT)
