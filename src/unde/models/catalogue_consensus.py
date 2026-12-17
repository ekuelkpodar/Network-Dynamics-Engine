"""Specifications of randomized gossip averaging (PM-235), the distributed
subgradient method (PM-290) and the expressed-private opinion model (PM-268),
all engine E3.  They are added to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ConsensusSubgradientRule,
    ExpressedPrivateRule,
    GossipAveragingRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
)

_TG = "tests/verification/test_batch14_gossip_averaging.py::"
_TS = "tests/verification/test_batch14_consensus_subgradient.py::"
_TE = "tests/verification/test_batch14_expressed_private.py::"

GOSSIP_AVERAGING = ModelSpec(
    id="PM-235", name="Randomized gossip averaging", engine="E3",
    summary="Every node holds a number. At random moments a node contacts one neighbour and both "
            "replace their numbers by the mean of the two. All numbers converge to the average of "
            "the starting values, at a speed set by the second eigenvalue of a matrix built from "
            "the contact probabilities.",
    rule=GossipAveragingRule(contact="contact"),
    params=(
        ParamSpec(name="contact", symbol="P", source_symbol="P", kind="choice",
                  choices=("natural", "max-degree", "metropolis"),
                  meaning="whom a node contacts when its clock ticks: 'natural' one of its neighbours "
                          "(uniformly, or in proportion to link weights); 'max-degree' each neighbour "
                          "with probability 1/(largest degree), otherwise nobody; 'metropolis' "
                          "neighbour j with probability min(1/d_i, 1/d_j), otherwise nobody",
                  default="natural", default_origin="source",
                  default_reason="Sec. VI-A, 'Averaging in G^d(n, r)': the natural averaging algorithm, "
                                 "in which a node that becomes active chooses one of its neighbours "
                                 "uniformly at random; the other two are the maximum-degree chain of "
                                 "the Remark in Sec. VI-B and the Metropolis-Hastings walk of its "
                                 "footnote 8"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tit.2006.874516",
        implemented_from="Boyd, Ghosh, Prabhakar, Shah, 'Randomized Gossip Algorithms', IEEE "
                         "Transactions on Information Theory 52(6), 2508-2530 (2006); read as the "
                         "published article in the copy on the first author's Stanford page",
        url="https://web.stanford.edu/~boyd/papers/pdf/gossip.pdf", read="sections",
        locations="Sec. I-A: the asynchronous time model, the algorithm A(P) and the averaging "
                  "matrices (Eqs. 1 and 2), Definition 1 and Lemma 1; Sec. I-C: Theorem 3 (Eqs. 5 to "
                  "7); Sec. II: Eqs. 8 to 16; Sec. III-A and III-B: the mean matrix (Eqs. 24 and 25), "
                  "the projection property (Eqs. 26 to 29), Lemmas 2 and 3 (Eqs. 30 to 38), "
                  "Corollaries 1 and 2; Sec. III-C: the synchronous algorithms (Theorems 4 and 5); "
                  "Sec. VI-A (last page): the natural averaging algorithm and Theorem 9; Sec. VI-B: "
                  "Remark and footnotes 7 and 8; Sec. VI-C: Theorem 11",
        notes="Read from the page images (the mathematics has no usable text layer): pages 2508 to "
              "2515 and 2527 to 2528. Not read closely: Sec. IV (the fastest algorithm as a "
              "semidefinite program and its distributed solution), Sec. V (mixing times) and the "
              "proofs for geometric random graphs in Sec. VI-A. Implemented: the asynchronous "
              "algorithm A(P) on a fixed undirected network. Not implemented: the synchronous "
              "algorithms of Sec. III-C and the optimisation of P (Sec. IV). The source takes P to "
              "be any stochastic matrix supported on the links; here P is one of three named "
              "choices. With link weights the 'natural' choice contacts a neighbour in proportion "
              "to the weight, which is still a matrix P of the source's class. The source assumes a "
              "connected, non-bipartite network 'for technical reasons'; the asynchronous algorithm "
              "also converges on bipartite connected networks (its mean matrix is positive "
              "semidefinite, Eq. 29) and those are not refused. On a network in several parts every "
              "part reaches its own average and the second eigenvalue is 1. The source states no "
              "stopping rule; a run ends ('absorbed') when the largest and the smallest value "
              "differ by less than 1e-12 of the largest starting magnitude (our choice). The "
              "registry row also names temporal networks; the source's algorithm is defined on a "
              "fixed graph and only that is implemented. The source has no simulations: no "
              "published number could be compared.",
    ),
    analytic=("gossip_mean_matrix", "gossip_second_eigenvalue", "gossip_averaging_time_bounds"),
    verification=(
        _TG + "test_two_nodes_agree_at_their_first_contact",
        _TG + "test_sum_is_kept_and_values_stay_between_the_extremes[natural]",
        _TG + "test_sum_is_kept_and_values_stay_between_the_extremes[max-degree]",
        _TG + "test_sum_is_kept_and_values_stay_between_the_extremes[metropolis]",
        _TG + "test_contact_matrices_are_those_of_the_source",
        _TG + "test_mean_matrix_is_the_average_over_all_pairs[natural]",
        _TG + "test_mean_matrix_is_the_average_over_all_pairs[max-degree]",
        _TG + "test_mean_matrix_is_the_average_over_all_pairs[metropolis]",
        _TG + "test_symmetric_contacts_give_the_mean_matrix_of_the_source",
        _TG + "test_expected_values_follow_powers_of_the_mean_matrix",
        _TG + "test_second_moment_on_a_complete_graph_is_exact",
        _TG + "test_upper_bound_of_theorem_3",
        _TG + "test_lower_bound_of_theorem_3",
        _TG + "test_matches_an_independent_implementation_in_distribution[natural]",
        _TG + "test_matches_an_independent_implementation_in_distribution[max-degree]",
        _TG + "test_matches_an_independent_implementation_in_distribution[metropolis]",
        _TG + "test_starting_conditions_and_the_end_of_a_run",
    ),
    notes="One step of the engine is as many clock ticks as there are nodes (one unit of the source's "
          "absolute time on average); the time axis counts clock ticks. Starting values: 'Random "
          "value on every node' draws them uniformly between 0 and 1; with chosen nodes those nodes "
          "start at 1 and all others at 0; a list of values can be given through the programming "
          "interface (init mode 'values'). The second eigenvalue is computed for networks of up to "
          "1000 nodes and reported as missing above that.",
)

CONSENSUS_SUBGRADIENT = ModelSpec(
    id="PM-290", name="Distributed subgradient consensus", engine="E3",
    summary="Every node knows only its own cost function and keeps an estimate of the point that "
            "minimises the sum of all costs. In every round it averages its estimate with its "
            "neighbours' and takes a small step downhill on its own cost. The estimates come to "
            "agree up to an error proportional to the step size, near the minimiser of the sum.",
    rule=ConsensusSubgradientRule(step="alpha", default_steps=1000),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="step size, the same for all nodes and all rounds: how far an estimate "
                          "moves against the subgradient of the node's own cost",
                  lower=0.0, default=0.01, default_origin="chosen",
                  default_reason="the source gives no number (it has no numerical example); its "
                                 "Proposition 3 makes the remaining error proportional to α and the "
                                 "number of rounds needed proportional to 1/α. Measured here with "
                                 "targets between 0 and 1 and α = 0.01: the mean estimate is within "
                                 "0.01 of the minimiser after 150 to 300 rounds; single estimates "
                                 "stay within 0.15 of it on a 3-regular network of 60 nodes and a "
                                 "scale-free network of 1000, and up to 0.4 away on a ring of 100"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tac.2008.2009515",
        implemented_from="Nedić, Ozdaglar, 'Distributed Subgradient Methods for Multi-Agent "
                         "Optimization', IEEE Transactions on Automatic Control 54(1), 48-61 (2009); "
                         "read as the authors' manuscript of the same title dated October 29, 2007 "
                         "(28 pages), from the second author's MIT page",
        url="https://asu.mit.edu/files/2015/05/distributed-journal-final.pdf", read="sections",
        locations="Sec. 2.1: the information exchange model, Assumptions 1 to 3 and the "
                  "equal-neighbour weights; Sec. 2.2: the optimisation problem (Eq. 2) and the update "
                  "(Eq. 3), Eqs. 4 and 5; Sec. 3.2: Assumptions 4 to 6 (doubly stochastic and "
                  "symmetric weights), Propositions 1 and 2; Sec. 4: the constant step size "
                  "(Eq. 21), the mean iteration (Eq. 23), Lemma 5, Assumptions 7 and 8, the time "
                  "averages (Eq. 25) and Proposition 3",
        notes="Read: Secs. 1, 2, 3.2, 4 and 5 and the statements of Lemmas 1 to 4; the proofs of "
              "Sec. 3.1 were not read closely. The manuscript acknowledges the associate editor and "
              "the referees, so it is the accepted text or close to it; differences from the "
              "printed article are not known here. The published article could not be fetched (no "
              "open copy is listed). The source is a general method with convergence bounds and no "
              "numerical example; the update rule (Eq. 3) is stated in full, but the cost "
              "functions, the weights, the step size and the network are inputs it leaves to the "
              "user. Chosen here (see REGISTRY_ISSUES 17.A.2): scalar estimates; costs "
              "f_i(x) = |x − c_i| with one target c_i per node (polyhedral, so the bounded "
              "subgradients of Assumption 7 hold with L = 1; the sum is minimised at the median of "
              "the targets); the subgradient sign(x_i − c_i), 0 at the target; planned weights "
              "equal to the equal-neighbour weights 1/(d_i + 1) of Sec. 2.1, from which Assumption "
              "6 gives a_ij = min(1/(d_i + 1), 1/(d_j + 1)); all estimates start at 0 (within the "
              "αL of Proposition 3). Not implemented: decision vectors, other cost functions, "
              "networks that change in time (a fixed network is the case B = 1 of Assumption 3), "
              "step sizes that differ between nodes or over time. The registry row also names "
              "temporal networks; they are not implemented. The source has no simulations: no "
              "published number could be compared.",
    ),
    analytic=("subgradient_transition_constant", "subgradient_disagreement_bound",
              "subgradient_cost_bound"),
    verification=(
        _TS + "test_two_rounds_by_hand",
        _TS + "test_matches_an_independent_implementation_of_equation_3",
        _TS + "test_weights_are_symmetric_and_doubly_stochastic",
        _TS + "test_mean_estimate_follows_equation_23",
        _TS + "test_without_links_every_node_reaches_its_own_target",
        _TS + "test_bounds_of_proposition_3_hold",
        _TS + "test_error_is_proportional_to_the_step_size",
        _TS + "test_estimates_settle_where_averaging_and_steps_balance",
    ),
    notes="The targets c_i are the initial condition: 'Random value on every node' draws them "
          "uniformly between 0 and 1; with chosen nodes those nodes have target 1 and all others 0; "
          "a list can be given through the programming interface (init mode 'values'). With a "
          "constant step the estimates usually keep moving within a band around the minimiser, and "
          "a run stops at the step limit (1000 rounds unless another limit is given). It ends "
          "earlier ('absorbed') only if a round changes no estimate at all, which happens when as "
          "many nodes step up as down and the averaging exactly undoes the steps.",
)

EXPRESSED_PRIVATE = ModelSpec(
    id="PM-268", name="Expressed-private opinion", engine="E3",
    summary="Everyone holds a private opinion and voices an expressed one. Private opinions move "
            "towards the opinions the neighbours express, while staying anchored to where they "
            "started; what a person expresses is the private opinion pulled towards the public "
            "opinion. The two end up different, and people agree more in what they say than in "
            "what they think.",
    rule=ExpressedPrivateRule(susceptibility="susceptibility", resilience="resilience",
                              self_weight="self_weight", public="public_opinion"),
    params=(
        ParamSpec(name="susceptibility", symbol="λ", source_symbol="λ_i", kind="scalar-or-node-vector",
                  meaning="how open the private opinion is to influence (1 − λ is the stubbornness: "
                          "the weight kept on the initial opinion); one number or one per node",
                  lower=0.0, upper=1.0, default=0.2, default_origin="chosen",
                  default_reason="the source gives no single value; 0.2 is the mean of the "
                                 "distribution Beta(2, 8) from which its simulation draws the λ_i "
                                 "(Sec. 3.5)"),
        ParamSpec(name="resilience", symbol="φ", source_symbol="φ_i", kind="scalar-or-node-vector",
                  meaning="resilience to the pressure to conform: the weight of the private opinion "
                          "in the expressed one (1: says what it thinks); one number or one per node",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source gives no single value; 0.5 is the mean of the "
                                 "distribution Beta(2, 2) from which its simulation draws the φ_i "
                                 "(Sec. 3.5)"),
        ParamSpec(name="self_weight", symbol="w_ii", source_symbol="w_ii", kind="scalar-or-node-vector",
                  meaning="weight a node gives its own private opinion when it updates; the rest "
                          "is shared among the nodes it listens to; one number or one per node",
                  lower=0.0, upper=1.0, default=0.25, default_origin="chosen",
                  default_reason="the source gives no single value; its simulation (Sec. 3.5) draws "
                                 "the weights of a node's three links and of its self-loop from "
                                 "the same uniform distribution and normalises them, which gives "
                                 "the self-weight the mean 1/4"),
        ParamSpec(name="public_opinion", symbol="", kind="choice",
                  choices=("local", "local-weighted", "global"),
                  meaning="the public opinion a node is pulled towards: 'local' the plain mean of "
                          "the expressed opinions of the nodes it listens to (itself included when "
                          "its self-weight is above 0); 'local-weighted' their mean with the "
                          "influence weights; 'global' the mean over all nodes",
                  default="local", default_origin="source",
                  default_reason="Sec. 2, Eq. 2 and the text after it: the local public opinion "
                                 "with m_ij = 1/|N_i| is called 'a natural choice' and m_ij = w_ij "
                                 "'a reasonable alternative'; the global public opinion is "
                                 "Remark 1 and is what the simulations of Sec. 3.5 use"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.automatica.2019.05.059",
        implemented_from="Ye, Qin, Govaert, Anderson, Cao, 'An influence network model to study "
                         "discrepancies in expressed and private opinions', Automatica 107, 371-381 "
                         "(2019); read as the authors' arXiv version 1806.11236v3 of 22 February "
                         "2019 (same title and DOI), from its TeX source",
        url="https://arxiv.org/abs/1806.11236v3", read="sections",
        locations="Sec. 2: the model (Eqs. 1 and 2), the local and global public opinion, Remarks 1 "
                  "and 2, the matrix form (Eqs. 4 and 5); Sec. 3: Assumption 1, Theorem 1 (the "
                  "limits R y(0) and S y*), Corollary 1 (consensus), Theorem 2 (Eq. 9), Corollary 2 "
                  "(Eq. 10), Corollary 3, the simulations of Sec. 3.5 (Figs. 2 and 3); Sec. 4: "
                  "Asch's experiments, the closed forms for the test individual (Eqs. 11 to 14), Figs. 5 to 7, the "
                  "threshold variant (Eq. 15)",
        notes="Read: the abstract and Secs. 2, 3, 4 and 5 in full; the introduction and the "
              "appendix (proofs) were not read. The publisher's page lists a free copy; the arXiv "
              "version was used because its source gives the equations as text. Implemented: "
              "Eqs. 1 and 2 with the three public opinions the source names. A link from i to j "
              "means that i listens to j; the influence weights are w_ii = self_weight and, for the "
              "rest, the link weights normalised (the source allows any row-stochastic W; a W "
              "whose diagonal and off-diagonal parts are given separately covers all of them). Not "
              "implemented: the threshold variant of Sec. 4.4 (Eq. 15), in which the expressed "
              "opinion is 0 or 1. The source states no stopping rule; a run ends ('absorbed') when "
              "no opinion moves by more than 1e-13 in a round (our choice). The numbers of Sec. 3.5 "
              "(φ_max = 0.9437, spreads 0.1613 and 0.3455) come from one random draw of the "
              "weights and parameters that is not given, so they cannot be reproduced; the "
              "relations they illustrate are checked, and so is the arithmetic of κ = 0.9881 and "
              "of the bound 0.163. The source does not state the self-weight w_11 behind Fig. 7; "
              "the six values printed in its panels (0.9278/0.8456, 0.137/0.0154, 0.9278/0.1045) "
              "are all met by w_11 = 0.3 with n = 8, and are checked with that value. Misprints found in this "
              "version: after Eq. 2 and in Corollary 2 the public opinions are written with "
              "ŷ_i inside sums over j (ŷ_j is meant); Sec. 3.5 has 'λ_1 = 1 for all i' for "
              "λ_i = 1. The registry describes the pull as towards 'the group average'; the "
              "source's model uses the local public opinion and gives the global one as a variant "
              "(REGISTRY_ISSUES 17.A.3).",
    ),
    analytic=("expressed_private_matrices", "expressed_private_limit", "expressed_private_kappa",
              "expressed_private_asch"),
    verification=(
        _TE + "test_two_rounds_by_hand",
        _TE + "test_matches_the_matrix_form_of_equation_4[local]",
        _TE + "test_matches_the_matrix_form_of_equation_4[local-weighted]",
        _TE + "test_matches_the_matrix_form_of_equation_4[global]",
        _TE + "test_limits_of_theorem_1[local]",
        _TE + "test_limits_of_theorem_1[local-weighted]",
        _TE + "test_limits_of_theorem_1[global]",
        _TE + "test_matrices_of_theorem_1_and_corollary_3",
        _TE + "test_orderings_of_theorem_2_in_the_setting_of_section_3_5",
        _TE + "test_bound_of_corollary_2_and_its_arithmetic",
        _TE + "test_equal_resilience_makes_the_bound_of_corollary_2_an_equality",
        _TE + "test_consensus_without_stubbornness",
        _TE + "test_asch_closed_forms[independent]",
        _TE + "test_asch_closed_forms[distortion of judgment]",
        _TE + "test_asch_closed_forms[distortion of action]",
        _TE + "test_full_resilience_is_friedkin_johnsen",
        _TE + "test_starting_conditions_and_refusals",
    ),
    notes="Time counts rounds. Initial private opinions: 'Random value on every node' draws them "
          "uniformly between 0 and 1; with chosen nodes those nodes start at 1 and all others at 0 "
          "(the setting of the source's Asch section); a list can be given through the programming "
          "interface (init mode 'values'). Expressed opinions start equal to the private ones. A "
          "node without outgoing links keeps weight 1 on itself. With susceptibility 1 and "
          "resilience 1 on a network where opinions can alternate for ever (two-coloured, "
          "self-weight 0) a run ends at the step limit.",
)

CONSENSUS_SPECS = (GOSSIP_AVERAGING, CONSENSUS_SUBGRADIENT, EXPRESSED_PRIVATE)
