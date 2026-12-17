"""Specifications of the independent cascade with negative opinions (PM-102,
engine E2), the local public goods game (PM-305, engine E1) and tag-based
cooperation (PM-273, engine E1).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    BestResponseRule,
    ModelSpec,
    ParamSpec,
    SignedCascadeRule,
    SourceRef,
    TagDonationRule,
)

_T = "tests/verification/test_batch12_cooperation.py::"

NEGATIVE_OPINION_CASCADE = ModelSpec(
    id="PM-102", name="Independent Cascade with negative opinions", engine="E2",
    summary="An independent cascade in which an activated node is positive or negative: a node "
            "activated by a negative node is negative, a node activated by a positive node stays "
            "positive only with the quality factor q. Negative opinions therefore dominate.",
    rule=SignedCascadeRule(probability="p", probability_source="edge_probabilities", quality="q"),
    params=(
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0,
                  meaning="quality factor: probability that a starting node, or a node activated by "
                          "a positive node, is positive (otherwise it is negative)",
                  default=0.9, default_origin="source",
                  default_reason="Sec. 6: Figs. 4 and 5 use q = 0.9 (Fig. 3 uses 0.7 and 0.9, "
                                 "Fig. 2 the range 0.5 to 1)",
                  source_symbol="q"),
        ParamSpec(name="edge_probabilities", symbol="", kind="choice",
                  choices=("inverse-in-degree", "uniform", "edge-weights"),
                  meaning="probability that an attempt along an edge succeeds: 1 / in-degree of the "
                          "target, the single probability p on every edge, or the edge's weight",
                  default="inverse-in-degree", default_origin="source",
                  default_reason="Sec. 6.1: 'we use the weighted cascade model [...] p(u, v) for an "
                                 "edge (u, v) is 1/d(v), where d(v) is the in-degree of v'",
                  source_symbol="p(u, v)"),
        ParamSpec(name="p", symbol="p", lower=0.0, upper=1.0,
                  meaning="probability that an attempt succeeds, the same on every edge; used only "
                          "when edge_probabilities is 'uniform'",
                  default=1.0, default_origin="source",
                  default_reason="Sec. 6.2, quality sensitivity test: 'we set all edge propagation "
                                 "probabilities to 1' (the setting of Lemma 2.1 and Table 2); the "
                                 "source uses no other uniform value",
                  source_symbol="p(e)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1137/1.9781611972818.33",
        implemented_from="W. Chen, A. Collins, R. Cummings, T. Ke, Z. Liu, D. Rincon, X. Sun, Y. Wang, "
                         "W. Wei, Y. Yuan, 'Influence maximization in social networks when negative "
                         "opinions may emerge and propagate', Microsoft Research Technical Report "
                         "MSR-TR-2010-137 (October 2010), 17 pages: the authors' full version of the "
                         "SDM 2011 paper ('a revision following the SDM camera-ready version'), as "
                         "deposited at UPCommons",
        url="https://hdl.handle.net/2117/11184", read="sections",
        locations="Sec. 2 and Algorithm 1: the IC-N model in full (three states, seeds positive with "
                  "probability q, one attempt per edge with probability p(u, v), random order of the "
                  "attempts on a target, negative activators give negative nodes, positive "
                  "activators positive ones with probability q, stop when a step activates nobody); "
                  "Sec. 2.1: why the model differs from colouring an ordinary cascade afterwards; "
                  "Sec. 2.2: the edge activation view, Lemma 2.1 (p = 1: a node at distance d is "
                  "positive with probability q^(d+1)), Lemma 2.2, Theorem 2.1; Sec. 6.1: weighted "
                  "cascade probabilities, 20000 simulations per seed set; Sec. 6.2: q values and "
                  "the p = 1 test; Sec. 7 read for the extensions. Read in less detail: Sec. 3 "
                  "(quality sensitivity), Secs. 4 and 5 (the tree algorithm and the MIA-N "
                  "heuristic), the appendix proofs",
        notes="The propagation model is implemented; the paper's subject beyond it, choosing the "
              "seed set that maximises the expected number of positive nodes (greedy algorithm, "
              "MIA-N heuristic, quality sensitivity ratio), is not: a run takes the starting nodes "
              "as given. Algorithm 1 orders the nodes that try to activate a target uniformly at "
              "random, separately for each target, and stops at the first success; the engine "
              "draws all attempts of a round and picks one successful attempt per target "
              "uniformly at random, which is the same process because the attempts succeed "
              "independently of the order. The edge probabilities of the experiments, 1 / "
              "in-degree, are the default; the paper's networks (NetHEPT, WikiVote, Epinions) "
              "have multiple edges between some pairs, which a simple graph here does not. With "
              "q = 1 the model is the independent cascade (PM-015). The extensions of Sec. 7 "
              "(a quality factor per node, stronger negative edges, delays) are not implemented. "
              "Not checked: the figures of Sec. 6 (spread against seed-set size on the three "
              "data sets with seeds chosen by the greedy algorithm, and the 7.2-fold increase of "
              "the spread between q = 0.5 and q = 1 on NetHEPT), which need the data sets and the "
              "seed selection.",
    ),
    analytic=("signed_cascade_positive_probability", "signed_cascade_sure_spread",
              "signed_cascade_exact_spread"),
    verification=(
        _T + "test_signed_cascade_with_sure_edges_matches_lemma_2_1",
        _T + "test_signed_cascade_matches_exact_enumeration",
        _T + "test_signed_cascade_draws_the_activator_separately_for_each_target",
        _T + "test_signed_cascade_with_perfect_quality_is_the_independent_cascade",
    ),
)

LOCAL_PUBLIC_GOODS = ModelSpec(
    id="PM-305", name="Local public goods game", engine="E1",
    summary="Every node supplies only what its neighbours leave short of a target level, and all "
            "nodes adjust at once, step after step. The profiles that survive small disturbances "
            "are those in which some nodes supply everything and their neighbours nothing.",
    rule=BestResponseRule(target="e_star", substitutability="delta", perturbation="epsilon"),
    params=(
        ParamSpec(name="e_star", symbol="e*", lower=0.0,
                  meaning="target level: the effort a node makes when its neighbours make none, at "
                          "which its marginal benefit equals the marginal cost c, b'(e*) = c",
                  default=1.0, default_origin="source",
                  default_reason="Sec. 3.1: 'in many figures we set e* = 1 for ease of exposition'",
                  source_symbol="e*"),
        ParamSpec(name="delta", symbol="δ", lower=0.0, upper=1.0,
                  meaning="how much of a neighbour's effort counts compared with one's own "
                          "(1: perfect substitutes)",
                  default=1.0, default_origin="source",
                  default_reason="Sec. 2.1: 'a neighbor's effort is a perfect substitute with one's "
                                 "own'; Sec. 6 relaxes this to 0 < δ <= 1",
                  source_symbol="δ"),
        ParamSpec(name="epsilon", symbol="ε", lower=0.0,
                  meaning="size of the disturbance of the starting profile: every level is shifted "
                          "by an independent amount drawn uniformly between -ε and +ε (and kept "
                          "non-negative)",
                  default=0.0, default_origin="chosen",
                  default_reason="no disturbance, so that a run started from an equilibrium shows it "
                                 "as one. The source's stability definition (Sec. 3.3) takes any "
                                 "vector with entries of size at most ε and gives no distribution; "
                                 "uniform draws are a choice",
                  source_symbol="ε"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jet.2006.06.006",
        implemented_from="Y. Bramoullé, R. Kranton, 'Public goods in networks', Journal of Economic "
                         "Theory 135, 478-494 (2007): the published article, all 17 pages, read from "
                         "a copy on a university course page (the repository copy listed for the "
                         "registry, hdl.handle.net/10161/1943, sits behind an automated-access check)",
        url="https://doi.org/10.1016/j.jet.2006.06.006", read="full",
        locations="Sec. 2.1: payoff U_i = b(e_i + sum of neighbours' e_j) - c e_i, undirected links; "
                  "Sec. 3.1: e* with b'(e*) = c, the equilibrium conditions, specialised and "
                  "distributed profiles, Example 1; Sec. 3.2 and Theorem 1: specialised equilibria "
                  "are the maximal independent sets; Sec. 3.3 and Theorem 2: the best-reply sequence "
                  "e(n+1) = f(e(n)), stability, maximal independent sets of order 2; Sec. 4.3 and "
                  "Proposition 1: the sum of k_i e_i; Sec. 6, footnote 17 and Proposition 2: "
                  "imperfect substitutes, best reply max(0, e* - δ sum of neighbours' e_j); "
                  "Appendix: f_i(e) = max(e* - neighbours' total, 0), Lemma A1, proof of Theorem 2",
        notes="The source is a static game: it characterises Nash equilibria and uses a dynamic "
              "only to define which equilibria are stable, 'Nash tâtonnement', the sequence in "
              "which every agent plays its best reply to the profile of the step before. That "
              "sequence is what is implemented; it is the only dynamic the source defines. A run "
              "starts from the profile in which the starting nodes make the effort e* and the "
              "others none, disturbed by ε. The sequence need not converge: from many starting "
              "profiles it ends in two profiles that alternate (start with nobody contributing: "
              "then everybody does, then nobody). The engine ends a run at an unchanged profile "
              "(period 1, an equilibrium) or when a profile equals that of two steps before "
              "(period 2), and reports which. The benefit function b is left general by the source "
              "(increasing, strictly concave), so payoffs and welfare are not computed; reported "
              "instead is the sum of k_i e_i, which by Proposition 1 orders the welfare of "
              "equilibria when the benefit function is steep enough above e*. The cost c enters "
              "only through e* and is not a separate parameter (the registry lists 'contribution "
              "cost' as a key parameter). The convex-cost and heterogeneous-agent variants of "
              "Sec. 6 are not implemented. Link weights are ignored: the source's links are "
              "present or absent.",
    ),
    analytic=("public_good_specialists_form_equilibrium", "public_good_is_equilibrium",
              "public_good_specialist_order"),
    verification=(
        _T + "test_public_good_specialised_fixed_points_are_the_maximal_independent_sets",
        _T + "test_public_good_stability_follows_theorem_2",
        _T + "test_public_good_examples_of_the_source",
        _T + "test_public_good_double_best_reply_is_monotone",
    ),
)

TAG_COOPERATION = ModelSpec(
    id="PM-273", name="Tag-based cooperation", engine="E1",
    summary="Agents carry an arbitrary tag and a tolerance, donate to others whose tag is within "
            "their tolerance, and copy better-scoring agents. Clusters of agents with the same tag "
            "who help each other form, are invaded by less tolerant mutants, and form again.",
    rule=TagDonationRule(agents="N", pairings="P", cost="c", benefit="b", tag_mutation="p_tag",
                         tolerance_mutation="p_tol", tolerance_noise="sigma"),
    params=(
        ParamSpec(name="N", symbol="N", lower=2.0, upper=1_000_000.0,
                  meaning="number of agents",
                  default=100.0, default_origin="source",
                  default_reason="'One run of the model consists of 100 agents and 30,000 generations'"),
        ParamSpec(name="P", symbol="P", lower=1.0,
                  meaning="pairings: how many times per generation each agent meets another agent "
                          "and may donate to it",
                  default=3.0, default_origin="source",
                  default_reason="'with P = 3 pairings per agent per generation' (Fig. 1, Table 2; "
                                 "Table 1 varies P from 1 to 10)",
                  source_symbol="P"),
        ParamSpec(name="c", symbol="c", lower=0.0,
                  meaning="cost of a donation to the donor",
                  default=0.1, default_origin="source",
                  default_reason="'with cost c = 0.1 and benefit b = 1.0' (Fig. 1, Table 1; Table 2 "
                                 "varies c from 0.05 to 0.6)",
                  source_symbol="c"),
        ParamSpec(name="b", symbol="b", lower=0.0,
                  meaning="benefit of a donation to the one who receives it",
                  default=1.0, default_origin="source",
                  default_reason="'with cost c = 0.1 and benefit b = 1.0'",
                  source_symbol="b"),
        ParamSpec(name="p_tag", symbol="p_tag", lower=0.0, upper=1.0,
                  meaning="probability that an offspring gets a new tag, uniform on [0, 1]",
                  default=0.1, default_origin="source",
                  default_reason="'With probability 0.1, the offspring receives a new tag with a "
                                 "value drawn at random in [0, 1]'"),
        ParamSpec(name="p_tol", symbol="p_tol", lower=0.0, upper=1.0,
                  meaning="probability that an offspring's tolerance is changed by Gaussian noise",
                  default=0.1, default_origin="source",
                  default_reason="'Also with probability 0.1, the tolerance is mutated'"),
        ParamSpec(name="sigma", symbol="σ", lower=0.0,
                  meaning="standard deviation of the noise added to a mutated tolerance",
                  default=0.01, default_origin="source",
                  default_reason="'by adding mean 0, standard deviation 0.01 gaussian noise to the "
                                 "old tolerance'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/35106555",
        implemented_from="R. L. Riolo, M. D. Cohen, R. Axelrod, 'Evolution of cooperation without "
                         "reciprocity', Nature 414, 441-443 (2001): the published letter, all three "
                         "pages, from the third author's university page",
        url="https://public.websites.umich.edu/~axe/research/EC_wo_reciprocity.pdf", read="full",
        locations="p. 441: tags and tolerances uniform on [0, 1] at the start; each agent a potential "
                  "donor with P others 'chosen at random, with replacement'; A donates to B when "
                  "|t_A - t_B| <= T_A; cost c, benefit b; reproduction by 'comparing each agent "
                  "with another randomly chosen agent, and giving an offspring to the one with the "
                  "higher score'; the learning interpretation ('adopts the other's tag and "
                  "tolerance if the other's score is higher than its own'); mutation "
                  "probabilities and noise; 100 agents, 30,000 generations, 30 replications; "
                  "Fig. 1; p. 442: Tables 1 and 2, dominant tag clusters, the variant with "
                  "proportional adoption",
        notes="There is no network: the source pairs agents at random from the whole population "
              "(the registry claims a static network; the source defines none, and mentions "
              "tags only as 'imposing an abstract topology'). Two points the source does not "
              "spell out, and what is done: (1) equal scores in the comparison. The "
              "reproduction sentence gives the offspring 'to the one with the higher score'; "
              "the learning interpretation in the next sentence says an agent adopts the "
              "other's traits 'if the other's score is higher than its own', so with equal "
              "scores the agent keeps its own, which is what is implemented. (2) Whether the "
              "'other' agent of a pairing or a comparison can be the agent itself; here it "
              "cannot. With these, both tables of the source are reproduced: 4 runs of 30,000 "
              "generations gave donation rates (and average tolerances) of 2.1% (0.009), 4.9% "
              "(0.007), 73.6% (0.018), 76.8% (0.021), 78.6% (0.024), 79.2% (0.024) and 79.4% "
              "(0.026) for 1, 2, 3, 4, 6, 8 and 10 pairings, against the paper's 2.1, 4.3, 73.6, "
              "76.8, 78.7, 79.2 and 79.2%; and 73.6, 73.6, 73.6, 73.6, 60.4, 21.1 and 2.3% for "
              "costs of 0.05 to 0.6, against 73.7, 73.6, 73.6, 73.5, 60.1, 24.7 and 2.2% (the "
              "rates at P = 2 and at c = 0.5 vary by several points from run to run; see "
              "REGISTRY_ISSUES 15.B.3). The variant "
              "in which an agent adopts 'with probability proportional to how much better the "
              "other agent is' is not implemented: the source does not give the constant of "
              "proportionality. The other starting tolerances the source mentions (all 0.5, all "
              "0.005) are not offered. The donation rate is the share of all pairings of the "
              "run in which the possible donor gave, and the mean tolerance is the average of "
              "the population's mean tolerance over the generations, as in the source's tables. "
              "A run lasts for the step limit, 30,000 generations if none is given. Because the "
              "rule is '<=', agents with identical tags always donate to each other, also at "
              "tolerance 0: an agent cannot refuse its own copies.",
    ),
    analytic=("tag_uniform_donation_rate",),
    verification=(
        _T + "test_tag_donation_rate_matches_table_1",
        _T + "test_tag_donation_collapses_with_cost_as_in_table_2",
        _T + "test_tag_first_generation_matches_exact_values",
    ),
)

COOPERATION_SPECS = (NEGATIVE_OPINION_CASCADE, LOCAL_PUBLIC_GOODS, TAG_COOPERATION)
