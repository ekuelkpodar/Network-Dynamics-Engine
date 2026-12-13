"""Specifications of Push-Sum gossip (PM-294, engine E3), block propagation
in a chain of blocks (PM-295, engine E1) and path-vector routing on the
stable paths problem (PM-299, engine E1).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    BlockPropagationRule,
    ModelSpec,
    ParamSpec,
    PathVectorRule,
    PushSumRule,
    SourceRef,
)

_TP = "tests/verification/test_batch15_push_sum.py::"
_TB = "tests/verification/test_batch15_block_propagation.py::"
_TV = "tests/verification/test_batch15_path_vector.py::"

PUSH_SUM = ModelSpec(
    id="PM-294", name="Push-sum gossip", engine="E3",
    summary="Every node holds a sum and a weight. In each round it keeps half of both and pushes "
            "the other half to another node; its estimate of the network average is the ratio of "
            "its sum to its weight. Because nothing is ever lost or counted twice, all estimates "
            "converge to the true average, in a number of rounds that grows only with the "
            "logarithm of the network size when partners are picked uniformly.",
    rule=PushSumRule(mechanism="mechanism", loss="loss"),
    params=(
        ParamSpec(name="mechanism", symbol="α", source_symbol="α_{t,i,j}", kind="choice",
                  choices=("uniform", "neighbour", "flooding"),
                  meaning="how a node divides its sum and weight in a round: 'uniform' half to "
                          "itself and half to a node picked uniformly among all nodes, itself "
                          "included (the links of the network are not used); 'neighbour' half to "
                          "itself and half to one of its neighbours picked uniformly; 'flooding' "
                          "equal shares to itself and to every neighbour",
                  default="uniform", default_origin="source",
                  default_reason="Algorithm 1 (Protocol Push-Sum), line 3: 'Choose a target f_t(i) "
                                 "uniformly at random', the Uniform Gossip of Sec. 2.1; flooding is "
                                 "Sec. 2.3; 'neighbour' is the registry's wording, a case of the "
                                 "general shares of Sec. 2 that the source does not analyse"),
        ParamSpec(name="loss", symbol="μ", source_symbol="µ",
                  meaning="probability that a message to another node is lost; the sender notices "
                          "and keeps that share itself",
                  lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="Algorithm 1 has no message loss; loss with the sender keeping "
                                 "the message is the modification of Sec. 2.2"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/sfcs.2003.1238221",
        implemented_from="Kempe, Dobra, Gehrke, 'Gossip-Based Computation of Aggregate "
                         "Information', Proc. 44th IEEE Symposium on Foundations of Computer "
                         "Science (FOCS 2003), 482-491; read in full as the authors' 10-page "
                         "conference text in the copy on the third author's Cornell page",
        url="https://www.cs.cornell.edu/johannes/papers/2003/focs2003-gossip.pdf", read="full",
        locations="Sec. 1: Algorithm 1 (Protocol Push-Sum), the start s = x, w = 1, mass "
                  "conservation; Sec. 2: the general shares and Algorithm 2 (Push-Vector), the "
                  "relative error and the diffusion speed; Sec. 2.1: Theorem 2.1, Proposition 2.2, "
                  "Lemma 2.3 and the potential; Sec. 2.2: message loss and Theorem 2.4; Sec. 2.3: "
                  "flooding and Theorem 2.6; Sec. 2.4; Sec. 3: Theorem 3.1",
        notes="The copy is the conference paper as the authors posted it (same title, authors and "
              "length as the proceedings paper; it carries no proceedings page numbers, so "
              "differences in typesetting from the printed version are not known here). The "
              "publisher's page was not fetched (no open copy is listed). Implemented: Protocol "
              "Push-Sum for the average with three ways of choosing shares, and message loss. "
              "'uniform' is the source's Uniform Gossip, for which its theorems hold; it does not "
              "use the links of the network. 'flooding' follows Sec. 2.3 with equal shares "
              "1/(d + 1) to the node itself and to each neighbour: the source lets the share "
              "matrix be any matrix and says the shares 'will be the same' in most applications; "
              "counting the node itself among the receivers is our reading (it keeps the "
              "source's Markov chain from alternating). 'neighbour' (half kept, half to a random "
              "neighbour) is what the registry describes; the source covers it only through its "
              "general definition of shares and proves nothing about it. Not implemented: the "
              "variant for sums and counts (one node starts with weight 1, the others with 0), "
              "Push-Synopses, Push-Random and the quantile algorithm (Secs. 3.1 to 4), nodes that "
              "have failed at the start or leave during the run, link weights (ignored), and "
              "temporal networks, which the registry also names and the source does not define. "
              "Rounds are counted from the first exchange: round k here is the source's time "
              "k + 1. The source states no stopping rule (Sec. 2.4 leaves it open); a run ends "
              "('absorbed') when the largest and smallest estimate differ by less than 1e-12 of "
              "the largest starting magnitude (our choice). The relative error shown is "
              "|estimate − average| / |average|, as in the proof of Theorem 3.1; the statement "
              "of the theorem prints a divisor that is n times larger (REGISTRY_ISSUES 18.C.1). "
              "Lemma 2.3 does not reproduce as printed: it gives the expected shrinking of the "
              "potential per round as the factor 1/2 − 1/(2n); trying every choice of targets "
              "on networks of 2 to 5 nodes gives exactly 1/2 − 1/(4n), which is also what the "
              "lemma's own proof yields when the pairs of callers of the same node are counted "
              "once. The tests assert the exact factor and that it is below the 1/2 which "
              "Theorem 2.1 uses, not the printed constant (REGISTRY_ISSUES 18.C.1). The source "
              "has no simulations: no published number could be compared.",
    ),
    analytic=("push_sum_potential", "push_sum_potential_factor", "push_sum_flooding_contributions"),
    verification=(
        _TP + "test_one_round_by_hand",
        _TP + "test_potential_factor_by_trying_every_choice_of_targets[2]",
        _TP + "test_potential_factor_by_trying_every_choice_of_targets[3]",
        _TP + "test_potential_factor_by_trying_every_choice_of_targets[4]",
        _TP + "test_potential_factor_by_trying_every_choice_of_targets[5]",
        _TP + "test_sum_and_weight_are_conserved[uniform]",
        _TP + "test_sum_and_weight_are_conserved[neighbour]",
        _TP + "test_sum_and_weight_are_conserved[flooding]",
        _TP + "test_potential_of_simulated_runs_decays_by_the_exact_factor",
        _TP + "test_flooding_follows_the_powers_of_the_share_matrix",
        _TP + "test_estimates_converge_to_the_average[uniform]",
        _TP + "test_estimates_converge_to_the_average[neighbour]",
        _TP + "test_estimates_converge_to_the_average[flooding]",
        _TP + "test_message_loss_slows_uniform_gossip_within_theorem_2_4",
        _TP + "test_starting_conditions_and_refusals",
    ),
    notes="Time counts rounds. Starting values: 'Random value on every node' draws them uniformly "
          "between 0 and 1; with chosen nodes those nodes start at 1 and all others at 0; a list "
          "of values can be given through the programming interface (init mode 'values'). On a "
          "network in several parts the mechanisms 'neighbour' and 'flooding' bring every part to "
          "its own average and the run ends at the step limit.",
)

BLOCK_PROPAGATION = ModelSpec(
    id="PM-295", name="Blockchain block propagation", engine="E1",
    summary="Nodes of a peer-to-peer network find new blocks of a shared chain at random moments "
            "and pass each new block on to their neighbours, which takes time. A node that has not "
            "yet heard of a new block may find a competing one at the same height; the two "
            "coexist until a longer chain reaches everybody. The longer blocks take to spread, "
            "relative to the time between blocks, the more often this happens.",
    rule=BlockPropagationRule(block_interval="block_interval", relay_delay="relay_delay"),
    params=(
        ParamSpec(name="block_interval", symbol="1/P_b", source_symbol="1/P_b", unit="s",
                  meaning="mean time between two blocks found by the network as a whole; every "
                          "node is equally likely to be the finder",
                  lower=1.0, default=600.0, default_origin="source",
                  default_reason="Sec. IV-B, Eq. 1: one block every 10 minutes in expectation, "
                                 "P_b ≈ 1/600 per second (the source's measurements give 633.68 s, "
                                 "Sec. IV-C)"),
        ParamSpec(name="relay_delay", symbol="", unit="s",
                  meaning="time from the moment a node takes a block as its head until a neighbour "
                          "has received and checked it; the same for every link",
                  lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="the source gives no delay per link, only the time until a node "
                                 "anywhere in the network knows a block (median 6.5 s, mean "
                                 "12.6 s, Sec. III-B) in a network of about 3500 reachable nodes "
                                 "with 8 to 32 connections each; a few links at a few seconds each "
                                 "is of that order. That every link has the same fixed delay is "
                                 "our reading too (REGISTRY_ISSUES 18.C.2)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/p2p.2013.6688704",
        implemented_from="Decker, Wattenhofer, 'Information Propagation in the Bitcoin Network', "
                         "13th IEEE International Conference on Peer-to-Peer Computing (P2P 2013); "
                         "read in full as the published 10-page paper (with the proceedings "
                         "header and IEEE copyright line) in the copy on the publication server "
                         "of the authors' group at ETH Zurich",
        url="https://tik-db.ee.ethz.ch/file/49318d3f56c1d525aabf7fda78b23fc0/P2P2013_041.pdf",
        read="full",
        locations="Sec. II-C and II-D: the chain, the head, forks, switching to a higher block; "
                  "Sec. III-B: announcing and relaying a block, the propagation delay; Sec. III-D: "
                  "a node ignores and does not forward a block that conflicts with its head; "
                  "Sec. IV-A: the observed fork rate 1.69%; Sec. IV-B: the model, Eqs. 1 and 2; "
                  "Sec. IV-C: Eq. 3 (633.68 s, 11.37 s, 1.78%)",
        notes="The source is a measurement study of the live Bitcoin network with a model in one "
              "formula (Eq. 2): the chance of a fork is 1 − (1 − P_b)^U, U being the time "
              "integral of the share of nodes that have not yet received a block; it takes that "
              "share from its measurements and simulates nothing. The rules by which nodes find, "
              "relay, ignore and switch blocks are stated in its text and are implemented as "
              "stated: blocks are found at random with every node equally likely (the source's "
              "'simplifying assumption'); a new block extends the finder's head; a node takes a "
              "block as head only if it is higher than its head and then announces it to its "
              "neighbours; a block that is not higher is ignored and not forwarded. What the "
              "source does not state, and is chosen here (REGISTRY_ISSUES 18.C.2): the delay per "
              "link (one fixed value for all links; the source measures delays only end to end "
              "and reports that they depend on block size); that the announcement, request, "
              "transfer and check of a block are one delay; that a node which switches to a "
              "block on another branch has the blocks in between at once. Not implemented: "
              "transactions, block sizes, the changed client of Sec. V (a hub node can be had by "
              "giving a network with one), unequal computing power. Eq. 2 is checked exactly for "
              "the first block of a run, and against long runs; the published 1.78% is "
              "reproduced from the source's own 633.68 s and 11.37 s. The observed 1.69% is a "
              "measurement of the real network and is not something a run here can reproduce. "
              "The source's mean delay of 12.6 s (Sec. III-B) and the 11.37 s used in Eq. 3 are "
              "both said to come from the same histogram and differ; the source does not say "
              "why.",
    ),
    analytic=("block_fork_probability", "block_uninformed_time", "block_first_fork_probability"),
    verification=(
        _TB + "test_two_nodes_by_hand",
        _TB + "test_a_single_block_arrives_after_distance_times_delay",
        _TB + "test_first_height_fork_chance_is_exact[complete]",
        _TB + "test_first_height_fork_chance_is_exact[path]",
        _TB + "test_first_height_fork_chance_is_exact[star]",
        _TB + "test_first_height_fork_chance_is_exact[random-regular]",
        _TB + "test_equation_3_of_the_source",
        _TB + "test_fork_rate_of_a_long_run_matches_equation_2",
        _TB + "test_block_accounting_of_a_long_run",
        _TB + "test_matches_an_independent_implementation",
        _TB + "test_time_limit_and_refusals",
    ),
    notes="Time is continuous, in seconds if the block interval is given in seconds; Eq. 2 of the "
          "source counts the chance of a block per unit of time, so the block interval must be "
          "above 1. A run has no natural end and needs a time limit. One step of the display runs "
          "to the moment the next block is found; the series show the state just before that "
          "block. All nodes start on the same block. 'fork_rate' is the share of heights of the "
          "chain at which more than one block was found; 'predicted_fork_rate' is Eq. 2 with the "
          "run's own mean uninformed time (over the heights that have reached every node). On a "
          "network in several parts the parts build separate chains.",
)

PATH_VECTOR = ModelSpec(
    id="PM-299", name="Path-vector routing (stable paths)", engine="E1",
    summary="Every router has a ranked list of the paths to one destination that it is willing "
            "to use. Routers tell their neighbours which path they currently use, and each "
            "switches to the best-ranked path that its neighbours' announcements make available. "
            "Depending on the rankings, this settles on a stable set of paths, can settle on "
            "different ones, or goes round in circles for ever.",
    rule=PathVectorRule(instance="instance", paths="paths", schedule="schedule"),
    params=(
        ParamSpec(name="instance", symbol="S", source_symbol="S = (G, P, Λ)", kind="choice",
                  choices=("shortest-1", "shortest-2", "good-gadget", "naughty-gadget", "bad-gadget",
                           "disagree", "bad-backup", "custom"),
                  meaning="the routers, their links, permitted paths and rankings: one of the "
                          "source's named examples, or 'custom' (then the list 'paths' gives them)",
                  default="bad-gadget", default_origin="chosen",
                  default_reason="the source has no default instance; BAD GADGET (Fig. 2d) is its "
                                 "example of rankings that can never settle, the behaviour the "
                                 "registry row describes"),
        ParamSpec(name="paths", symbol="P, Λ", source_symbol="P^v, λ^v", kind="vector",
                  meaning="used only with instance 'custom': the permitted paths as node numbers, "
                          "one path after the other, separated by -1; every path runs from its "
                          "first node to the destination 0, and a node's paths are listed from "
                          "most to least preferred",
                  lower=-1.0, default=(1.0, 2.0, 0.0, -1.0, 1.0, 0.0, -1.0, 2.0, 1.0, 0.0, -1.0, 2.0, 0.0),
                  default_origin="chosen",
                  default_reason="a placeholder for the custom instance: the source's DISAGREE "
                                 "(Fig. 3a), node 1 preferring (1 2 0) to (1 0) and node 2 "
                                 "preferring (2 1 0) to (2 0)"),
        ParamSpec(name="schedule", symbol="σ", source_symbol="σ", kind="choice",
                  choices=("random", "round-robin"),
                  meaning="which waiting message is processed next: 'random' the oldest message "
                          "of a link drawn uniformly among the links that have messages waiting; "
                          "'round-robin' the links in a fixed cyclic order, one message each",
                  default="random", default_origin="chosen",
                  default_reason="the source lets the order of processing be any fair activation "
                                 "sequence (Sec. V-E) and fixes none; both choices here are fair"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/90.993304",
        implemented_from="Griffin, Shepherd, Wilfong, 'The Stable Paths Problem and Interdomain "
                         "Routing', IEEE/ACM Transactions on Networking 10(2), 232-243 (2002); "
                         "read as the published article (journal pages 232 to 243) in a copy on a "
                         "Princeton course reading list",
        url="https://www.cs.princeton.edu/~jrex/teaching/spring2005/reading/griffin02.pdf",
        read="sections",
        locations="Sec. III: the stable paths problem, permitted paths, ranking, choices, best, "
                  "stable assignments, Figs. 1 to 4 (SHORTEST 1 and 2, GOOD GADGET, NAUGHTY GADGET, "
                  "BAD GADGET, DISAGREE, BAD BACKUP) and their solutions; Sec. IV: the protocol "
                  "SPVP (Fig. 5), stable network states, Fig. 6; Sec. V-E: logical time, message "
                  "queues, the initial state induced by an assignment, activation sequences, "
                  "fairness, convergence, Theorem V.6",
        notes="Read: Secs. I, III, IV, V-B to V-F, VI and VII in full, with the figures and "
              "displayed formulas from the page images (the text layer drops the symbols). Read "
              "for their statements only: Sec. II (BGP route selection) and the NP-completeness "
              "proof of Sec. V-A. The copy is not the publisher's and not an author's; it is the "
              "typeset journal article. Neither the publisher's page nor an author's copy was "
              "fetched (the first author's publication page links to the ACM listing only). "
              "Implemented: the protocol SPVP of Fig. 5 on the seven named instances of Figs. 1 "
              "to 4 and on instances given as a list of ranked paths. The model takes no input "
              "network: an instance is its own graph, here the links used by at least one "
              "permitted path (a link that no permitted path uses could only carry messages that "
              "change nothing). The source ranks paths by a number and allows equal ranks for "
              "paths with the same next hop; here a ranking is the order of the list, so ranks "
              "are never equal. The start is the state induced by the empty assignment (Sec. "
              "V-E): it is the one induced state that is consistent in the source's sense. The "
              "order in which waiting messages are processed is left to an arbitrary fair "
              "sequence by the source; the two orders offered are our choice (REGISTRY_ISSUES "
              "18.C.3). The registry calls the model deterministic; with the 'round-robin' "
              "order it is, with 'random' the order is drawn. Not implemented: the dispute wheel "
              "test, link failures (Sec. V-F; BAD BACKUP and BAD GADGET are the source's pair), "
              "the cost functions of Sec. VI, and the translation from BGP policies (Sec. II). "
              "The source has no simulations; its figures (the solutions of every named "
              "instance, the oscillation of Fig. 6) are reproduced. Measured here, not stated in "
              "the source: from the empty start DISAGREE settles in 70 of 200 runs with the "
              "'random' order (always after 10 messages) and cycles for ever in the others and "
              "under 'round-robin'; NAUGHTY GADGET settled in all 200 'random' runs (after up to "
              "13112 messages) and cycles for ever under 'round-robin'.",
    ),
    analytic=("stable_paths_solutions",),
    verification=(
        _TV + "test_stable_assignments_are_those_of_the_figures",
        _TV + "test_figure_6_is_a_sequence_of_best_responses",
        _TV + "test_protocol_reaches_the_unique_solution[shortest-1]",
        _TV + "test_protocol_reaches_the_unique_solution[shortest-2]",
        _TV + "test_protocol_reaches_the_unique_solution[good-gadget]",
        _TV + "test_protocol_reaches_the_unique_solution[bad-backup]",
        _TV + "test_disagree_reaches_either_solution",
        _TV + "test_bad_gadget_never_settles",
        _TV + "test_naughty_gadget_settles_only_on_its_solution_and_can_cycle",
        _TV + "test_a_settled_state_is_a_stable_assignment",
        _TV + "test_first_steps_by_hand",
        _TV + "test_custom_instances_and_refusals",
    ),
    notes="Time counts messages processed (the source's logical time). There is no free initial "
          "condition. A run ends by itself ('absorbed') when no message is waiting; rankings "
          "without a stable assignment never get there and stop at the step limit (100000 "
          "messages unless another limit is given). 'n_stable_assignments' is found by trying "
          "every assignment and is -1 when there are more than a million to try. Node values: "
          "'path_rank' (1 for the most preferred path, 0 for no path), 'next_hop' and "
          "'path_length'.",
)

PROTOCOLS_SPECS: tuple[ModelSpec, ...] = (PUSH_SUM, BLOCK_PROPAGATION, PATH_VECTOR)
