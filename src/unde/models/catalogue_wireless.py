"""Specifications of backpressure scheduling (PM-157, engine E9), random
access to a shared channel (PM-281, engine E1) and belief propagation on
trees (PM-289, engine E4).  Added to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    BackpressureRule,
    BeliefPropagationRule,
    ModelSpec,
    ParamSpec,
    RandomAccessRule,
    SourceRef,
)

_TB = "tests/verification/test_batch17_backpressure.py::"
_TA = "tests/verification/test_batch17_aloha.py::"
_TP = "tests/verification/test_batch17_beliefs.py::"

_NO_VALUE = "the source has no numerical example and prints no value; chosen here: "

BACKPRESSURE = ModelSpec(
    id="PM-157", name="Backpressure routing", engine="E9",
    summary="Packets for a destination wait in queues at the nodes; links move them. In every "
            "time slot each link is weighed by the largest difference between the queue at its "
            "start and the queue at its end, and the heaviest set of links that may be on "
            "together is switched on. No routes are fixed: packets flow from long queues to "
            "short ones. The source proves that this keeps the queues bounded for every load "
            "that any schedule could handle.",
    rule=BackpressureRule(arrival_rate="arrival_rate", service_probability="service_probability",
                          destinations="destinations", sources="sources", constraint="constraint"),
    params=(
        ParamSpec(name="arrival_rate", symbol="a", source_symbol="a_lj", lower=0.0,
                  unit="packets per slot",
                  meaning="mean number of new packets per slot at each source node, for each "
                          "destination (a Poisson number)",
                  default=0.005, default_origin="chosen",
                  default_reason=_NO_VALUE + "0.005. With one destination and the constraint "
                                 "'matching' the destination can receive at most one packet per "
                                 "slot, so with every node a source the load must stay below 1 / "
                                 "(number of nodes - 1); 0.005 is below that for networks of up to "
                                 "200 nodes"),
        ParamSpec(name="service_probability", symbol="m", source_symbol="m_i", lower=0.0, upper=1.0,
                  meaning="probability that a packet served by a link in a slot gets across (it "
                          "stays in its queue otherwise); the same for every link",
                  default=1.0, default_origin="chosen",
                  default_reason="the source lets every link have its own m_i and prints no value; "
                                 "chosen here: 1 for all links, the case its Sec. IV studies "
                                 "('M_i(t) = 1 a.s.')"),
        ParamSpec(name="destinations", symbol="V_j", source_symbol="V_j", kind="vector", lower=0.0,
                  meaning="the destination node of each class of packets: one class per entry "
                          "(nodes are numbered from 0)",
                  default=(0.0,), default_origin="chosen",
                  default_reason=_NO_VALUE + "one class, bound for node 0"),
        ParamSpec(name="sources", symbol="l", source_symbol="l (queues with a_lj > 0)", kind="vector",
                  lower=-1.0,
                  meaning="the nodes at which new packets arrive; -1 alone means every node",
                  default=(-1.0,), default_origin="chosen",
                  default_reason=_NO_VALUE + "every node (the source allows arrivals at any node)"),
        ParamSpec(name="constraint", symbol="S", source_symbol="S", kind="choice",
                  choices=("matching", "none"),
                  meaning="which links may be on in the same slot: 'matching' no two links that "
                          "share a node; 'none' any set of links",
                  default="matching", default_origin="chosen",
                  default_reason="the source allows any constraint set closed under taking "
                                 "subsets. 'matching' is its radio network in which secondary "
                                 "interference is tolerated (Sec. V.A: 'any such set is a matching "
                                 "of graph G'), the registry's subject; 'none' is the set of all "
                                 "subsets"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/9.182479",
        implemented_from="Tassiulas, Ephremides, 'Stability Properties of Constrained Queueing "
                         "Systems and Scheduling Policies for Maximum Throughput in Multihop Radio "
                         "Networks', IEEE Transactions on Automatic Control 37(12), 1936-1948 "
                         "(1992); read in full as the published article deposited by the authors' "
                         "institution (University of Maryland, DRUM, technical report cover CSHCN "
                         "TR 92-3 / ISR TR 92-129 followed by the journal pages), from the page "
                         "images (the file has no text layer)",
        url="http://hdl.handle.net/1903/5346", read="full",
        locations="Sec. II: nodes, links as servers, origin q(i) and destination h(i) of a link, "
                  "classes and their destination sets V_j, activation sets, assumption C.1, "
                  "Sec. II.A with Eq. (2.1) (queue dynamics, service variables M_i(t), arrivals "
                  "A_lj(t), routing matrix R^j) and assumption C.2; Sec. III.B: the policy pi_0, "
                  "Stages 1 to 3 (the weights D_ij(t), the maximum weighted activation vector, the "
                  "multiclass activation vector E(t)) and Eq. (3.4); Sec. III.C-D: the region C', "
                  "Lemmas 3.1-3.3, Theorem 3.2; Sec. IV: Theorem 4.1; Sec. V.A: radio networks, "
                  "the two conflict constraints, transmission sets as matchings",
        notes="The policy is stated in full; the model is the source's constrained queueing "
              "system under its policy pi_0. Restrictions of this implementation: every class has "
              "one destination node (the source allows a set of nodes per class); the service "
              "probability is the same for all links; arrivals are Poisson and equal at all source "
              "nodes (the source asks only for independent, identically distributed arrivals with "
              "finite second moments); the constraint sets offered are the matchings of the "
              "network and the set of all link sets. Not implemented: the radio network without "
              "secondary interference tolerance (the source's first-named constraint, whose "
              "scheduling problem it calls NP-hard), the database and parallel-processing systems "
              "of Sec. V.B-C, and temporal networks, which the registry names and the source does "
              "not define. Stage 3 is taken literally: a chosen link is switched on only if the "
              "queue it serves holds more packets of its class than there are links leaving its "
              "node, so a few packets always stay behind at every node. Settled here because the "
              "source says 'arbitrarily' or is silent: among classes of equal weight a link takes "
              "the first; links of weight 0 are left out of the chosen set (the source allows any "
              "set of largest weight); ties between sets of equal weight are broken by the "
              "matching routine; an undirected link is two servers, one per direction; the "
              "network starts empty. The source has no simulations and no numbers. Checked: the "
              "three stages by hand, the chosen set against all matchings, a single queue against "
              "its exact Markov chain, and the boundary of the stability region (Theorem 3.2 and "
              "Theorem 4.1) on a two-hop line, where it is one half of the service probability "
              "under 'matching' and the service probability itself under 'none'. The registry "
              "files the model as 'Either' random or deterministic: here arrivals and service are "
              "random.",
    ),
    analytic=("backpressure_node_load",),
    verification=(
        _TB + "test_weights_classes_and_switching_by_hand",
        _TB + "test_chosen_links_are_a_heaviest_matching",
        _TB + "test_single_queue_matches_its_exact_markov_chain",
        _TB + "test_two_hop_line_is_stable_exactly_below_its_capacity",
        _TB + "test_packets_are_conserved_and_delivered_with_several_destinations",
        _TB + "test_refusals",
    ),
    notes="The process has no end of its own, so a run needs a time limit (in slots). With the "
          "constraint 'matching' a maximum-weight matching is computed in every slot, which "
          "limits the network to 400 nodes.",
)

ALOHA = ModelSpec(
    id="PM-281", name="ALOHA random access (unslotted)", engine="E1",
    summary="Many users share one radio channel without any coordination. Each sends a packet "
            "whenever it has one. Two packets that overlap in time destroy each other and are "
            "sent again after a random delay. At light load almost everything gets through; as "
            "the load grows, repeats cause more repeats, and above about 18 per cent use of the "
            "channel it clogs up with repeated packets.",
    rule=RandomAccessRule(users="users", message_rate="message_rate", packet_duration="packet_duration",
                          retransmission_spread="retransmission_spread"),
    params=(
        ParamSpec(name="users", symbol="k", source_symbol="k", lower=1.0,
                  meaning="number of active users (a whole number)",
                  default=162.0, default_origin="chosen",
                  default_reason="the source gives only the largest number the channel supports, "
                                 "k_max = 324 (its Eq. 3); chosen here: half of it, a channel "
                                 "utilization of 0.092, inside the range (below 0.15) where the "
                                 "source reports that simulations agree with its analysis"),
        ParamSpec(name="message_rate", symbol="λ", source_symbol="λ", lower=0.0, unit="per second",
                  meaning="rate at which each active user produces new packets",
                  default=1.0 / 60.0, default_origin="source",
                  default_reason="'A conservative estimate of λ would be 1/60 (seconds)^-1' (last "
                                 "section, above Eq. 3)"),
        ParamSpec(name="packet_duration", symbol="τ", source_symbol="τ", lower=0.0, unit="seconds",
                  meaning="duration of every packet",
                  default=0.034, default_origin="source",
                  default_reason="'τ will be equal to about 34 milliseconds' (section THE ALOHA "
                                 "SYSTEM; used again above Eq. 3)"),
        ParamSpec(name="retransmission_spread", symbol="D", lower=0.0, unit="packet durations",
                  meaning="a lost packet is sent again after a random delay, uniform between 0 and "
                          "this many packet durations, counted from its end",
                  default=200.0, default_origin="chosen",
                  default_reason="the source gives no delay and no distribution: it says only that "
                                 "the delays of two colliding consoles must differ, and that its "
                                 "analysis holds 'if the retransmission delay is large compared to "
                                 "τ'. Chosen here: uniform delays up to 200 packet durations (6.8 "
                                 "seconds), large compared to τ; see REGISTRY_ISSUES 20.C.2 for "
                                 "what was measured with other values"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/1478462.1478502",
        implemented_from="Abramson, 'THE ALOHA SYSTEM - Another alternative for computer "
                         "communications', Proc. AFIPS Fall Joint Computer Conference 37, 281-285 "
                         "(1970); read in full as a scan of the published proceedings pages "
                         "(281-285) held on a university course page",
        url="https://people.eecs.berkeley.edu/~pister/290Q/Papers/MAC%20protocols/ALOHA%20abramson%201970.pdf",
        read="full",
        locations="Section THE ALOHA SYSTEM: packets of fixed length, error detection, "
                  "acknowledgment, retransmission 'until a successful transmission and "
                  "acknowledgment occurs', Fig. 2, the assumption that overlapping packets are both "
                  "lost, the footnote on different retransmission delays, τ = 34 milliseconds; "
                  "section RANDOM ACCESS RADIO COMMUNICATIONS: k active users of rate λ, r = kλ, "
                  "channel utilization rτ, channel traffic Rτ, the exponential assumption, Eqs. "
                  "(1) and (2), Fig. 3; last section: the maximum 1/2e, k_max and Eq. (3), λ = 1/60 "
                  "per second, the two simulations and the range of agreement",
        notes="The copy is a scan of the proceedings pages on a course page of the University of "
              "California, Berkeley (not the publisher's file, which answered 403 to a plain "
              "request, and not the author's technical report B70-1, whose archive also answered "
              "403); all five pages were read from its text layer. REGISTRY AGAINST SOURCE: the "
              "registry calls the row 'Slotted ALOHA', files it as discrete in time and names a "
              "'retransmission probability'. The source it cites has no slots and no "
              "retransmission probability: users transmit 'in a completely unsynchronized (from "
              "one user to another) manner', a packet is vulnerable for two packet durations, and "
              "the capacity is 1/2e, not the 1/e of the slotted protocol (which was proposed "
              "later, by others). The source is clear, so it is what was implemented: unslotted "
              "ALOHA in continuous time; see REGISTRY_ISSUES 20.C.2. Chosen here, the source being "
              "silent: (1) new packets form a Poisson process of rate kλ (the source gives each "
              "user an 'average rate' λ and no law; its analysis assumes exponential gaps between "
              "all packet starts); (2) a lost packet is sent again after a delay uniform on [0, D "
              "τ) from its own end, drawn independently every time; the fixed wait for the "
              "acknowledgment is not modelled (it would add a constant to every delay); (3) users "
              "are not followed one by one: a user goes on producing new packets while an earlier "
              "one waits to be repeated, as in the source's own accounting r = kλ; (4) the "
              "defaults for k and D. Noise errors, which the source expects to be unimportant, "
              "are not modelled. The registry also claims a static network; the source has none "
              "(all consoles reach one receiver) and none is used. MISPRINT in the source: it "
              "prints the maximum 1/2e as 0.186; 1/(2e) is 0.1839 (its own k_max = 324 follows "
              "from 0.1839). Checked: collisions by hand, the exact delivered share exp(-2G) of a "
              "Poisson stream, conservation of packets, Eq. (2) between measured traffic and "
              "measured utilization, the collapse above 1/2e, and the source's numbers 1/2e and "
              "324.",
    ),
    analytic=("aloha_utilization", "aloha_capacity", "aloha_max_users", "aloha_traffic"),
    verification=(
        _TA + "test_collisions_by_hand",
        _TA + "test_packets_are_conserved",
        _TA + "test_poisson_stream_delivers_the_share_exp_minus_2g",
        _TA + "test_utilization_follows_equation_2",
        _TA + "test_channel_collapses_above_one_over_2e",
        _TA + "test_numbers_printed_in_the_source",
    ),
    notes="There is no network: all users send to one receiver. The process has no end of its "
          "own, so a run needs a time limit (in seconds). One step of the engine is 1000 packet "
          "durations. A run stops with 'size-limit' when more than 20000 packets wait to be sent "
          "again. The scalars named 'late' are taken over the second half of the run.",
)

BELIEFS = ModelSpec(
    id="PM-289", name="Belief propagation", engine="E4",
    summary="Variables sit on the nodes of a tree; each link says how likely the values of the "
            "child are given the value of the parent. When evidence arrives at some nodes, "
            "every node repeatedly combines the messages of its neighbours into its own belief "
            "and tells each neighbour what it has learnt from the others. After as many steps as "
            "the longest path, nothing changes any more and every node holds the exact "
            "probability of its values given all the evidence.",
    rule=BeliefPropagationRule(prior="prior", link_matrix="link_matrix", evidence="evidence", root="root",
                               schedule="schedule"),
    params=(
        ParamSpec(name="prior", symbol="π(root)", source_symbol="π(root)", kind="vector", lower=0.0,
                  upper=1.0,
                  meaning="prior probabilities of the values of the root variable; their number is "
                          "the number of values of every variable",
                  default=(0.8, 0.1, 0.1), default_origin="source",
                  default_reason="Example 2.2: 'our belief in the identity of the killer amounts to "
                                 "π(A) = (0.8, 0.1, 0.1)'"),
        ParamSpec(name="link_matrix", symbol="M", source_symbol="M(B|A)", kind="vector", lower=0.0,
                  upper=1.0,
                  meaning="conditional probabilities on a link, row by row: entry [i][j] is the "
                          "probability that the child has value i when the parent has value j. "
                          "One matrix for all links, or one matrix per link (links in the order of "
                          "their child nodes)",
                  default=(0.8, 0.1, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1, 0.8), default_origin="source",
                  default_reason="Example 2.1: P(B_j | A_i) = 0.80 if i = j and 0.10 otherwise, used "
                                 "on every link here"),
        ParamSpec(name="evidence", symbol="λ", source_symbol="λ_C(B)", kind="vector", lower=0.0,
                  meaning="the evidence given to each starting node: how likely the observation "
                          "is under each value of that node (need not add up to 1; a single 1 "
                          "among zeros means the value was observed for certain)",
                  default=(0.8, 0.6, 0.5), default_origin="source",
                  default_reason="Examples 2.1 and 2.2: the laboratory report P(C_observed | B) = "
                                 "(0.80, 0.60, 0.50)"),
        ParamSpec(name="root", symbol="root", lower=0.0,
                  meaning="the root of the tree on a network without directions (links then point "
                          "away from it); ignored on a directed network, whose root is the node "
                          "without an incoming link",
                  default=0.0, default_origin="chosen",
                  default_reason="the source's trees are directed and so have their root; for "
                                 "networks without directions the first node, 0, is chosen here"),
        ParamSpec(name="schedule", symbol="schedule", kind="choice", choices=("parallel", "random"),
                  meaning="the order of updates: 'parallel' all nodes at once in every step; "
                          "'random' all nodes once per step, one after another in a random order",
                  default="parallel", default_origin="chosen",
                  default_reason="the source lets the nodes be activated in any way ('by a clock or "
                                 "at random', Sec. 2.2.4) and describes simultaneous processors "
                                 "(Sec. 2.2.3, Fig. 4); 'parallel' is that picture and makes the "
                                 "run deterministic, as the registry row says"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0004-3702(86)90072-x",
        implemented_from="Pearl, 'Fusion, Propagation, and Structuring in Belief Networks', "
                         "Artificial Intelligence 29, 241-288 (1986); read as the reprint of the "
                         "published article on the author's own site (UCLA Cognitive Systems "
                         "Laboratory, Technical Report R-42, September 1986: the journal pages "
                         "under a report cover)",
        url="https://ftp.cs.ucla.edu/pub/stat_ser/r42-reprint.pdf", read="full",
        locations="Sec. 1 (belief networks, separation); Sec. 2.1; Sec. 2.2: link matrices "
                  "M(B|A), Examples 2.1 and 2.2, Eqs. (1)-(13), the propagation scheme Steps 1-6, "
                  "the four kinds of boundary nodes (anticipatory, data, dummy, root), Fig. 3, "
                  "Sec. 2.2.3 with Fig. 4, Sec. 2.2.4 (properties); Sec. 2.3 with Eqs. (14)-(22) "
                  "and Appendix A (several parents; read, not implemented); Sec. 2.4",
        notes="The whole article was read (the text layer for the prose; page images for Eqs. "
              "21-22, Example 2.2 and Figs. 3-4, which the text layer garbles). Sec. 3 and "
              "Appendix B (building a tree from data) are a different task and nothing of them is "
              "implemented. Implemented: Sec. 2.2, "
              "propagation in trees, where every node has one parent. NOT implemented: Sec. 2.3, "
              "singly connected networks in which a node has several parents; they need a table "
              "P(A | B, C) per node, for which the parameter form used here has no place. A "
              "network in which a node has two parents is refused. Hypergraphs, which the "
              "registry also claims, are not used (the source remarks that a node with several "
              "parents is a hyperedge; that is the unimplemented Sec. 2.3). Evidence enters as "
              "the source's virtual evidence (a dummy child that posts one lambda message); "
              "specific evidence is the special case of a single 1. Chosen here: every starting "
              "node receives the same evidence vector; the parameter gives one link matrix for "
              "all links or one per link; the root of an undirected tree; the two schedules; the "
              "run starts from the equilibrium without evidence (the source's Fig. 4a) and ends "
              "with the first step in which no message changes. Pi messages are normalised and "
              "lambda messages are not, as in the source, except that a lambda message whose "
              "largest entry falls below 1e-200 is rescaled (the source notes that only beliefs "
              "need normalising). INCONSISTENCY in the source's Example 2.2: after the alibi "
              "evidence it prints BEL(A) = (0.404, 0.333, 0.263) and BEL(B) = (0.423, 0.326, "
              "0.251). Its own rules, and the exact posterior by enumeration, give BEL(A) = "
              "(0.343, 0.349, 0.309) and BEL(B) = (0.384, 0.336, 0.280). The printed BEL(A) is "
              "what one gets by multiplying lambda(A) with the previous BEL(A) instead of pi(A), "
              "counting the laboratory report twice; the printed BEL(B) uses pi(B) = (0.334, "
              "0.343, 0.317), not the (0.30, 0.35, 0.35) printed two lines above it. All other "
              "numbers of Secs. 2.2.1 and 2.2.2 are reproduced; see REGISTRY_ISSUES 20.C.3. The "
              "registry files the model as deterministic: true for the schedule 'parallel' with "
              "listed starting nodes.",
    ),
    analytic=("belief_marginals_by_enumeration",),
    verification=(
        _TP + "test_fusion_numbers_of_section_2_2_1",
        _TP + "test_example_2_2_up_to_the_laboratory_report",
        _TP + "test_example_2_2_after_the_alibi",
        _TP + "test_beliefs_are_the_exact_posteriors[parallel]",
        _TP + "test_beliefs_are_the_exact_posteriors[random]",
        _TP + "test_time_to_equilibrium_is_the_longest_path_from_the_evidence",
        _TP + "test_final_beliefs_do_not_depend_on_the_schedule",
        _TP + "test_networks_that_are_not_trees_are_refused",
    ),
    notes="The network must be a tree. The starting nodes are the nodes that receive the "
          "evidence. A run ends by itself; no time limit is needed. Node values belief_0, "
          "belief_1, ... are the final probabilities of the values.",
)

WIRELESS_SPECS: tuple[ModelSpec, ...] = (BACKPRESSURE, ALOHA, BELIEFS)
