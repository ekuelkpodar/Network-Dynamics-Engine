"""Specification of distributed asynchronous shortest paths (PM-300, engine
E3), and the reasons why signed consensus (PM-110) and the Kalman consensus
filter (PM-297) are blocked.  Added to :data:`unde.models.catalogue.SPECS`
and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import DistributedShortestPathRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_batch16_bellman_ford.py::"

BELLMAN_FORD = ModelSpec(
    id="PM-300", name="Distributed Bellman-Ford", engine="E3",
    summary="Every node keeps an estimate of its distance to one destination and the last "
            "estimate it heard from each neighbour. Again and again, in any order, nodes tell "
            "their neighbours their estimate and reset their own to the best of (link length + "
            "neighbour's estimate). Whatever the order and almost whatever the starting "
            "estimates, all nodes end with their true shortest distance, after finitely many "
            "steps.",
    rule=DistributedShortestPathRule(destination="destination", order="order", start="start"),
    params=(
        ParamSpec(name="destination", symbol="1", source_symbol="node 1",
                  meaning="the node to which all others compute their shortest distance (nodes "
                          "are numbered from 0)",
                  lower=0.0, default=0.0, default_origin="source",
                  default_reason="Example 1: shortest distances 'to node 1', the first node; nodes "
                                 "are numbered from 0 here, so the first node is node 0"),
        ParamSpec(name="order", symbol="t", source_symbol="computation and transmission intervals",
                  kind="choice", choices=("synchronous", "random"),
                  meaning="the order of events within a round, in which every link transmits once "
                          "and every node computes once: 'synchronous' all transmissions first, "
                          "then all computations; 'random' all these events in a random order",
                  default="synchronous", default_origin="chosen",
                  default_reason="the source allows any timing that satisfies its Assumption 1 "
                                 "(Sec. III) and names none; both choices here satisfy it. "
                                 "'synchronous' is the default because a round then applies the "
                                 "mapping T of Eq. 4 once, the centralised iteration the source "
                                 "compares with, and the run is deterministic as the registry row "
                                 "says"),
        ParamSpec(name="start", symbol="J⁰", source_symbol="J^0_ij", kind="choice",
                  choices=("infinite", "zero"),
                  meaning="the estimates and buffers at the start: 'infinite' everything infinite "
                          "except the destination's 0; 'zero' everything 0",
                  default="infinite", default_origin="chosen",
                  default_reason="the source allows any start between its lower function (0 "
                                 "everywhere, Eq. 17a) and its upper function (infinite except 0 at "
                                 "the destination, Eq. 17b), Eq. 20; these two are offered. The "
                                 "upper one is the default because from it the estimates are final "
                                 "after at most n rounds (proof of Proposition 2)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tac.1982.1102980",
        implemented_from="Bertsekas, 'Distributed Dynamic Programming', IEEE Transactions on "
                         "Automatic Control AC-27(3), 610-616 (1982); read in full as the scan of "
                         "the published article on the author's MIT page (text layer for the "
                         "prose, page images for the equations)",
        url="https://web.mit.edu/dimitrib/www/DistDP.pdf", read="full",
        locations="Sec. II: Eqs. 1-5 (the mapping T and its fixed point), Example 1 with Eqs. "
                  "6-8 (shortest paths); Sec. III: nodes, buffers, the three node states, "
                  "Assumption 1, the update rules 1) to 3) with Eqs. 12-14, Assumption 2 and "
                  "Eqs. 15-19 (17a, 17b for shortest paths); Sec. IV: Proposition 1 with Eqs. "
                  "20-30, Proposition 2 (finite time), Proposition 3 (the minimising choice); "
                  "Sec. V",
        notes="The copy is the published article as scanned from the journal (it carries the "
              "journal's page numbers 610-616); its text layer is poor, so the equations were "
              "read from the page images. The publisher's page was not requested (no open copy "
              "is listed there). Implemented: the source's algorithm for its Example 1, shortest "
              "paths to one destination, with one state per node (the source lets a node hold "
              "several states; in Example 1 each node holds one). A link from i to j means i may "
              "route through j; an undirected link counts in both directions. Link lengths are "
              "the link weights (1 per link on a network without weights) and must be positive, "
              "as in the source. Chosen here, because the source leaves the timing free: time "
              "is counted in rounds; in a round every link transmits once and every node "
              "computes once, so that Assumption 1 holds with P equal to two rounds; "
              "computations and transmissions are instantaneous and never overlap. A run ends "
              "('absorbed') when every buffer holds its neighbour's current estimate and no "
              "computation would change an estimate (the source has no stopping rule; "
              "Proposition 2 says such a time exists). The source assumes that every node has "
              "a path to the destination. Without that assumption (our extension of the "
              "reading, not the source's): from the start 'infinite' a node with no path keeps "
              "an infinite estimate and the run ends; from the start 'zero' the estimates of "
              "such nodes grow for ever (counting to infinity) and the run stops at the step "
              "limit. Not implemented: the general dynamic programming problems of Examples 2 "
              "and 3 (stochastic optimal control), starts strictly between the two extremes, "
              "computations and transmissions that take time or overlap, link lengths that "
              "change during a run, and temporal networks, which the registry also names and "
              "the source does not define. The registry files the model as 'continuous state, "
              "discrete time, deterministic': with the order 'random' a run depends on the "
              "seed. The source has no simulations and prints no numbers: no published value "
              "could be compared; its statements (Propositions 1 to 3, Eq. 21, the proof of "
              "Proposition 2 and the remark that the number of iterations from the lower start "
              "depends on the link lengths) are what the tests check.",
    ),
    analytic=("shortest_distances_to", "bellman_ford_iterate", "bellman_ford_rounds"),
    verification=(
        _T + "test_three_rounds_by_hand",
        _T + "test_events_by_hand_in_a_chosen_order",
        _T + "test_final_estimates_are_the_shortest_distances[synchronous-infinite]",
        _T + "test_final_estimates_are_the_shortest_distances[synchronous-zero]",
        _T + "test_final_estimates_are_the_shortest_distances[random-infinite]",
        _T + "test_final_estimates_are_the_shortest_distances[random-zero]",
        _T + "test_round_k_from_infinity_is_the_shortest_path_of_at_most_k_links",
        _T + "test_round_k_from_zero_is_the_shortest_walk_of_k_links",
        _T + "test_estimates_stay_between_the_two_extreme_runs",
        _T + "test_rounds_from_zero_depend_on_the_link_lengths[10.0-1.0]",
        _T + "test_rounds_from_zero_depend_on_the_link_lengths[10.0-0.5]",
        _T + "test_rounds_from_zero_depend_on_the_link_lengths[3.0-1.0]",
        _T + "test_rounds_from_zero_depend_on_the_link_lengths[100.0-0.25]",
        _T + "test_next_hops_form_shortest_paths",
        _T + "test_nodes_without_a_path_and_refusals",
    ),
)

CONTROL_SPECS: tuple[ModelSpec, ...] = (BELLMAN_FORD,)

BLOCKED_CONTROL: dict[str, str] = {
    "PM-110": "Signed consensus: the registry's source is Altafini, 'Consensus Problems on "
              "Networks With Antagonistic Interactions', IEEE Transactions on Automatic Control "
              "58(4), 935-946 (2013), doi 10.1109/TAC.2012.2224251. No copy could be read. "
              "OpenAlex and Semantic Scholar list the article as closed; the repository record "
              "at SISSA (iris.sissa.it, handle 20.500.11767/30106) has no file; the paper is not "
              "on arXiv. The author's own copy exists at users.isy.liu.se (and people.isy.liu.se) "
              "under /en/rt/claal20/Publications/bipartite_consensus.pdf, but that host is "
              "outside the network domains allowed to the build session (the proxy answered 502 "
              "and the name did not resolve); nothing was tried to get round that. The papers "
              "a search returned are later papers that describe the model (different papers, not "
              "approved as sources). Nothing was implemented; see REGISTRY_ISSUES 19.C.2.",
    "PM-297": "Kalman consensus filter: the registry's source is Olfati-Saber, 'Distributed "
              "Kalman Filtering for Sensor Networks', Proc. 46th IEEE Conference on Decision and "
              "Control (2007), 5492-5498, doi 10.1109/CDC.2007.4434303. No copy could be read. "
              "OpenAlex, Semantic Scholar and CORE list the paper as closed with no repository "
              "copy; the author's former pages at Dartmouth answered 'not found' for every "
              "address tried, and CiteSeerX could not be reached. What a search returned are "
              "the author's 2005 conference paper ('Distributed Kalman Filter with Embedded "
              "Consensus Filters'), a book chapter, lecture slides about the paper, and later "
              "papers: different texts, not approved as sources. Nothing was implemented; see "
              "REGISTRY_ISSUES 19.C.3.",
}
