"""Specification of the distributed minimum spanning tree algorithm of
batch B11 (PM-561, engine E10).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DistributedMstRule, ModelSpec, SourceRef
from ._b11 import p, wiring

_T = "tests/verification/test_b11_ghs.py::"
_R = wiring("nodes", "mean_degree", "max_delay")

GHS = ModelSpec(
    id="PM-561", name="Distributed minimum spanning tree (GHS)", engine="E10",
    summary="How computers in a network can agree on the cheapest set of links that "
            "connects them all, with no one in charge and each knowing only the cost of its "
            "own links. Groups of nodes already joined, called fragments, each find their "
            "cheapest link to the outside by asking around, and merge across it. Fragments "
            "carry levels that rise only when two of the same level merge, so no node takes "
            "part in more than log2 N rounds, and the number of messages stays below "
            "5 N log2 N + 2 E.",
    rule=DistributedMstRule(**_R),
    variants={"single_start": DistributedMstRule(**_R, single_start=True)},
    substrates=("none",),
    params=(
        p("nodes", "N", "number of nodes", 200.0,
          "two hundred, large enough for several fragment levels; the source gives no "
          "simulations", lower=2.0, upper=1e5),
        p("mean_degree", "k", "mean number of links per node (a random connected graph)",
          6.0, "six, so the graph has many more links than the tree", lower=1.0,
          upper=1e4),
        p("max_delay", "tau", "largest delay of a message, in time units", 1.0,
          "one, the time unit of the source's time bound", origin="source", lower=1e-6,
          upper=1e6),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/357195.357200",
        implemented_from="R. G. Gallager, P. A. Humblet and P. M. Spira, 'A distributed "
                         "algorithm for minimum-weight spanning trees', ACM Trans. Program. "
                         "Lang. Syst. 5 (1983) 66-77",
        url="https://doi.org/10.1145/357195.357200",
        read="full",
        locations="Sections 2-5 for fragments, levels and the merging rules, Section 6 for "
                  "the message bound 5 N log2 N + 2 E and the time bound 5 N log2 N, the "
                  "Appendix for the algorithm as executed at each node, responses (1)-(12)",
        substitute=False,
        notes="The copy read is a course copy of the published article (University of "
              "Washington). Reproduced: the appendix's algorithm, run asynchronously with "
              "random delays, always ends with every node halted around the true minimum "
              "spanning tree; fragment levels never exceed log2 N; the message count stays "
              "under 5 N log2 N + 2 E and the completion time under 5 N log2 N when all "
              "nodes wake at once; and the algorithm also completes when a single node "
              "wakes up and the rest are woken by its messages. Not built: the worst-case "
              "graphs of Figs. 2-3.",
    ),
    analytic=("ghs_message_bound", "ghs_time_bound", "ghs_level_bound", "message_bits"),
    verification=(
        _T + "test_the_algorithm_finds_the_minimum_spanning_tree",
        _T + "test_messages_stay_under_5n_log_n_plus_2e",
        _T + "test_levels_and_time_stay_within_the_bounds",
        _T + "test_one_node_can_start_it",
    ),
)

GHS_SPECS = (GHS,)
