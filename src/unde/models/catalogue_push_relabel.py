"""Specification of the push-relabel maximum-flow algorithm of batch B14 (PM-536, engine E8).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, PushRelabelRule, SourceRef
from ._b14 import p, wiring

_T = "tests/verification/test_b14_push_relabel.py::"
_R = wiring("source", "sink", "max_capacity", "capacity_seed")

PUSH_RELABEL = ModelSpec(
    id="PM-536", name="Push-relabel flow", engine="E8",
    summary="Water is poured into a network of pipes at the source faster than it can drain. "
            "Every junction holds its overflow and pushes it on to a neighbour that looks "
            "closer to the sink, judged by a height label; a junction that cannot push "
            "anywhere is raised just above its lowest open neighbour. Overflow that cannot "
            "reach the sink climbs until it runs back to the source. When no junction holds "
            "overflow, the flow arriving at the sink is the largest the pipes can carry.",
    rule=PushRelabelRule(**_R),
    variants={
        "highest_label": PushRelabelRule(**_R, selection="highest"),
        "generic": PushRelabelRule(**_R, selection="generic"),
        "exact_labels": PushRelabelRule(**_R, labels="exact"),
        "discharge_fully": PushRelabelRule(**_R, discharge="until_inactive"),
        "min_cut_only": PushRelabelRule(**_R, min_cut_only=True),
    },
    substrates=("static",),
    params=(
        p("source", "s", "node where the flow starts", 0.0, "node 0", upper=1e9),
        p("sink", "t", "node where the flow ends (-1: the last node)", -1.0, "the last node",
          lower=-1.0, upper=1e9),
        p("max_capacity", "U", "on a graph without weights, edge capacities are whole numbers "
          "drawn evenly from 1..U (0: every capacity is 1); weights, when present, are the "
          "capacities", 10.0, "ten, so capacities differ and cuts are not just edge counts",
          upper=1e9),
        p("capacity_seed", "seed_c", "seed of the random capacities (the same for every run, so "
          "that runs on one graph solve one network)", 1.0, "one", upper=1e9),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/48014.61051",
        implemented_from="A. V. Goldberg and R. E. Tarjan, 'A new approach to the maximum-flow "
                         "problem', J. ACM 35 (1988) 921-940",
        url="https://doi.org/10.1145/48014.61051",
        read="full",
        locations="Section 2 (flows, preflows, residual graph, valid labelings, Figures 1-2 push "
                  "and relabel, Lemma 2.1, the exact initial labeling), Section 3 (Lemmas "
                  "3.1-3.10, Theorems 3.4 and 3.11, the minimum-cut variant), Section 4 (current "
                  "edges, Figure 3 push/relabel, Figure 4 discharge, FIFO passes, Lemma 4.3, "
                  "Corollary 4.4, the maximum-distance method)",
        substitute=False,
        notes="Read from a course copy of the published article (Princeton COS 521 handout, "
              "the journal's typeset pages 921-940). Sections 5-6 (dynamic trees, parallel and "
              "distributed versions) are not implemented. Random capacities on unweighted "
              "graphs are a choice made here; the paper takes any positive capacities.",
    ),
    analytic=("pr_label_bound", "pr_relabel_bound", "pr_saturating_bound",
              "pr_nonsaturating_bound", "pr_fifo_pass_bound", "pr_fifo_nonsaturating_bound",
              "reference_max_flow"),
    verification=(
        _T + "test_flow_is_maximum_and_equals_the_minimum_cut",
        _T + "test_labeling_stays_valid_and_never_decreases",
        _T + "test_operation_counts_respect_the_bounds",
        _T + "test_fifo_passes_respect_lemma_4_3",
        _T + "test_min_cut_variant_gives_the_value_and_a_minimum_cut",
        _T + "test_every_order_reaches_the_same_value",
    ),
)

PUSH_RELABEL_SPECS = (PUSH_RELABEL,)
