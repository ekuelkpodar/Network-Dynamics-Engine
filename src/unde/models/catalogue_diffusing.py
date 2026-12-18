"""Specification of termination detection for diffusing computations of
batch B03 (PM-372, engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DiffusingComputationRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_diffusing.py::"

DIFFUSING = ModelSpec(
    id="PM-372", name="Diffusing computation", engine="E1",
    summary="A computation started by one node spreads as nodes hand subtasks to their neighbours. "
            "Each message is later answered by a signal sent back along the same edge, with the "
            "first message a node received answered last; the signals collapse back to the "
            "starting node exactly when the whole computation has finished.",
    rule=DiffusingComputationRule(environment_param="source", offspring_param="mu", cap_param="cap"),
    variants={"bag": DiffusingComputationRule(environment_param="source", offspring_param="mu",
                                              cap_param="cap", bookkeeping="bag")},
    params=(
        ParamSpec(name="source", symbol="env", meaning="the node that is the environment (it starts the "
                  "computation and has no predecessors)", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="the source fixes no node; node 0"),
        ParamSpec(name="mu", symbol="μ", meaning="mean number of further messages each received message "
                  "causes (the computation proper, chosen)", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source allows any diffusing computation; a critical branching one"),
        ParamSpec(name="cap", symbol="M", meaning="most messages the computation may send in all (keeps it "
                  "finite, as the source requires)", lower=0.0, default=2000.0, default_origin="chosen",
                  default_reason="the source only requires a finite number of messages"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0020-0190(80)90021-6",
        implemented_from="E. W. Dijkstra, C. S. Scholten, 'Termination detection for diffusing "
                         "computations', manuscript EWD 687a (26 January 1979), the text published as "
                         "Inf. Process. Lett. 11(1), 1-4 (1980) and reproduced by the E. W. Dijkstra "
                         "Archive with the publisher's permission (scan, all pages read)",
        url="https://lass.cs.umass.edu/~shenoy/courses/fall04/readings/Dijkstra_termin_detect.pdf",
        read="full",
        locations="EWD687a pp. 0-5: deficits, invariants P0 to P4, the guard G, Theorems 1 and 2, bags "
                  "and cornets",
        notes="The source allows any diffusing computation; here each received message gives its "
              "receiver Poisson(mu) messages to send to random successors, with a cap on the total so "
              "that the computation is finite. A node with messages left to send keeps C > 0, as the "
              "source asks. Messages and signals are delivered at once and actions are chosen at "
              "random among the enabled ones. An undirected link is an edge each way; edges into "
              "the environment are dropped. The read copy is the archived manuscript that the "
              "publisher licenses as the published article.",
    ),
    verification=(
        _T + "test_signals_return_the_environment_to_neutral_after_termination",
        _T + "test_neutral_environment_means_the_computation_has_ended",
        _T + "test_engagement_edges_form_a_tree",
        _T + "test_plain_bags_can_report_termination_too_early",
    ),
)

DIFFUSING_SPECS = (DIFFUSING,)
