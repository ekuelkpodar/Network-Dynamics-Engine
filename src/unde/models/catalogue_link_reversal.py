"""Specification of Gafni-Bertsekas link reversal of batch B03 (PM-555,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import LinkReversalRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_link_reversal.py::"
_R: dict[str, Any] = {"destination_param": "destination", "failures_param": "failures"}

LINK_REVERSAL = ModelSpec(
    id="PM-555", name="Gafni-Bertsekas link reversal routing", engine="E1",
    summary="Every node of a radio network keeps a number, and each link carries traffic from the higher "
            "to the lower number, so routes never loop. When link failures leave a node with no link "
            "leading onward, it raises its number above its neighbours' (full reversal) or just above "
            "the lowest (partial reversal), which reverses its links. Repeating this restores a route "
            "to the destination for every node, and nodes that never lost their route take no part.",
    rule=LinkReversalRule(**_R),
    variants={"partial": LinkReversalRule(**_R, method="partial"),
              "asynchronous": LinkReversalRule(**_R, order="asynchronous"),
              "partial-asynchronous": LinkReversalRule(**_R, method="partial", order="asynchronous"),
              "random-start": LinkReversalRule(**_R, start="random"),
              "partial-random-start": LinkReversalRule(**_R, method="partial", start="random")},
    params=(
        ParamSpec(name="destination", symbol="N+1", meaning="index of the destination node", lower=0.0,
                  default=0.0, default_origin="chosen", default_reason="any node can be the destination"),
        ParamSpec(name="failures", symbol="f", meaning="links that fail after a destination-oriented start",
                  lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="topological changes are the source's motivation; it gives no number"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tcom.1981.1094876",
        implemented_from="E. M. Gafni, D. P. Bertsekas, 'Distributed algorithms for generating loop-free "
                         "routes in networks with frequently changing topology', IEEE Trans. Commun. 29(1), "
                         "11-18 (1981) (copy on D. P. Bertsekas' web site, all pages read)",
        url="https://doi.org/10.1109/tcom.1981.1094876",
        read="full",
        locations="Section II (problem (P)), Section III (full and partial reversal, claims 1-3, numbered "
                  "forms), Section IV (generalized numbering, S(u), Assumptions A.1-A.3, Propositions 1 "
                  "and 2), Conclusions, Appendix (Lemmas 1-6)",
        notes="The starting ADG comes from hop distances to the destination with some links failed, or "
              "from a random order; the protocol messages that carry the numbers are not modelled.",
    ),
    verification=(
        _T + "test_reversal_ends_destination_oriented_and_acyclic",
        _T + "test_final_graph_does_not_depend_on_order",
        _T + "test_routed_nodes_never_reverse",
        _T + "test_dense_networks_rarely_need_reversals",
        _T + "test_list_form_of_partial_reversal",
    ),
)

LINK_REVERSAL_SPECS = (LINK_REVERSAL,)
