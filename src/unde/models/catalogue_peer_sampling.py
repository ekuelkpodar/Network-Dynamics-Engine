"""Specification of gossip-based peer sampling of batch B03 (PM-492, engine
E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PeerSamplingRule, SourceRef

_T = "tests/verification/test_b03_peer_sampling.py::"
_R: dict[str, Any] = {"nodes_param": "N", "view_param": "c", "healer_param": "H", "swapper_param": "S",
                      "failure_param": "f", "failure_cycle_param": "t_f"}

PEER_SAMPLING = ModelSpec(
    id="PM-492", name="Gossip-based peer sampling", engine="E1",
    summary="Each node keeps a short list of other nodes. Every cycle it swaps part of its list with one "
            "of those nodes, sending a fresh entry for itself, so the lists keep changing and together "
            "form a random-looking overlay network. Dropping the oldest entries first heals the overlay "
            "quickly after failures; dropping the entries just sent keeps it closest to a random graph.",
    rule=PeerSamplingRule(**_R),
    variants={"rand": PeerSamplingRule(**_R, selection="rand"),
              "push": PeerSamplingRule(**_R, propagation="push"),
              "rand-push": PeerSamplingRule(**_R, selection="rand", propagation="push"),
              "lattice": PeerSamplingRule(**_R, start="lattice"),
              "growing": PeerSamplingRule(**_R, start="growing"),
              "growing-push": PeerSamplingRule(**_R, start="growing", propagation="push"),
              "growing-rand-push": PeerSamplingRule(**_R, start="growing", propagation="push",
                                                    selection="rand")},
    substrates=("none",),
    params=(
        ParamSpec(name="N", symbol="N", meaning="number of nodes", lower=3.0, default=10_000.0,
                  default_origin="source", default_reason="N = 10^4 (Section 4)"),
        ParamSpec(name="c", symbol="c", meaning="view size (even)", lower=2.0, default=30.0,
                  default_origin="source", default_reason="c = 30 (Section 4)"),
        ParamSpec(name="H", symbol="H", meaning="healing: oldest entries dropped first (up to c/2)", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason="the source explores H from 0 to c/2; a small H heals while staying "
                                 "near random"),
        ParamSpec(name="S", symbol="S", meaning="swapping: sent entries dropped next (up to c/2 - H)",
                  lower=0.0, default=14.0, default_origin="chosen",
                  default_reason="the largest S allowed with H = 1"),
        ParamSpec(name="f", symbol="f", meaning="fraction of live nodes that fail at cycle t_f", lower=0.0,
                  upper=1.0, default=0.0, default_origin="source",
                  default_reason="no failures except in Section 5 (50%)"),
        ParamSpec(name="t_f", symbol="t_f", meaning="cycle of the failure", lower=0.0, default=300.0,
                  default_origin="source", default_reason="cycle 300 (Section 5.1)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/1275517.1275520",
        implemented_from="M. Jelasity, S. Voulgaris, R. Guerraoui, A.-M. Kermarrec, M. van Steen, "
                         "'Gossip-based peer sampling', ACM Trans. Comput. Syst. 25(3), article 8 (2007) "
                         "(authors' version of the article, all pages read)",
        url="https://doi.org/10.1145/1275517.1275520",
        read="full",
        locations="Section 2 (Fig. 1, select, design space: rand/tail, push/pushpull, H, S; blind, healer, "
                  "swapper), Section 4 (N = 10^4, c = 30; growing, lattice and random starts; Table II, "
                  "Figs. 2-4, 8, 9), Section 5.1 (removal, dead links after 50% failure, Fig. 11)",
        notes="Cycles are simulated with every live node initiating once per cycle in a random order, "
              "exchanges taking effect at once. A node's own descriptor is never kept in its view. Peer "
              "selection skips entries of failed nodes, as the source's selectPeer returns a live node. "
              "In the growing start N/20 nodes join per cycle (the source: 500 of 10^4).",
    ),
    verification=(
        _T + "test_pushpull_converges_to_the_same_overlay_from_any_start",
        _T + "test_push_protocols_bootstrap_poorly_when_growing",
        _T + "test_swapping_is_closest_to_a_random_graph_and_healing_clusters",
        _T + "test_overlay_survives_massive_removal",
        _T + "test_healing_removes_dead_links",
    ),
)

PEER_SAMPLING_SPECS = (PEER_SAMPLING,)
