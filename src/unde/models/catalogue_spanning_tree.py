"""Specification of Perlman's spanning tree algorithm of batch B03 (PM-527,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, SpanningTreeRule

_T = "tests/verification/test_b03_spanning_tree.py::"
_R: dict[str, Any] = {"lans_param": "lans", "hello_param": "hello", "max_age_param": "max_age",
                      "loss_param": "loss", "fail_param": "fail"}

SPANNING_TREE = ModelSpec(
    id="PM-527", name="Spanning tree protocol for bridged LANs", engine="E1",
    summary="Bridges joining local area networks exchange short HELLO messages to elect the bridge "
            "with the lowest ID as Root and to pick, on every LAN, the one bridge closest to the Root. "
            "Only links on the resulting tree forward data, so the network has no loops, and links "
            "change state only after waiting periods that keep loops from forming while news spreads.",
    rule=SpanningTreeRule(**_R),
    variants={"random-ids": SpanningTreeRule(**_R, ids="random")},
    params=(
        ParamSpec(name="lans", symbol="L", meaning="number of LAN nodes (0: every link is a LAN between "
                  "two bridges)", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="lets any network be read as bridges joined by point-to-point LANs"),
        ParamSpec(name="hello", symbol="HELLO TIME", meaning="ticks between the Root's HELLOs", lower=1.0,
                  default=2.0, default_origin="chosen", default_reason="the source gives no value"),
        ParamSpec(name="max_age", symbol="MAX-AGE", meaning="age in ticks at which stored HELLO "
                  "information is discarded", lower=1.0, default=20.0, default_origin="chosen",
                  default_reason="the source only asks MAX-AGE to be at least the propagation time "
                  "across the network; 20 ticks covers networks of diameter up to about 15"),
        ParamSpec(name="loss", symbol="p", meaning="chance that a HELLO copy is lost", lower=0.0, upper=1.0,
                  default=0.0, default_origin="chosen", default_reason="no lost messages"),
        ParamSpec(name="fail", symbol="t_f", meaning="tick at which the Root fails (0: never)", lower=0.0,
                  default=0.0, default_origin="chosen", default_reason="no failure"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/318951.319004",
        implemented_from="R. Perlman, 'An algorithm for distributed computation of a spanning tree in "
                         "an extended LAN', ACM SIGCOMM Computer Communication Review 15(4), 44-53 "
                         "(1985) (scan of the article, all pages read)",
        url="https://doi.org/10.1145/318951.319004",
        read="full",
        locations="HELLO messages, electing the Root and Designated Bridges, link states and databases, "
                  "state transitions, timer values (MAX-AGE, PRE-BACKUP-DELAY = 2 MAX-AGE, "
                  "PRE-FORWARDING-DELAY = 3 MAX-AGE), analysis (one Root, one Designated Bridge per LAN, "
                  "a tree, bandwidth, determinism), summary",
        notes="Time is counted in ticks of one LAN crossing. Simple bridges, loop detection by a "
              "bridge hearing its own HELLO, one-way links, link costs and priorities (the Extensions "
              "section) are not included; the station forwarding database is not modelled.",
    ),
    verification=(
        _T + "test_bridges_form_the_shortest_path_tree",
        _T + "test_multiaccess_lans_get_one_designated_bridge",
        _T + "test_no_loops_without_lost_messages",
        _T + "test_convergence_time_grows_with_diameter",
        _T + "test_one_hello_per_lan_per_hello_time",
        _T + "test_root_failure_elects_the_next_root",
        _T + "test_tree_is_deterministic_under_message_loss",
    ),
)

SPANNING_TREE_SPECS = (SPANNING_TREE,)
