"""Specification of the broadcast storm schemes of batch B03 (PM-456,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import BroadcastStormRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_broadcast.py::"
_R = {"hosts_param": "n", "map_param": "L", "wait_param": "W", "probability_param": "P",
      "counter_param": "C", "distance_param": "D", "coverage_param": "A"}

BROADCAST = ModelSpec(
    id="PM-456", name="Broadcast storm", engine="E1",
    summary="In a wireless ad hoc network a message is spread by every host repeating it once, but "
            "neighbours mostly cover the same ground, so most repeats are wasted. A host can instead "
            "stay quiet if it has already heard the message several times, heard it from very close "
            "by, or sees that the senders it heard already cover nearly all of its range.",
    rule=BroadcastStormRule(**_R),
    variants={s: BroadcastStormRule(**_R, scheme=s)
              for s in ("flooding", "probabilistic", "distance", "location")},
    substrates=("none",),
    params=(
        ParamSpec(name="n", symbol="n", meaning="number of hosts", lower=2.0, default=100.0,
                  default_origin="source", default_reason="one hundred hosts (Section 4)"),
        ParamSpec(name="L", symbol="L", meaning="side of the square map, in transmission radii", lower=0.0,
                  default=5.0, default_origin="source", default_reason="the 5 x 5 map, one of the source's "
                  "maps from 1 x 1 to 11 x 11"),
        ParamSpec(name="W", symbol="W", meaning="longest random wait before rebroadcasting, in "
                  "transmission times", lower=0.0, default=0.3, default_origin="chosen",
                  default_reason="the source waits a random number of 802.11 backoff slots; a 31-slot "
                  "window is about 0.3 of a 280-byte packet at 1 Mbit/s"),
        ParamSpec(name="P", symbol="P", meaning="rebroadcast probability (probabilistic scheme)", lower=0.0,
                  upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source shows P from 0.1 to 1"),
        ParamSpec(name="C", symbol="C", meaning="counter threshold (counter scheme)", lower=1.0, default=3.0,
                  default_origin="source", default_reason="the source recommends C = 3 or 4"),
        ParamSpec(name="D", symbol="D", meaning="distance threshold, in transmission radii (distance "
                  "scheme)", lower=0.0, default=0.294, default_origin="source",
                  default_reason="D = 147 m for r = 500 m, matched to C = 2 (Section 4)"),
        ParamSpec(name="A", symbol="A", meaning="additional-coverage threshold (location scheme)", lower=0.0,
                  upper=0.61, default=0.187, default_origin="chosen",
                  default_reason="EAC(2), the coverage the source matches to C = 2"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/313451.313525",
        implemented_from="S.-Y. Ni, Y.-C. Tseng, Y.-S. Chen, J.-P. Sheu, 'The broadcast storm problem in "
                         "a mobile ad hoc network', Proc. MobiCom '99, 151-162 (1999) (copy of the "
                         "proceedings pages, all read)",
        url="https://www.cis.strath.ac.uk/~terzis/classes/52.504/Broadcast_Storm.pdf",
        read="full",
        locations="Section 2.2 (EAC(k), Figs. 2-4, contention), Section 3 (probabilistic, counter, "
                  "distance, location and cluster schemes), Section 4 (maps, metrics RE, SRB, latency, "
                  "Figs. 7-10)",
        notes="The MAC layer is reduced to carrier sense (a host does not start while a neighbour is "
              "transmitting, and backs off again afterwards); there are no collisions, so every "
              "transmission is received (the source simulates IEEE 802.11 CSMA/CA, where collisions "
              "lower reachability). Hosts are placed "
              "afresh for every broadcast instead of moving. The cluster-based scheme is not "
              "included (it needs the source's cluster formation, which it does not specify).",
    ),
    verification=(
        _T + "test_expected_additional_coverage",
        _T + "test_contention_grows_with_the_number_of_receivers",
        _T + "test_flooding_and_probabilistic_scheme",
        _T + "test_counter_scheme_saves_more_in_dense_maps",
        _T + "test_location_scheme_keeps_reachability_with_savings",
    ),
)

BROADCAST_SPECS = (BROADCAST,)
