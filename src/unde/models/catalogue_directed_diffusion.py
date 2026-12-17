"""Specification of directed diffusion of batch B03 (PM-427, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import DirectedDiffusionRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_directed_diffusion.py::"
_R = {"sources_param": "sources", "sinks_param": "sinks", "explore_param": "explore",
      "interest_param": "interest", "failure_param": "failure", "outage_param": "outage",
      "source_gap_param": "dn", "sink_gap_param": "dm"}

DIRECTED_DIFFUSION = ModelSpec(
    id="PM-427", name="Directed diffusion", engine="E1",
    summary="Sensor nodes that want data flood a request through the network, which leaves every node "
            "knowing which neighbours want it. The first data to arrive marks the quickest route, which "
            "the requester then reinforces hop by hop back to the source; after that data flows only "
            "along reinforced routes, and copies of the same report are dropped where routes merge.",
    rule=DirectedDiffusionRule(**_R),
    variants={"omniscient-multicast": DirectedDiffusionRule(**_R, scheme="omniscient"),
              "flooding": DirectedDiffusionRule(**_R, scheme="flooding"),
              "distinct-events": DirectedDiffusionRule(**_R, identical_events=False),
              "grid": DirectedDiffusionRule(**_R, placement="grid-edges"),
              "grid-omniscient": DirectedDiffusionRule(**_R, placement="grid-edges", scheme="omniscient"),
              "grid-flooding": DirectedDiffusionRule(**_R, placement="grid-edges", scheme="flooding")},
    params=(
        ParamSpec(name="sources", symbol="n", meaning="number of sources", lower=1.0, default=5.0,
                  default_origin="source", default_reason="five sources (Section IV-A)"),
        ParamSpec(name="sinks", symbol="m", meaning="number of sinks", lower=1.0, default=5.0,
                  default_origin="source", default_reason="five sinks (Section IV-A)"),
        ParamSpec(name="explore", symbol="T_e", meaning="rounds between exploratory events (a round is one "
                  "event per source)", lower=1.0, default=100.0, default_origin="source",
                  default_reason="two events a second and one exploratory event in 50 s (Section IV-A)"),
        ParamSpec(name="interest", symbol="T_i", meaning="rounds between interest floods", lower=1.0,
                  default=10.0, default_origin="source",
                  default_reason="interests every 5 s at two events a second (Section IV-A)"),
        ParamSpec(name="failure", symbol="f", meaning="fraction of nodes (not sources or sinks) turned off "
                  "at a time", lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="no failures in the comparative runs; 0.1 and 0.2 in Section IV-C"),
        ParamSpec(name="outage", symbol="T_f", meaning="rounds each set of failed nodes stays off", lower=1.0,
                  default=60.0, default_origin="source",
                  default_reason="nodes turned off for 30 s at two events a second (Section IV-C)"),
        ParamSpec(name="dn", symbol="d_n", meaning="hops between neighbouring sources (grid placement only)",
                  lower=1.0, default=2.0, default_origin="source", default_reason="Fig. 6(c)"),
        ParamSpec(name="dm", symbol="d_m", meaning="hops between neighbouring sinks (grid placement only)",
                  lower=1.0, default=1.0, default_origin="source", default_reason="Fig. 6(c)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tnet.2002.808417",
        implemented_from="C. Intanagonwiwat, R. Govindan, D. Estrin, J. Heidemann, F. Silva, 'Directed "
                         "diffusion for wireless sensor networking', IEEE/ACM Trans. Netw. 11(1), 2-16 "
                         "(2003) (author copy of the published paper, all pages read)",
        url="https://ant.isi.edu/~johnh/PAPERS/Intanagonwiwat03a.pdf",
        read="full",
        locations="Section II (interests, gradients, exploratory events, positive and negative "
                  "reinforcement, soft state), Section III (flooding, omniscient multicast and diffusion "
                  "costs on the eight-neighbour grid, Eq. 1, Fig. 6), Section IV-A and IV-C (workload, "
                  "failures)",
        notes="A message-level model, not the source's ns-2 packet simulation: no MAC layer, radio "
              "energy model or idle listening; cost is one unit per transmission and one per "
              "reception (the source's analytic measure). Link delays are fixed and uniform on "
              "[0.5, 1.5] (chosen); a message reaches a node first along its least-delay path. "
              "Negative reinforcement is by soft state: paths not reinforced in the latest "
              "exploratory round lapse. Random placement puts sources and sinks on random nodes "
              "(the source puts the sources in one corner); failed nodes are drawn uniformly.",
    ),
    verification=(
        _T + "test_flooding_cost_matches_equation_1",
        _T + "test_section_3_costs_flooding_omniscient_diffusion",
        _T + "test_reinforced_paths_are_the_first_arrival_paths",
        _T + "test_diffusion_delivers_more_cheaply_than_omniscient_multicast_and_flooding",
        _T + "test_exploratory_events_repair_paths_after_failures",
    ),
)

DIRECTED_DIFFUSION_SPECS = (DIRECTED_DIFFUSION,)
