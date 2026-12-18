"""Specification of Lamport's clocks of batch B03 (PM-530, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import LamportClockRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_lamport.py::"
_R: dict[str, Any] = {k + "_param": k for k in
                      ("rate", "delay", "jitter", "period", "drift", "offset", "hold", "requests")}

LAMPORT = ModelSpec(
    id="PM-530", name="Lamport clocks", engine="E1",
    summary="Processes that only talk by messages cannot share one clock. Lamport's logical clocks "
            "number events so that anything that could have caused an event gets a smaller number, "
            "which gives every process the same total order, enough for example to share a resource "
            "fairly. For real clocks that drift, resetting a clock forward whenever a message shows it "
            "is behind keeps all clocks within a bound set by the network's diameter.",
    rule=LamportClockRule(**_R),
    variants={"logical": LamportClockRule(**_R, mode="logical"),
              "mutual-exclusion": LamportClockRule(**_R, mode="mutex"),
              "free-running": LamportClockRule(**_R, synchronise=False)},
    params=(
        ParamSpec(name="rate", symbol="λ", meaning="events per unit time per process (logical); request "
                  "rate of an idle process (mutual exclusion)", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no event rates"),
        ParamSpec(name="delay", symbol="μ", meaning="minimum message delay (physical) or mean delay (logical "
                  "and mutual exclusion)", lower=0.0, default=0.01, default_origin="chosen",
                  default_reason="small against the message period, as the theorem assumes"),
        ParamSpec(name="jitter", symbol="ξ", meaning="bound on the unpredictable part of a delay", lower=0.0,
                  default=0.01, default_origin="chosen", default_reason="small against the period"),
        ParamSpec(name="period", symbol="τ", meaning="time between messages over each arc", lower=0.0,
                  default=1.0, default_origin="chosen", default_reason="the time unit"),
        ParamSpec(name="drift", symbol="κ", meaning="bound on a clock's rate error (PC1)", lower=0.0, upper=1.0,
                  default=0.001, default_origin="chosen",
                  default_reason="larger than a crystal's 1e-6 so that drift shows within a run"),
        ParamSpec(name="offset", symbol="C_0", meaning="spread of initial clock readings", lower=0.0,
                  default=1.0, default_origin="chosen", default_reason="clocks start unsynchronised"),
        ParamSpec(name="hold", symbol="h", meaning="mean time a granted process holds the resource",
                  lower=0.0, default=0.5, default_origin="chosen", default_reason="the source gives none"),
        ParamSpec(name="requests", symbol="R", meaning="requests per process (mutual exclusion)", lower=0.0,
                  default=5.0, default_origin="chosen", default_reason="a run that ends"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/359545.359563",
        implemented_from="L. Lamport, 'Time, clocks, and the ordering of events in a distributed system', "
                         "Commun. ACM 21(7), 558-565 (1978) "
                         "(copy of the article on the author's web site, all pages read)",
        url="https://doi.org/10.1145/359545.359563",
        read="full",
        locations="The Partial Ordering (happened before), Logical Clocks (Clock Condition, C1, C2, IR1, "
                  "IR2), Ordering the Events Totally (the total order, mutual exclusion rules 1-5), "
                  "Anomalous Behavior, Physical Clocks (PC1, PC2, IR1', IR2', Theorem), Appendix",
        notes="Event rates, delays and hold times are chosen (the source gives none). Physical clocks "
              "drift at constant rates. Mutual exclusion uses all processes as fully connected, with "
              "FIFO channels as the source assumes, and always sends acknowledgments.",
    ),
    analytic=("lamport_skew_bound", "lamport_anomaly_free"),
    verification=(
        _T + "test_logical_clocks_satisfy_the_clock_condition",
        _T + "test_total_order_extends_happened_before",
        _T + "test_mutual_exclusion_conditions",
        _T + "test_physical_clocks_stay_within_the_bound",
        _T + "test_free_running_clocks_drift_apart",
        _T + "test_synchronisation_time_and_diameter",
    ),
)

LAMPORT_SPECS = (LAMPORT,)
