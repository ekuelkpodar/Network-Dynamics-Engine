"""Specification of the Chandy-Lamport snapshot of batch B03 (PM-529,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SnapshotRule, SourceRef

_T = "tests/verification/test_b03_snapshot.py::"
_R: dict[str, Any] = {"rate_param": "rate", "delay_param": "delay", "money_param": "money",
                      "sends_param": "sends", "interval_param": "interval", "initiators_param": "initiators"}

SNAPSHOT = ModelSpec(
    id="PM-529", name="Chandy-Lamport distributed snapshot", engine="E1",
    summary="Processes that pass money along one-way channels cannot all look at their state at the "
            "same instant. In the snapshot algorithm a process records its state and sends a marker "
            "down every channel; a process that receives a marker records its own state if it has not, "
            "and records the messages that came in on a channel between its own recording and that "
            "channel's marker. The pieces add up to a consistent global state, which shows for example "
            "whether the computation has ended.",
    rule=SnapshotRule(**_R),
    variants={"non-fifo": SnapshotRule(**_R, fifo=False)},
    params=(
        ParamSpec(name="rate", symbol="λ", meaning="rate at which a process tries to send money", lower=0.0,
                  default=1.0, default_origin="chosen", default_reason="the source gives no rates"),
        ParamSpec(name="delay", symbol="δ", meaning="mean message delay", lower=0.0, default=1.0,
                  default_origin="chosen", default_reason="the time unit"),
        ParamSpec(name="money", symbol="M", meaning="starting balance of every process", lower=1.0,
                  default=10.0, default_origin="chosen", default_reason="a bank in the spirit of the "
                  "source's examples (tokens and accounts)"),
        ParamSpec(name="sends", symbol="s", meaning="number of sends allowed per process (0: no limit)",
                  lower=0.0, default=20.0, default_origin="chosen",
                  default_reason="a computation that ends, so that termination can be detected"),
        ParamSpec(name="interval", symbol="T", meaning="time between snapshots", lower=0.0, default=10.0,
                  default_origin="chosen", default_reason="several snapshots per run"),
        ParamSpec(name="initiators", symbol="k", meaning="processes that record spontaneously", lower=1.0,
                  default=1.0, default_origin="chosen", default_reason="one initiator"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/214451.214456",
        implemented_from="K. M. Chandy, L. Lamport, 'Distributed snapshots: determining global states of "
                         "distributed systems', ACM Trans. Comput. Syst. 3(1), 63-75 (1985) (copy of the "
                         "article on L. Lamport's web site, all pages read)",
        url="https://doi.org/10.1145/214451.214456",
        read="full",
        locations="Section 2 (model, Examples 2.1-2.2), Section 3 (marker-sending and marker-receiving "
                  "rules, termination), Section 4 (Theorem 1: S* reachable from the start state and the "
                  "end state reachable from S*), Section 5 (stability detection)",
        notes="The underlying computation (money transfers with a send limit) and all rates are chosen. "
              "Snapshots run one at a time; collecting the recorded pieces at one process is not "
              "modelled.",
    ),
    verification=(
        _T + "test_recorded_state_conserves_money",
        _T + "test_channel_states_are_the_messages_in_flight",
        _T + "test_recorded_state_need_not_have_occurred",
        _T + "test_every_process_records_on_strongly_connected_networks",
        _T + "test_stable_property_detection",
        _T + "test_fifo_channels_are_needed",
    ),
)

SNAPSHOT_SPECS = (SNAPSHOT,)
