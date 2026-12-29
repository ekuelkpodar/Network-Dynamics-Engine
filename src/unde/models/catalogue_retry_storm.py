"""Specification of the retry-storm metastable failure of batch B15 (PM-326,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, RetryStormRule, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_retry_storm.py::"
_R = wiring("load", "capacity", "queue_limit", "timeout", "max_retries", "retry_budget",
            "outage_start", "outage", "new_load", "change_at", "horizon")

RETRY_STORM = ModelSpec(
    id="PM-326", name="Metastable failure (retry storm)", engine="E9",
    summary="A web application sends one database query per user request and retries any "
            "query that has not come back within a second. A short network outage releases a "
            "burst of held queries; the database falls behind, every query times out, and the "
            "retries double the load. The database stays overloaded long after the outage is "
            "over, until the load or the retries are cut far enough.",
    rule=RetryStormRule(**_R),
    substrates=("none",),
    params=(
        p("load", "lambda", "user requests per second", 280.0,
          "280 QPS, the operating point of Section 2.1", origin="source",
          lower=0.0, upper=10_000.0),
        p("capacity", "C", "queries the database completes per second", 300.0,
          "300 QPS, the database of Section 2.1 (fast below 300 QPS)", origin="source",
          lower=1.0, upper=10_000.0),
        p("queue_limit", "D", "most work the database queue holds (seconds)", 2.0,
          "two seconds: Section 2.1 only says latency becomes an order of magnitude worse "
          "than 100 ms above capacity; any limit above the timeout behaves alike",
          lower=0.01, upper=100.0),
        p("timeout", "tau", "seconds before the application retries a query", 1.0,
          "one second, Section 2.1", origin="source", lower=0.01, upper=100.0),
        p("max_retries", "k", "retries per user request", 1.0,
          "one retry, Section 2.1", origin="source", lower=0.0, upper=10.0),
        p("retry_budget", "b", "most retries per second (0: no budget)", 0.0,
          "no budget, as in Section 2.1; Fig. 2's recovery needs fewer than 20 retries per "
          "second at 280 QPS", lower=0.0, upper=10_000.0),
        p("outage_start", "t_0", "second at which the network outage starts", 60.0,
          "one minute of normal running first", lower=0.0, upper=100_000.0),
        p("outage", "T", "length of the network outage (seconds)", 10.0,
          "ten seconds, the trigger of Section 2.1", origin="source", lower=0.0,
          upper=10_000.0),
        p("new_load", "lambda'", "user requests per second after the load change", 280.0,
          "unchanged; set it below 150 QPS to see the recovery of Fig. 2", lower=0.0,
          upper=10_000.0),
        p("change_at", "t_1", "second at which the load changes (0: never)", 0.0,
          "never", lower=0.0, upper=100_000.0),
        p("horizon", "H", "length of the run (seconds)", 300.0,
          "five minutes, long after the outage", lower=1.0, upper=100_000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3458336.3465286",
        implemented_from="N. Bronson, A. Aghayev, A. Charapko and T. Zhu, 'Metastable "
                         "failures in distributed systems', HotOS '21 (2021) 221-227 "
                         "(published paper, open copy on sigops.org)",
        url="https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf",
        read="full",
        locations="Section 1 (stable, vulnerable and metastable states, Fig. 1), Section 2.1 "
                  "(request retries, Fig. 2), Section 4 (hidden capacity, trigger intensity)",
        substitute=False,
        notes="The paper describes the mechanism in words and numbers, not as a formal model. "
              "The database is a FIFO server of fixed capacity with deterministic service; "
              "its queue holds at most a set amount of work (a chosen two seconds), queries "
              "beyond it are dropped and time out. Queries held during the outage arrive "
              "together when it ends. The look-aside cache, slow error handling and link "
              "imbalance cases of Sections 2.2-2.4 are not modelled (REGISTRY_ISSUES 42).",
    ),
    verification=(
        _T + "test_section_2_1_outage_leaves_the_database_stuck",
        _T + "test_no_trigger_no_failure",
        _T + "test_stable_below_hidden_capacity",
        _T + "test_recovery_needs_load_below_150",
        _T + "test_recovery_needs_retries_below_20",
        _T + "test_figure_2_goodput_branches",
        _T + "test_trigger_intensity_section_4",
    ),
)

RETRY_STORM_SPECS = (RETRY_STORM,)
