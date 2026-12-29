"""Specification of bucket-brigade production lines of batch B15 (PM-382,
engine E9).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import BucketBrigadeRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_bucket_brigade.py::"
_R = wiring("workers", "slowest", "fastest", "stations", "variation", "items")

BUCKET_BRIGADE = ModelSpec(
    id="PM-382", name="Bucket brigade", engine="E9",
    summary="A few workers share a production line with more stations than people. Each "
            "carries an item forward, working on it station by station, until the next "
            "worker takes it over; then she walks back and takes over the item of the worker "
            "behind her, and the first worker starts a new item. Lined up from slowest to "
            "fastest, the workers settle by themselves into a fixed split of the work and the "
            "line produces at the sum of their speeds, the best possible.",
    rule=BucketBrigadeRule(**_R),
    variants={
        "fastest_first": BucketBrigadeRule(**_R, order="fastest_first"),
        "figure_6": BucketBrigadeRule(**_R, velocities=(3.0, 1.0, 2.0)),
        "faster_worker_slows_line": BucketBrigadeRule(**_R, velocities=(2.0, 1.0, 2.0),
                                                      work=(0.5, 0.25, 0.25)),
    },
    substrates=("none",),
    params=(
        p("workers", "n", "number of workers", 3.0, "three, as in Figs. 4-6",
          origin="source", lower=1.0, upper=20.0),
        p("slowest", "v_1", "velocity of the slowest worker (work contents per time unit)",
          1.0, "one, the team v = (1, 2, 3) of Figs. 4-5", origin="source",
          lower=1e-6, upper=1e6),
        p("fastest", "v_n", "velocity of the fastest worker", 3.0,
          "three, the team v = (1, 2, 3) of Figs. 4-5", origin="source", lower=1e-6, upper=1e6),
        p("stations", "m", "number of equal stations", 600.0,
          "600, so that no station is long enough for blocking to matter (the "
          "condition of Theorem 3)", lower=1.0, upper=10_000.0),
        p("variation", "h", "station-to-station variation of velocities, shared by all "
          "workers (velocity factors within 1 +/- h)", 0.0,
          "none: constant velocities, the special case of Theorem 3", lower=0.0, upper=0.99),
        p("items", "T", "items produced", 100.0,
          "one hundred, long after the line has balanced", lower=1.0, upper=100_000.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1287/opre.44.1.21",
        implemented_from="J. J. Bartholdi III and D. D. Eisenstein, 'A production line that "
                         "balances itself', Oper. Res. 44 (1996) 21-34 (scan of the published "
                         "article on Bartholdi's bucket-brigade page, Georgia Tech)",
        url="https://doi.org/10.1287/opre.44.1.21",
        read="full",
        locations="Section 1 (TSS rule, model, reset map), Sections 2-3 (Theorems 1-3, Figs. "
                  "4-5), Section 4 (Fig. 6 and the examples), Section 5 (Theorem 4, the "
                  "epsilon example), Appendix A.2 (allocations, blocking)",
        substitute=False,
        notes="Ekue approved reading the author's copy on a card (2026-12-29). Velocities are "
              "step functions of position, a constant per worker times a factor per station "
              "shared by all workers. Theorem 3's no-blocking case is approached with many "
              "short stations; the Fig. 6 cycle is matched to within a station length. The "
              "field validation of Section 6 is not modelled (REGISTRY_ISSUES 40.B).",
    ),
    verification=(
        _T + "test_theorem_3_fixed_point_and_rate",
        _T + "test_unique_fixed_point_with_station_dependent_skills_theorem_2",
        _T + "test_figure_6_limit_cycle_and_rate",
        _T + "test_faster_worker_can_slow_an_unordered_line",
        _T + "test_order_of_workers_section_5",
        _T + "test_adding_or_speeding_never_hurts_theorem_4",
        _T + "test_slow_worker_added_at_the_end",
    ),
)

BUCKET_BRIGADE_SPECS = (BUCKET_BRIGADE,)
