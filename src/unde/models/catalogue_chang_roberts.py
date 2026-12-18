"""Specification of Chang-Roberts ring election of batch B03 (PM-528,
engine E1).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ChangRobertsRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b03_chang_roberts.py::"
_R: dict[str, Any] = {"processes_param": "n", "initiators_param": "m"}

CHANG_ROBERTS = ModelSpec(
    id="PM-528", name="Chang-Roberts ring election", engine="E1", substrates=("none",),
    summary="Processes on a one-way ring each send their own number round the ring. A process passes "
            "on numbers above its own and throws away those below, so only the highest number makes it "
            "all the way back to its sender, which is then elected. On average this needs about n log n "
            "messages instead of the n squared of sending every number all the way round.",
    rule=ChangRobertsRule(**_R),
    variants={"increasing": ChangRobertsRule(**_R, order="increasing"),
              "decreasing": ChangRobertsRule(**_R, order="decreasing"),
              "lelann": ChangRobertsRule(**_R, variant="lelann"),
              "suppress": ChangRobertsRule(**_R, variant="suppress"),
              "voluntary": ChangRobertsRule(**_R, variant="voluntary"),
              "single-far-initiator": ChangRobertsRule(**_R, starters="after-highest")},
    params=(
        ParamSpec(name="n", symbol="n", meaning="number of processes on the ring", lower=2.0, default=100.0,
                  default_origin="chosen", default_reason="the source treats general n"),
        ParamSpec(name="m", symbol="m", meaning="number of processes that start the election", lower=1.0,
                  default=100.0, default_origin="chosen",
                  default_reason="all processes start, the case of the source's average analysis"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/359104.359108",
        implemented_from="E. Chang, R. Roberts, 'An improved algorithm for decentralized extrema-finding "
                         "in circular configurations of processes', Commun. ACM 22(5), 281-283 (1979) "
                         "(scan of the article, all pages read)",
        url="https://doi.org/10.1145/359104.359108",
        read="full",
        locations="The Algorithm (Proposition), Startup Conditions, Performance Analysis (time behaviour, "
                  "best, worst and average message passes, P(i, k)), Concluding Comments (variants)",
        notes="Messages move in lockstep, one link per step; a message pass is a send. The failure "
              "remarks of the concluding comments are not modelled.",
    ),
    analytic=("cr_pass_probability", "cr_expected_passes", "cr_best_passes", "cr_worst_passes"),
    verification=(
        _T + "test_exactly_the_highest_is_elected",
        _T + "test_best_and_worst_orders",
        _T + "test_average_passes_are_n_log_n",
        _T + "test_message_pass_distribution",
        _T + "test_time_is_linear_in_n",
        _T + "test_variants_of_the_concluding_comments",
    ),
)

CHANG_ROBERTS_SPECS = (CHANG_ROBERTS,)
