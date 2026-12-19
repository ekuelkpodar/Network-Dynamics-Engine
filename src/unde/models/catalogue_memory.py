"""Specification of collective memory decay of batch B07 (PM-359, engine
E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import CollectiveMemoryRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b07_memory.py::"
_F = "Fig. 2b, first curve (p = 0.75, q = 0.050, r = 0.10)"
_R: dict[str, Any] = {"p_param": "p", "q_param": "q", "r_param": "r", "n_param": "N", "dt_param": "dt"}

MEMORY = ModelSpec(
    id="PM-359", name="Collective memory decay", engine="E4",
    summary="The attention a song, paper or famous person receives comes first from people talking about "
            "it, which fades fast, and later from lasting records, which fade slowly. Attention moves "
            "from the first kind of memory into the second, so it falls fast at first and then slowly: "
            "a sum of two exponentials.",
    rule=CollectiveMemoryRule(**_R),
    variants={"discrete": CollectiveMemoryRule(**_R, discrete=True)},
    substrates=("none",),
    params=(
        ParamSpec(name="p", symbol="p", meaning="rate at which communicative memory fades", unit="per year",
                  lower=0.0, default=0.75, default_origin="source", default_reason=_F),
        ParamSpec(name="q", symbol="q", meaning="rate at which cultural memory fades", unit="per year",
                  lower=0.0, default=0.05, default_origin="source", default_reason=_F),
        ParamSpec(name="r", symbol="r", meaning="rate at which communicative memory passes into cultural memory",
                  unit="per year", lower=0.0, default=0.10, default_origin="source", default_reason=_F),
        ParamSpec(name="N", symbol="N", meaning="communicative memory at age 0", lower=0.0, default=1.0,
                  default_origin="source", default_reason="Fig. 2b uses N = 1"),
        ParamSpec(name="dt", symbol="dt", meaning="output step", unit="years", lower=0.0, default=1.0,
                  default_origin="chosen", default_reason="one row a year, as the ages of Fig. 2b"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41562-018-0474-5",
        implemented_from="C. Candia, C. Jara-Figueroa, C. Rodriguez-Sickert, A.-L. Barabasi and C. A. Hidalgo, "
                         "'The universal decay of collective memory and attention', Nature Human Behaviour "
                         "(2019), a copy of the published article (read in full; the supplement was not read)",
        url="https://doi.org/10.1038/s41562-018-0474-5",
        read="full",
        locations="Eqs. 2-7 and Fig. 2; Methods: Model (Eqs. 8-16), Transition time (Eqs. 17-23), Model "
                  "fitting (Eq. 24)",
        notes="The fitted parameters per domain are only drawn (Fig. 5) or given in the supplement, which was "
              "not read, so the defaults are the first curve of Fig. 2b. The discrete variant is the update "
              "sketched in Fig. 2a. The attention data are not bundled.",
    ),
    analytic=("memory_communicative", "memory_cultural", "memory_attention", "memory_decay_rate",
              "memory_critical_time", "memory_exact_critical_time"),
    verification=(
        _T + "test_eqs_4_to_6_solve_eqs_2_and_3",
        _T + "test_biexponential_shape",
        _T + "test_critical_time_eq_23",
        _T + "test_engine_rows_and_discrete_update",
    ),
)

MEMORY_SPECS = (MEMORY,)
