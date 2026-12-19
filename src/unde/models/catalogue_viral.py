"""Specification of target-cell-limited viral dynamics of batch B07
(PM-504, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, TargetCellViralRule

_T = "tests/verification/test_b07_viral.py::"
_M = "Table 1, mean over the five patients"
_R: dict[str, Any] = {"c_param": "c", "delta_param": "delta", "eta_param": "eta", "v0_param": "V0",
                      "dt_param": "dt"}

VIRAL = ModelSpec(
    id="PM-504", name="Target-cell-limited viral dynamics", engine="E4",
    summary="Free HIV particles infect target cells, and infected cells release new particles and die. "
            "After a drug makes new particles noninfectious, the virus in the blood falls only after a "
            "short delay and then roughly exponentially. The shape of the fall reveals how fast free "
            "virus is cleared and how long infected cells live.",
    rule=TargetCellViralRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="c", symbol="c", meaning="clearance rate of free virions", unit="per day", lower=0.0,
                  default=3.07, default_origin="source", default_reason=_M),
        ParamSpec(name="delta", symbol="delta", meaning="death rate of productively infected cells",
                  unit="per day", lower=0.0, default=0.49, default_origin="source", default_reason=_M),
        ParamSpec(name="eta", symbol="eta", meaning="share of new virions the drug makes noninfectious",
                  lower=0.0, upper=1.0, default=1.0, default_origin="source",
                  default_reason="the analysis assumes complete inhibition (eta = 1); note 9 gives eta < 1"),
        ParamSpec(name="V0", symbol="V0", meaning="plasma virions before treatment", unit="per ml",
                  lower=0.0, default=216e3, default_origin="source", default_reason=_M),
        ParamSpec(name="dt", symbol="dt", meaning="output step", unit="days", lower=0.0, default=1.0 / 24.0,
                  default_origin="chosen", default_reason="hourly rows over the week the source followed"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.271.5255.1582",
        implemented_from="A. S. Perelson, A. U. Neumann, M. Markowitz, J. M. Leonard and D. D. Ho, 'HIV-1 "
                         "dynamics in vivo: virion clearance rate, infected cell life-span, and viral "
                         "generation time', Science (1996), a scan of the published report (read in full)",
        url="https://doi.org/10.1126/science.271.5255.1582",
        read="full",
        locations="Eqs. 1-6; Tables 1-2 with legends; Fig. 1 legend; notes 8-12 and 15 (Eq. 7)",
        notes="The source holds target cells at their steady value T0 for the week after treatment, and so "
              "does the engine; the registry's description (target cells limit growth) is the general "
              "form of Eqs. 1-2, whose T dynamics the source does not specify. The delayed-production "
              "variants of note 16 are not built. Time 0 is when the drug takes effect (after the "
              "pharmacological delay).",
    ),
    analytic=("viral_matrix", "viral_trajectory", "viral_load_eq6", "viral_infected_eq7", "viral_generation_time",
              "viral_sampling_days", "viral_fit_eq6"),
    verification=(
        _T + "test_eq6_and_eq7_solve_the_model",
        _T + "test_shoulder_then_exponential_decay",
        _T + "test_table_1_half_lives_and_table_2_generation_times",
        _T + "test_note_12_imperfect_drug_fits",
        _T + "test_engine_follows_the_solution",
    ),
)

VIRAL_SPECS = (VIRAL,)
