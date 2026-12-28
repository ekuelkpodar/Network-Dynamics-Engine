"""Specification of intermittent search of batch B15 (PM-462, engine E9).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import IntermittentSearchRule, ModelSpec, SourceRef
from ._b15 import p, wiring

_T = "tests/verification/test_b15_intermittent.py::"
_R = wiring("tau1", "tau2", "radius", "half_length", "speed", "rate", "searchers")

INTERMITTENT = ModelSpec(
    id="PM-462", name="Intermittent search", engine="E9",
    summary="A searcher looks for a small hidden target, like keys lost on a beach. It "
            "alternates between careful searching on the spot, which can find the target "
            "only if it is close, and fast running to somewhere else, during which it sees "
            "nothing. Too little running wastes time on the same patch, too much wastes it "
            "running; there is a best balance, and the best running time does not depend on "
            "how good the searcher is at spotting the target.",
    rule=IntermittentSearchRule(**_R),
    substrates=("none",),
    params=(
        p("tau1", "tau1", "mean duration of a searching (detection) phase", 1.70,
          "the optimum (A15) for a = V = k = 1, b = 100", lower=1e-9, upper=1e9),
        p("tau2", "tau2", "mean duration of a relocation (running) phase", 5.77,
          "the optimum (A16) for a = V = 1, b = 100", lower=1e-9, upper=1e9),
        p("radius", "a", "detection radius around the target", 1.0, "one, the unit of length",
          origin="source", lower=1e-9, upper=1e9),
        p("half_length", "b", "half the length of the search domain (distance to the next "
          "target's domain)", 100.0, "a hundred, b/a = 100 as in Fig. 36", origin="source",
          lower=1e-9, upper=1e12),
        p("speed", "V", "speed while relocating", 1.0, "one (Fig. 36)", origin="source",
          lower=1e-9, upper=1e9),
        p("rate", "k", "detection rate while within a of the target", 1.0, "one (Fig. 36)",
          origin="source", lower=1e-9, upper=1e9),
        p("searchers", "n", "independent searchers simulated", 20000.0,
          "twenty thousand, enough for the mean search time within about 1%", lower=1.0,
          upper=1e8),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/revmodphys.83.81",
        implemented_from="O. Benichou, C. Loverdo, M. Moreau and R. Voituriez, 'Intermittent "
                         "search strategies', Rev. Mod. Phys. 83 (2011) 81-129 "
                         "(arXiv:1104.0639)",
        url="https://arxiv.org/abs/1104.0639",
        read="sections",
        locations="Section I (definitions), Section IV.B (model and notations), Appendix A.1.a "
                  "(static mode in one dimension: Eqs. A1-A16, Fig. 36)",
        substitute=False,
        notes="Built from the arXiv text (Ekue approved preprint builds for batch B15). Only "
              "the one-dimensional static mode is implemented; the diffusive and ballistic "
              "detection modes, two and three dimensions, and the extensions of Section V "
              "are not. The coth argument of (A13) is garbled in the text and read as "
              "a/(V tau2 beta), the only reading consistent with (A14) (REGISTRY_ISSUES 40.B).",
    ),
    analytic=("intermittent_static_1d_mean_time", "intermittent_static_1d_mean_time_large_b",
              "intermittent_static_1d_optimum"),
    verification=(
        _T + "test_simulated_mean_time_matches_a13",
        _T + "test_a14_approximates_a13_for_large_domains",
        _T + "test_optimal_durations_a15_a16_minimise_a14",
        _T + "test_optimal_relocation_does_not_depend_on_detection_rate",
        _T + "test_intermittence_beats_staying_put",
    ),
)

INTERMITTENT_SPECS = (INTERMITTENT,)
