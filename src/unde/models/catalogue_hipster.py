"""Specification of the hipster model of batch B08 (PM-448, engine E4).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import HipsterDelayRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b08_hipster.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("q", "beta", "weight", "delay", "z0", "dt")}

HIPSTER = ModelSpec(
    id="PM-448", name="Hipster effect", engine="E4",
    summary="Some people set out to do the opposite of the crowd, but they only see what the crowd is "
            "doing after a delay. By the time they react, the others have reacted too, so they all turn "
            "away together and end up looking the same, swinging back and forth in step.",
    rule=HipsterDelayRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="q", symbol="q", meaning="share of the population who are anti-conformists",
                  lower=0.0, upper=1.0, default=0.75, default_origin="chosen",
                  default_reason="a majority of anti-conformists, which Section 2.1 needs for a "
                                 "delay-induced Hopf bifurcation"),
        ParamSpec(name="beta", symbol="beta", meaning="gain of the switching sigmoid (inverse noise)",
                  lower=0.0, upper=100.0, default=4.0, default_origin="chosen",
                  default_reason="gives (2q - 1) beta J = 2, well past the value 1 a bifurcation needs"),
        ParamSpec(name="weight", symbol="J", meaning="weight each person puts on the trend", lower=0.0,
                  upper=100.0, default=1.0, default_origin="source",
                  default_reason="J = 1, as in the source's Figs. 2 and 3"),
        ParamSpec(name="delay", symbol="tau", meaning="delay before the trend is seen", unit="time",
                  lower=0.0, upper=50.0, default=1.0, default_origin="chosen",
                  default_reason="past the critical delay 0.6046 of Eq. 5 for these values, so the "
                                 "population oscillates"),
        ParamSpec(name="z0", symbol="z0", meaning="mean choice before the start (the constant history)",
                  lower=-1.0, upper=1.0, default=0.01, default_origin="chosen",
                  default_reason="a small imbalance, as the source's finite populations start with"),
        ParamSpec(name="dt", symbol="dt", meaning="integration step", unit="time", lower=0.0, upper=0.1,
                  default=0.005, default_origin="chosen",
                  default_reason="the answer changes by less than 1e-4 when the step is halved"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.3934/dcdsb.2019124",
        implemented_from="J. D. Touboul, 'The hipster effect: when anti-conformists all look the same', "
                         "Discrete and Continuous Dynamical Systems B 24 (2019), the author's arXiv copy "
                         "(1410.8001v2)",
        url="https://arxiv.org/abs/1410.8001",
        read="full",
        locations="Sections 1-2: the model of Section 1.1, the mean-field equation and dispersion "
                  "relation of Section 2.1 (Eqs. 3-5), the critical noise beta_c and the critical delay; "
                  "Figs. 2-3",
        notes="Only the mean-field limit of Section 2.1 (symmetric interactions, one shared delay) is "
              "built, as a delayed differential equation; the finite stochastic population of Section "
              "1.1, the distributed delays of Section 2.2 and the asymmetric interactions of Section 3 "
              "are not. The source gives no step size or starting history; the history is a constant "
              "small imbalance.",
    ),
    analytic=("hipster_critical_beta", "hipster_dispersion", "hipster_hopf_frequency",
              "hipster_critical_delay"),
    verification=(
        _T + "test_mean_field_equation",
        _T + "test_pitchfork_without_delay",
        _T + "test_anticonformist_majority_needs_a_delay",
        _T + "test_dispersion_relation_and_critical_delay",
        _T + "test_delay_induced_oscillation",
        _T + "test_hopf_is_supercritical",
    ),
)

HIPSTER_SPECS = (HIPSTER,)
