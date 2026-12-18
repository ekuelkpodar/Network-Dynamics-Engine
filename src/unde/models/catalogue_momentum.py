"""Specification of gradual information diffusion with momentum traders of
batch B05 (PM-479, engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, MomentumDiffusionRule, ParamSpec, SourceRef

_T = "tests/verification/test_b05_momentum.py::"
_E = "Sec. II.E and Table AI (the base case of the numerical comparative statics)"
_R: dict[str, Any] = {"z_param": "z", "horizon_param": "j", "sigma_param": "sigma",
                      "tolerance_param": "gamma"}

MOMENTUM = ModelSpec(
    id="PM-479", name="Gradual information diffusion", engine="E3",
    summary="News about a company reaches one group of investors after another, so its price adjusts "
            "only slowly. Momentum traders, who see only past price moves, buy after rises; they speed "
            "the adjustment at first but then push the price beyond its fair value, which later falls "
            "back.",
    rule=MomentumDiffusionRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="z", symbol="z", meaning="months for news to reach every newswatcher", lower=1,
                  upper=60, default=12, default_origin="source", default_reason=_E),
        ParamSpec(name="j", symbol="j", meaning="momentum traders' holding horizon (months)", lower=1,
                  upper=60, default=12, default_origin="source", default_reason=_E),
        ParamSpec(name="sigma", symbol="sigma", meaning="standard deviation of the monthly news shock",
                  lower=0.0, default=0.5, default_origin="source", default_reason=_E),
        ParamSpec(name="gamma", symbol="gamma", meaning="momentum traders' aggregate risk tolerance",
                  lower=0.0, default=1.0 / 3.0, default_origin="source",
                  default_reason=_E + "; printed '103' in the copy's text layer, which drops the fraction "
                                      "bar: 1/3 reproduces every phi of Tables AI-AII"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/0022-1082.00184",
        implemented_from="H. Hong and J. C. Stein, 'A unified theory of underreaction, momentum trading, "
                         "and overreaction in asset markets', The Journal of Finance (1999), a copy of the "
                         "published article (read in full)",
        url="https://doi.org/10.1111/0022-1082.00184",
        read="full",
        locations="Sec. II (Eqs. 1-8, Lemma 1, Propositions 1-2); Sec. II.E and Figs. 1-3; Appendix A "
                  "(Eqs. A1-A9); Appendix B, Tables AI-AII",
        notes="Only the basic model of Sec. II is built: the extensions of Sec. III (contrarians, smart "
              "money) are not. The constants Q and A are left out, as the source does. The equilibrium "
              "is the smallest covariance-stationary fixed point of Eq. (7), the one the source's "
              "continuation from small risk tolerance picks.",
    ),
    analytic=("hs_impulse", "hs_autocovariance", "hs_phi_map", "hs_stationary", "hs_equilibrium",
              "hs_pricing_error_sd"),
    verification=(
        _T + "test_newswatchers_only",
        _T + "test_table_ai",
        _T + "test_table_aii",
        _T + "test_propositions_1_and_2",
        _T + "test_simulated_market",
    ),
)

MOMENTUM_SPECS = (MOMENTUM,)
