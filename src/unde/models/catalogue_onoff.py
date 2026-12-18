"""Specification of the ON/OFF source aggregation model of batch B06
(PM-457, engine E5).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, OnOffAggregationRule, ParamSpec, SourceRef

_T = "tests/verification/test_b06_onoff.py::"
_S = "Sec. IV, the synthetic trace of Fig. 7 (alpha = 1.2 for H = 0.9, M = 500 sources)"
_R: dict[str, Any] = {"sources_param": "M", "alpha_param": "alpha", "block_param": "b"}

ONOFF = ModelSpec(
    id="PM-457", name="On-off source aggregation", engine="E5",
    summary="Many sources each switch between sending and staying silent for periods whose lengths "
            "have a heavy tail, so very long periods are not rare. Their summed traffic is then bursty "
            "on every time scale: averaging over longer blocks smooths it far less than it would for "
            "ordinary random traffic.",
    rule=OnOffAggregationRule(**_R),
    variants={"alternating": OnOffAggregationRule(**_R, alternating=True)},
    substrates=("none",),
    params=(
        ParamSpec(name="M", symbol="M", meaning="number of sources", lower=1, upper=200_000, default=500,
                  default_origin="source", default_reason=_S),
        ParamSpec(name="alpha", symbol="alpha", meaning="tail index of the ON- and OFF-period lengths",
                  lower=1.0, upper=3.0, default=1.2, default_origin="source", default_reason=_S),
        ParamSpec(name="b", symbol="b", meaning="slots aggregated into one block", lower=1, upper=100_000,
                  default=100, default_origin="chosen",
                  default_reason="Theorem 1 needs b large; 100 slots keeps a run of 1,000 blocks quick"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/90.554723",
        implemented_from="W. Willinger, M. S. Taqqu, R. Sherman and D. V. Wilson, 'Self-similarity through "
                         "high-variability: statistical analysis of Ethernet LAN traffic at the source "
                         "level', SIGCOMM '95, the authors' conference version of the article (read in full)",
        url="https://doi.org/10.1109/90.554723",
        read="full",
        locations="Sec. II (idealized ON/OFF model, Eq. 1, Theorem 1 and the remarks after it); Sec. IV "
                  "(Fig. 7: alternating periods, alpha = 1.2, M = 500)",
        notes="The registry cites the IEEE/ACM Transactions on Networking article of 1997, which could not "
              "be read. Ekue, the registry owner, approved building the model from the same authors' SIGCOMM '95 "
              "paper of the same title on 2026-12-18. Period "
              "lengths are discrete Pareto, P(U >= u) = u^(-alpha), one of the laws Sec. II names, so c = 1 "
              "and E(U) = zeta(alpha). The sigma^2 printed in Theorem 1 is a quarter of the limit implied "
              "by the model's own covariance; both are reported. The measured Ethernet traces of Sec. III "
              "are not used.",
    ),
    analytic=("onoff_tail", "onoff_mean_period", "onoff_covariance", "onoff_block_variance", "onoff_hurst",
              "onoff_sigma2_printed", "onoff_sigma2_limit", "onoff_variance_time_slope"),
    verification=(
        _T + "test_period_laws",
        _T + "test_stationary_from_the_start",
        _T + "test_block_variance_matches_the_covariance",
        _T + "test_theorem_1_scaling",
        _T + "test_hurst_from_alpha",
        _T + "test_finite_variance_periods_give_white_noise",
        _T + "test_alternating_periods_same_hurst",
    ),
)

ONOFF_SPECS = (ONOFF,)
