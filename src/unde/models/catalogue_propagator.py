"""Specification of the price-impact propagator model of batch B05 (PM-420,
engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, PropagatorRule, SourceRef

_T = "tests/verification/test_b05_propagator.py::"
_F9 = "Sec. 3.3 and Fig. 9 (the fit to France Telecom)"
_R: dict[str, Any] = {"trades_param": "trades", "c0_param": "C0", "gamma_param": "gamma",
                      "gamma0_param": "Gamma0", "l0_param": "l0", "beta_param": "beta", "noise_param": "D_eta"}

PROPAGATOR = ModelSpec(
    id="PM-420", name="Price-impact propagator", engine="E3",
    summary="Each trade pushes the price up (a buy) or down (a sell), and the push fades slowly with "
            "the number of later trades. Buys tend to follow buys over very long stretches, so the "
            "price would trend if the fading did not exactly offset that memory; at the balance point "
            "the price moves as a plain random walk.",
    rule=PropagatorRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="trades", symbol="N", meaning="number of trades", lower=16, default=16384,
                  default_origin="chosen", default_reason="long enough to measure lags up to 1024"),
        ParamSpec(name="C0", symbol="C0", meaning="sign autocorrelation at lag 1 (Eq. 7)", lower=0.0,
                  upper=1.0, default=0.20, default_origin="source", default_reason=_F9),
        ParamSpec(name="gamma", symbol="gamma", meaning="decay exponent of the sign autocorrelation",
                  lower=0.0, default=0.24, default_origin="source", default_reason=_F9),
        ParamSpec(name="Gamma0", symbol="Gamma0", meaning="impact scale of one trade (euros)", lower=0.0,
                  default=2.8e-3, default_origin="source", default_reason=_F9),
        ParamSpec(name="l0", symbol="l0", meaning="lag scale of the propagator (trades)", lower=0.0,
                  default=20.0, default_origin="source", default_reason=_F9),
        ParamSpec(name="beta", symbol="beta", meaning="decay exponent of the propagator (Eq. 22)", lower=0.0,
                  default=0.42, default_origin="source", default_reason=_F9 + ": the best fit"),
        ParamSpec(name="D_eta", symbol="D_eta", meaning="variance of the other price changes per trade",
                  lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="the source fits no value; 0 leaves only the trades' impact"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/14697680400000022",
        implemented_from="J.-P. Bouchaud, Y. Gefen, M. Potters and M. Wyart, 'Fluctuations and response in "
                         "financial markets: the subtle nature of \"random\" price changes', arXiv "
                         "cond-mat/0307332v2, the authors' preprint of the Quantitative Finance article "
                         "(read in full)",
        url="https://arxiv.org/pdf/cond-mat/0307332",
        read="full",
        locations="Eqs. (1), (3), (6)-(8); Sec. 3: Eqs. (12)-(17), (20)-(24); Sec. 3.3 and Fig. 9",
        notes="Read from the arXiv preprint; the registry cites Quantitative Finance. The source does not "
              "say how to generate signs with power-law correlations: here they are the signs of a "
              "Gaussian sequence with correlation sin(pi C0 l^-gamma / 2), which gives the target "
              "correlation exactly. Volumes are not modelled (ln V = 1). The Paris trade data are not "
              "bundled; the Appendix's diffusive propagator G0* (Eq. 34) is not built.",
    ),
    analytic=("bp_propagator", "bp_sign_correlation", "bp_response", "bp_diffusion_independent",
              "bp_beta_critical", "bp_prefactor", "bp_effective_number", "bp_signs"),
    verification=(
        _T + "test_independent_signs",
        _T + "test_sign_correlations_and_effective_number",
        _T + "test_response_follows_eq_17",
        _T + "test_critical_exponent",
    ),
)

PROPAGATOR_SPECS = (PROPAGATOR,)
