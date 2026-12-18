"""Specification of the linear stochastic network of batch B05 (PM-407,
engine E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import LinearNoisyNetworkRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b05_ou_network.py::"
_ND = "Materials and Methods, Numerical details"
_R: dict[str, Any] = {"side_param": "side", "period_param": "period", "width_param": "width",
                      "gain_param": "gain", "decay_param": "alpha", "noise_param": "sigma", "dt_param": "dt"}

OU_NETWORK = ModelSpec(
    id="PM-407", name="Linear stochastic network (dominant patterns of spontaneous activity)", engine="E3",
    summary="Units on a square sheet excite near neighbours and inhibit those a little further away, and "
            "each unit gets independent noise. The network settles into restless activity whose most "
            "common spatial patterns can be predicted from the wiring alone, through the covariance of "
            "the linear noisy dynamics.",
    rule=LinearNoisyNetworkRule(**_R),
    substrates=("none",),
    params=(
        ParamSpec(name="side", symbol="L", meaning="units along each side of the square lattice (L x L units)",
                  lower=2, upper=40, default=30, default_origin="source", default_reason=_ND + " (30 x 30)"),
        ParamSpec(name="period", symbol="P", meaning="period of the Gabor coupling kernel, in lattice spacings",
                  lower=0.0, default=6.0, default_origin="chosen",
                  default_reason="the kernel is given only as a figure (Fig. 1A); 6 gives a few rings of "
                                 "alternating sign on a 30 x 30 sheet"),
        ParamSpec(name="width", symbol="s_g", meaning="Gaussian width of the Gabor kernel, in lattice spacings",
                  lower=0.0, default=3.0, default_origin="chosen",
                  default_reason="the kernel is given only as a figure (Fig. 1A)"),
        ParamSpec(name="gain", symbol="g", meaning="2-norm of the coupling matrix W after scaling", lower=0.0,
                  default=1.03, default_origin="source", default_reason=_ND),
        ParamSpec(name="alpha", symbol="alpha", meaning="leak rate of each unit", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_ND),
        ParamSpec(name="sigma", symbol="sigma", meaning="noise strength", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_ND),
        ParamSpec(name="dt", symbol="Delta t", meaning="time step", lower=0.0, default=0.2,
                  default_origin="source", default_reason=_ND),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0002148",
        implemented_from="R. F. Galan, 'On how network architecture determines the dominant patterns of "
                         "spontaneous neural activity', PLoS ONE (2008), the journal's own PDF (read in full)",
        url="https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0002148&type=printable",
        read="full",
        locations="Eqs. (1)-(11); Fig. 1 (kernel), Fig. 3 (simulated vs predicted patterns), Fig. 5 (basins); "
                  + _ND,
        notes="The Gabor kernel's period and width are not stated (figure only) and are chosen here, in "
              "lattice units. The 25% variability is read as normal noise with 0.25 times the standard "
              "deviation of the kernel entries. The voltage-sensitive-dye data comparison and the "
              "attractor-basin template matching (Fig. 5) are not built.",
    ),
    analytic=("galan_kernel_matrix", "galan_matrix_a", "galan_covariance", "galan_modes",
              "galan_subspace_overlap"),
    verification=(
        _T + "test_closed_form_covariance_solves_lyapunov",
        _T + "test_source_parameters_are_stable",
        _T + "test_simulated_covariance_matches_prediction",
        _T + "test_unstable_gain_is_reported",
    ),
)

OU_NETWORK_SPECS = (OU_NETWORK,)
