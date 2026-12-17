"""Specification of random-circuit operator spreading of batch B02 (PM-489,
engine E1, no given network).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import ModelSpec, OperatorSpreadingRule, ParamSpec, SourceRef

_T = "tests/verification/test_b02_operator.py::"

OPERATOR = ModelSpec(
    id="PM-489", name="Random-circuit operator spreading", engine="E1",
    summary="Random two-site quantum gates act on a chain or a square lattice. Averaged over the "
            "gates, the spread of an operator that starts on one site is a classical growth process: "
            "sites are occupied or empty, and a gate on a pair with an occupied site redraws the pair. "
            "The occupied region grows at the butterfly speed, and its front broadens as it goes.",
    rule=OperatorSpreadingRule(dimension_param="q", size_param="L"),
    variants={"2d": OperatorSpreadingRule(dimension_param="q", size_param="L", dims=2)},
    substrates=("none",),
    params=(
        ParamSpec(name="q", symbol="q", meaning="local Hilbert space dimension of each site", lower=2.0,
                  default=2.0, default_origin="source", source_symbol="q",
                  default_reason="Nahum, Vijay, Haah 2018: q = 2 (the spin-1/2 chain) is the example "
                                 "used throughout and in the 2+1D simulations"),
        ParamSpec(name="L", symbol="L", meaning="number of sites along each side (the source's system is "
                  "infinite; the run stops when the operator reaches the edge)", lower=3.0,
                  default=401.0, default_origin="chosen",
                  default_reason="large enough for a few hundred layers before the operator reaches "
                                 "the edge"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevx.8.021014",
        implemented_from="A. Nahum, S. Vijay, J. Haah, 'Operator spreading in random unitary circuits', "
                         "Phys. Rev. X 8, 021014 (2018): the authors' version arXiv:1705.08975v2 (all "
                         "pages read)",
        url="https://arxiv.org/pdf/1705.08975",
        read="full",
        locations="Sec. II A (Eqs. 3 to 26: circuit, Markov process on strings, p = 1/(q^2+1), v_B, "
                  "D); Sec. III A and B (2+1D circuit of four columnar dimer layers, Eqs. 31 to 33); "
                  "Sec. IV, Eq. (48) (exact averaged OTOC)",
        notes="What is simulated is the source's classical Markov process for the gate-averaged "
              "operator (occupation n = 0 or 1 per site), not the quantum circuit itself; the "
              "averaged OTOC is q^2/(q^2-1) <n>. The infinite system is cut to an open chain or "
              "square of side L, and the run stops at the edge. In 1D the first layer pairs the "
              "origin with its left neighbour, the order for which the source's Eq. (48) holds "
              "(the operator then lies within [-t, t - 1]). The 'right front' in 2D is measured "
              "along the row through the origin.",
    ),
    analytic=("operator_butterfly_speed", "operator_diffusion_constant", "operator_otoc_exact",
              "operator_saturated_density"),
    verification=(
        _T + "test_average_profile_matches_the_exact_otoc_of_eq_48",
        _T + "test_front_moves_at_the_butterfly_speed_and_spreads_diffusively",
        _T + "test_interior_saturates_at_the_equilibrium_occupation",
        _T + "test_front_in_two_dimensions_broadens_more_slowly",
    ),
)

OPERATOR_SPECS = (OPERATOR,)
