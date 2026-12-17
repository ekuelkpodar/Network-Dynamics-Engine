"""Specification of the quantum repeater of batch B03 (PM-557, engine E1).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, QuantumRepeaterRule, SourceRef

_T = "tests/verification/test_b03_quantum_repeater.py::"
_R: dict[str, Any] = {"segments_param": "L", "levels_param": "n", "fidelity_param": "F1", "p1_param": "p1",
                      "p2_param": "p2", "eta_param": "eta"}

QUANTUM_REPEATER = ModelSpec(
    id="PM-557", name="Quantum repeater with nested purification", engine="E1", substrates=("none",),
    summary="Entanglement sent down a long fibre fades exponentially with distance. A quantum repeater "
            "cuts the line into short segments, makes an entangled pair on each, and joins neighbouring "
            "pairs by entanglement swapping; since each join and every imperfect operation lowers the "
            "quality, it purifies the joined pairs back up before joining again, level by level. The "
            "number of pairs needed then grows only polynomially with distance.",
    rule=QuantumRepeaterRule(**_R),
    variants={"no-purification": QuantumRepeaterRule(**_R, purify=False)},
    params=(
        ParamSpec(name="L", symbol="L", meaning="pairs connected at each level", lower=2.0, default=2.0,
                  default_origin="chosen", default_reason="the smallest nesting; N = L^n"),
        ParamSpec(name="n", symbol="n", meaning="nesting levels", lower=1.0, default=7.0, default_origin="source",
                  default_reason="N = 128 segments of 10 km: the 1280 km 'continental' distance of Table I"),
        ParamSpec(name="F1", symbol="F_1", meaning="fidelity of the elementary pairs (and the target)",
                  lower=0.25, upper=1.0, default=0.96, default_origin="source",
                  default_reason="the 96 % fidelity of Table I"),
        ParamSpec(name="p1", symbol="p_1", meaning="reliability of one-qubit operations", lower=0.5, upper=1.0,
                  default=0.995, default_origin="source", default_reason="Fig. 3(a)"),
        ParamSpec(name="p2", symbol="p_2", meaning="reliability of two-qubit operations", lower=0.5, upper=1.0,
                  default=0.995, default_origin="source", default_reason="Fig. 3(a)"),
        ParamSpec(name="eta", symbol="η", meaning="measurement quality", lower=0.5, upper=1.0, default=0.995,
                  default_origin="source", default_reason="Fig. 3(a)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.81.5932",
        implemented_from="H.-J. Briegel, W. Dür, J. I. Cirac, P. Zoller, 'Quantum repeaters for "
                         "communication', arXiv quant-ph/9803056v1 (1998), the authors' preprint of the "
                         "Phys. Rev. Lett. 81, 5932 (1998) article (all pages read)",
        url="https://arxiv.org/abs/quant-ph/9803056v1",
        read="full",
        locations="Nested purification protocol and Eq. (1); error models Eqs. (2)-(4); connection Eq. (5); "
                  "purification Eq. (6) and Fig. 2 (F_min, F_max); resources M, Fig. 3, Table I",
        notes="Only the purification scheme of Bennett et al. is given by formula in the source, so the "
              "Deutsch et al. scheme and the constant-auxiliary-pair variant (C) are not included. Each level "
              "purifies until the fidelity is at least F1 again. The success probability of Eq. (6) is "
              "taken as p2^2 times its printed denominator (checked against density matrices).",
    ),
    analytic=("qr_connection_fidelity", "qr_purification", "qr_purification_interval", "qr_resources"),
    verification=(
        _T + "test_connection_formula_matches_density_matrices",
        _T + "test_purification_formula_matches_density_matrices",
        _T + "test_purification_interval_and_connection_curve",
        _T + "test_fidelity_decays_exponentially_without_purification",
        _T + "test_nested_protocol_needs_polynomial_resources",
        _T + "test_copies_are_the_product_of_two_over_success",
        _T + "test_too_many_pairs_cannot_be_purified",
    ),
)

QUANTUM_REPEATER_SPECS = (QUANTUM_REPEATER,)
