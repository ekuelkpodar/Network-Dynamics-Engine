"""Specification of the quantum stochastic walk of batch B05 (PM-436, engine
E3).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, QuantumStochasticWalkRule, SourceRef

_T = "tests/verification/test_b05_qsw.py::"
_R: dict[str, Any] = {"rate_param": "gamma", "mix_param": "omega", "dt_param": "dt"}

QSW = ModelSpec(
    id="PM-436", name="Quantum stochastic walk", engine="E3",
    summary="A walker on a network follows a quantum master equation that mixes coherent quantum motion "
            "with random jumps along the links. At one end it is a quantum walk that spreads fast and "
            "shows interference; at the other it is an ordinary random walk; in between, and with other "
            "kinds of jumps, it gives spreading patterns that neither produces.",
    rule=QuantumStochasticWalkRule(**_R),
    variants={"single": QuantumStochasticWalkRule(**_R, jumps="single")},
    params=(
        ParamSpec(name="gamma", symbol="gamma", meaning="hopping rate of the generator M", lower=0.0,
                  default=1.0, default_origin="chosen", default_reason="the source states no value; 1 sets "
                                                                       "the time unit"),
        ParamSpec(name="omega", symbol="omega", meaning="mix between the quantum walk (0) and the jump "
                                                        "terms (1)", lower=0.0, upper=1.0, default=0.5,
                  default_origin="chosen", default_reason="midway along the source's interpolation (Fig. 2)"),
        ParamSpec(name="dt", symbol="dt", meaning="time between recorded states", lower=0.0, default=0.1,
                  default_origin="chosen", default_reason="50 records up to the source's t = 5 (Fig. 2)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreva.81.022323",
        implemented_from="C. A. Rodriguez-Rosario, J. D. Whitfield and A. Aspuru-Guzik, 'Quantum stochastic "
                         "walks: a generalization of classical random walks and quantum walks', arXiv "
                         "0905.2942v2, the authors' preprint of the Phys. Rev. A article (5 pages, read in full)",
        url="https://arxiv.org/pdf/0905.2942",
        read="full",
        locations="Eqs. (1)-(4); Table I (axioms 1-6); the CRW choice L_(k,k') = M_kk' |k><k'|; the single "
                  "operator L = sum M_kk' |k><k'|; the interpolation L_omega; Fig. 2 (line, t = 5)",
        notes="Read from the arXiv preprint; the registry cites Phys. Rev. A. The source's sign of M "
              "(-gamma on links, d gamma on the diagonal) is used as H; the classical choice then hops at "
              "rate gamma^2 per link (gamma at the default gamma = 1). The discrete-time walk is not built.",
    ),
    analytic=("qsw_generator", "qsw_rhs", "qsw_line_quantum", "qsw_line_classical", "qsw_evolve"),
    verification=(
        _T + "test_omega_zero_is_the_quantum_walk",
        _T + "test_omega_one_is_the_classical_walk",
        _T + "test_single_operator_gives_a_new_distribution",
        _T + "test_density_matrix_stays_valid",
    ),
)

QSW_SPECS = (QSW,)
