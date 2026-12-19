"""Specification of the network with dynamical synapses of batch B09
(PM-433, engine E4).  Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import DynamicalSynapseRule, ModelSpec, ParamSpec, SourceRef

_T = "tests/verification/test_b09_dynsyn.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("neurons", "alpha", "usage", "recovery",
                                                "external_input", "settle")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper,
                     default=default, default_origin=origin, default_reason=reason, **extra)


DYNSYN = ModelSpec(
    id="PM-433", name="Dynamical-synapse neural network", engine="E4",
    summary="Spiking neurons pass activity on through synapses that run short of transmitter "
            "whenever they are used and refill slowly while they are quiet. That wear and "
            "recovery pulls the average coupling of the network towards the value at which a "
            "spike sets off avalanches of every size, so the critical state is reached without "
            "anyone tuning for it.",
    rule=DynamicalSynapseRule(**_R),
    variants={"static-synapses": DynamicalSynapseRule(**_R, static=True)},
    substrates=("none",),
    params=(
        _p("neurons", "N", "neurons in the fully connected network", 300.0,
           "the N = 300 of Fig. 1", "source", lower=2.0),
        _p("alpha", "alpha", "fully recovered synaptic strength, as alpha = u J_max; in the "
           "static variant the uniform strength a0 itself", 1.4,
           "the range near alpha = 1.4 that Fig. 1 calls critical", "source"),
        _p("usage", "u", "fraction of the available transmitter a spike uses", 0.2,
           "the u = 0.2 of Figs. 1, 3 and 4", "source", upper=1.0),
        _p("recovery", "nu", "synaptic recovery time, in units of N drive intervals, so that "
           "tau_J = nu N", 10.0,
           "the nu = 10 of Figs. 1, 3 and 4", "source", lower=1.0),
        _p("external_input", "I_ext", "potential a driven neuron gains, with threshold theta = 1",
           0.025, "the I_ext = 0.025 of Fig. 1", "source", upper=1.0),
        _p("settle", "-", "steps left out of the avalanche statistics", 20000.0,
           "long enough for the mean strength to reach its fixed point at the default size"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys758",
        implemented_from="A. Levina, J. M. Herrmann and T. Geisel, 'Dynamical synapses causing "
                         "self-organized criticality in neural networks', Nature Physics 3 (2007) "
                         "857-860, the authors' own copy on arXiv (0712.1003v1), whose header "
                         "carries the journal reference",
        url="https://arxiv.org/abs/0712.1003",
        read="full",
        locations="The model of Eqs. 1 and 2, Figs. 1 to 4, the thermodynamic limit of Eq. 4, the "
                  "leaky generalisation of Eq. 5, and the Methods derivation of Eqs. 6 to 12",
        notes="The network of Eqs. 1 and 2, the avalanche-size distribution of Eq. 11, the "
              "mean-field self-consistency of Eqs. 7 and 12, the static rescaling of Fig. 3, the "
              "and the limit of Eq. 4 are built. The leaky generalisation of Eq. 5 is not: "
              "the source gives no value for its compensatory current C, on which the behaviour "
              "turns. The partially connected and "
              "small-world generalisations, which the source only reports numerically without "
              "parameters, are not. The text layer of the arXiv copy drops every letter c, so the "
              "wording was read with that in mind.",
    ),
    analytic=("unde.analytic_dynsyn.mean_strength",
              "unde.analytic_dynsyn.mean_isi",
              "unde.analytic_dynsyn.self_consistent",
              "unde.analytic_dynsyn.avalanche_pmf",
              "unde.analytic_dynsyn.mean_avalanche_size",
              "unde.analytic_dynsyn.limit_interval"),
    verification=(
        f"{_T}test_static_network_matches_equation_11",
        f"{_T}test_mean_avalanche_size_follows_the_static_law",
        f"{_T}test_simulation_sits_at_the_mean_field_fixed_point",
        f"{_T}test_avalanche_regimes_change_with_alpha",
        f"{_T}test_static_network_at_the_mean_strength_matches",
        f"{_T}test_large_networks_approach_the_critical_coupling",
    ),
)


DYNSYN_SPECS = (DYNSYN,)
