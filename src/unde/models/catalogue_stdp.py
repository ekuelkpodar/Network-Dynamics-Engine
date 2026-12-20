"""Specification of the spike-timing-dependent plasticity network of
batch B09 (PM-328, engine E4).  Listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from typing import Any

from ..spec import ModelSpec, ParamSpec, SourceRef, StdpRule

_T = "tests/verification/test_b09_stdp.py::"
_R: dict[str, Any] = {f"{k}_param": k for k in ("n_exc", "n_inh", "rate_exc", "rate_inh", "rate_high",
                                                "g_max", "g_inh", "a_plus", "ratio", "tau_stdp",
                                                "correlation", "tau_c", "start_fraction", "dt",
                                                "block")}


def _p(name: str, symbol: str, meaning: str, default: float, reason: str, origin: str = "chosen",
       unit: str | None = None, lower: float = 0.0, upper: float | None = None) -> ParamSpec:
    extra = {} if unit is None else {"unit": unit}
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, lower=lower, upper=upper, default=default,
                     default_origin=origin, default_reason=reason, **extra)


STDP = ModelSpec(
    id="PM-328", name="Spike-timing-dependent plasticity network", engine="E4",
    summary="A synapse is strengthened when it fires just before the cell it feeds, and weakened "
            "when it fires just after. Nothing keeps the synapses in check from outside, yet they "
            "settle: each one ends up either nearly silent or at full strength, and the cell is "
            "left firing irregularly, with the inputs that best predict its spikes the strongest.",
    rule=StdpRule(**_R),
    variants={"correlated-input": StdpRule(**_R, correlated=True),
              "spread-rates": StdpRule(**_R, rate_spread=True),
              "frozen-synapses": StdpRule(**_R, frozen=True)},
    substrates=("none",),
    params=(
        _p("n_exc", "N", "number of excitatory synapses", 1000.0,
           "N = 1000 excitatory synapses", origin="source", lower=1.0, upper=20000.0),
        _p("n_inh", "N_in", "number of inhibitory synapses", 200.0,
           "200 inhibitory synapses", origin="source", upper=20000.0),
        _p("rate_exc", "r", "firing rate of each excitatory input", 10.0,
           "10 Hz, the rate of Figs. 2a and 5; Fig. 2b uses 40 Hz", origin="source", unit="Hz",
           upper=1000.0),
        _p("rate_inh", "r_in", "firing rate of each inhibitory input", 10.0,
           "the inhibitory inputs fire at a fixed 10 Hz", origin="source", unit="Hz", upper=1000.0),
        _p("rate_high", "r_max", "top of the spread of input rates (that variant only)", 40.0,
           "Fig. 5c spreads the rates from 10 to 40 Hz", origin="source", unit="Hz", upper=1000.0),
        _p("g_max", "g_max", "largest peak conductance a synapse may reach", 0.015,
           "g_max = 0.015 in units of the leak conductance; Fig. 2f uses 0.035", origin="source",
           upper=1.0),
        _p("g_inh", "g_in", "peak conductance of an inhibitory synapse", 0.05,
           "g_in = 0.05, held fixed throughout", origin="source", upper=1.0),
        _p("a_plus", "A_+", "strengthening from one spike pair, as a share of g_max", 0.005,
           "A_+ = 0.005, except Fig. 2f where it is 0.02", origin="source", upper=1.0),
        _p("ratio", "A_-/A_+", "weakening over strengthening", 1.05,
           "A_-/A_+ = 1.05; the rule only competes while this is above one", origin="source",
           lower=0.5, upper=5.0),
        _p("tau_stdp", "tau", "decay of the two plasticity traces", 0.020,
           "tau_+ = tau_- = 20 ms throughout", origin="source", unit="s", upper=1.0),
        _p("correlation", "c_max", "largest correlation parameter (that variant only)", 0.2,
           "Fig. 5a spreads c_a from zero to 0.2", origin="source", upper=0.49),
        _p("tau_c", "tau_c", "decay time of the input correlations (that variant only)", 0.020,
           "20 ms in Fig. 5a; Fig. 5b uses 200 ms, where the effect disappears", origin="source",
           unit="s", upper=10.0),
        _p("start_fraction", "g(0)/g_max", "conductance every synapse starts at", 1.0,
           "the simulations start every synapse at g_max; the steady state does not depend on this",
           origin="source", upper=1.0),
        _p("dt", "dt", "integration step of the membrane equation", 0.0002,
           "the source gives no step; 0.2 ms keeps the output rate within a few Hz of the rate at "
           "0.1 ms, while a 0.5 ms step leaves the neuron firing about twice as fast", unit="s",
           upper=0.001),
        _p("block", "block", "simulated time recorded as one step", 1.0,
           "one second a row, which is short against the hundred seconds the source needs for "
           "convergence", unit="s", upper=100.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/78829",
        implemented_from="S. Song, K. D. Miller and L. F. Abbott, 'Competitive Hebbian learning "
                         "through spike-timing-dependent synaptic plasticity', Nature Neuroscience 3 "
                         "(2000) 919-926, the copy on the second author's laboratory site at "
                         "Columbia University",
        url="https://ctn.zuckermaninstitute.columbia.edu/sites/default/files/content/PDFs%20Miller/"
            "Competitive%20Hebbian%20learning%20through%20spike-timing-dependent%20synaptic%20"
            "plasticity.pdf",
        read="full",
        locations="Section 1 for the modification function F, Section 2 (Figs. 2 and 3) for the "
                  "balanced state, the correlation and rate results of Fig. 5, and Methods for the "
                  "integrate-and-fire neuron, the trace implementation and the correlated rates",
        notes="The integrate-and-fire neuron, the trace form of the rule, the correlated inputs of "
              "Figs. 5a and 5b, the spread of rates of Fig. 5c and a frozen-synapse comparison are "
              "built. The latency bursts of Fig. 4 and the spread of input variability of Fig. 5d "
              "are not built.",
    ),
    analytic=("stdp_window", "stdp_window_integral", "stdp_is_competitive", "mean_conductance",
              "current_ratio_at_threshold", "balanced_excitation"),
    verification=(
        _T + "test_modification_window",
        _T + "test_conductances_split_in_two",
        _T + "test_total_excitation_is_held_steady",
        _T + "test_firing_rate_is_regulated",
        _T + "test_weakening_must_dominate",
        _T + "test_correlated_inputs_are_strengthened",
    ),
)

STDP_SPECS = (STDP,)
