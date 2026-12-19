"""Analytic results for spike-timing-dependent plasticity, PM-328
(S. Song, K. D. Miller and L. F. Abbott, Nature Neuroscience 3 (2000)
919-926).

The model has no closed-form solution; what can be written down is the
modification function itself, the condition that makes it competitive,
and the balance of currents at threshold that the source uses to read
its simulations (Fig. 2d).
"""

from __future__ import annotations

import math

# the integrate-and-fire constants of Methods, taken there from ref. 37
TAU_M = 0.020      # membrane time constant, s
V_REST = -70.0     # resting potential, mV
V_THRESHOLD = -54.0
V_RESET = -60.0
E_EXCITATORY = 0.0
E_INHIBITORY = -70.0
TAU_SYNAPSE = 0.005  # decay of both synaptic conductances, s


def stdp_window(delta_t: float, a_plus: float, a_minus: float, tau_plus: float,
                tau_minus: float) -> float:
    """The modification function F of Section 1, in units of g_max.

    ``delta_t`` is the presynaptic spike time minus the postsynaptic one,
    so a negative value (presynaptic first) strengthens the synapse.
    """
    if tau_plus <= 0 or tau_minus <= 0:
        raise ValueError("the time constants of the window must be positive")
    if delta_t < 0:
        return a_plus * math.exp(delta_t / tau_plus)
    return -a_minus * math.exp(-delta_t / tau_minus)


def stdp_window_integral(a_plus: float, a_minus: float, tau_plus: float,
                         tau_minus: float) -> float:
    """Integral of F over all spacings, which must be negative to compete."""
    if tau_plus <= 0 or tau_minus <= 0:
        raise ValueError("the time constants of the window must be positive")
    return a_plus * tau_plus - a_minus * tau_minus


def stdp_is_competitive(a_plus: float, a_minus: float, tau_plus: float,
                        tau_minus: float) -> bool:
    """Whether A- tau- > A+ tau+, the source's condition for stability."""
    return stdp_window_integral(a_plus, a_minus, tau_plus, tau_minus) < 0.0


def mean_conductance(synapses: int, rate: float, peak: float,
                     tau_synapse: float = TAU_SYNAPSE) -> float:
    """Mean total conductance from ``synapses`` Poisson inputs at ``rate``.

    Each spike adds ``peak`` to a conductance that decays with
    ``tau_synapse``, so the mean of the sum is N r g tau.
    """
    if synapses < 0 or rate < 0 or peak < 0:
        raise ValueError("the inputs of the mean conductance must not be negative")
    return synapses * rate * peak * tau_synapse


def current_ratio_at_threshold(excitatory: float, inhibitory: float) -> float:
    """Inhibitory over excitatory current with the potential held at threshold.

    This is the measure of balance of Fig. 2d: the leak counts towards
    the inhibitory side, because it too pulls the potential down.
    """
    if excitatory <= 0:
        raise ValueError("the excitatory conductance must be positive")
    inhibitory_current = (inhibitory * (V_THRESHOLD - E_INHIBITORY)
                          + (V_THRESHOLD - V_REST))
    return inhibitory_current / (excitatory * (E_EXCITATORY - V_THRESHOLD))


def balanced_excitation(inhibitory: float) -> float:
    """Excitatory conductance that holds the mean potential at threshold.

    Solving the steady state of the membrane equation of Methods for the
    conductance that puts the potential exactly at threshold; a neuron
    driven harder than this fires regularly, one driven less fires on
    the fluctuations, which is the balanced regime of Section 2.
    """
    if inhibitory < 0:
        raise ValueError("the inhibitory conductance must not be negative")
    numerator = V_THRESHOLD - V_REST + inhibitory * (V_THRESHOLD - E_INHIBITORY)
    return numerator / (E_EXCITATORY - V_THRESHOLD)
