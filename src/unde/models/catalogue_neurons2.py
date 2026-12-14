"""Specs of the pulse-coupled oscillators of Mirollo and Strogatz (PM-062), the
network of integrate-and-fire neurons of Brunel (PM-071) and the balanced
network of two-state units of van Vreeswijk and Sompolinsky (PM-219).  All
three are run by the differential-equation engine through its hook for
schemes that advance themselves, under the registry's codes (E5, E5 and E1),
and without a network to give: each source defines its own coupling.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_PULSE = "tests/verification/test_e4_pulse_coupled.py::"
_BINARY = "tests/verification/test_e4_balanced_binary.py::"
_LIF = "tests/verification/test_e4_lif_network.py::"

_SIM_MS = "Section 3.4: the simulation of Figs. 5 and 6"
_FIG2 = "caption of Fig. 2"
_NO_SIZE = ("the source gives no population sizes (its theory is for sizes much larger than K); "
            "5000 keeps the wiring at about 20 million links and gives activities 1 to 4 per cent "
            "below the theory for an infinite network (measured; see REGISTRY_ISSUES 20.B.2)")
_BRUNEL_SIM = "Section 6: the network of the simulations of Fig. 8 and Table 1"
_BRUNEL_MODEL = "Section 2"

PULSE_COUPLED = ModelSpec(
    id="PM-062", name="Pulse-coupled oscillators", engine="E5",
    summary="Identical oscillators that each charge up towards a threshold, fire, and start again. "
            "When one fires it pulls all the others up by a fixed amount, or to the threshold if "
            "they are close. Because the charging curve flattens towards the top, oscillators that "
            "are pulled to the threshold stay together with the one that fired, groups grow, and in "
            "the end all fire at the same moment.",
    rule=OdeRule(system="pulse-coupled", variables=("phase",)),
    params=(
        ParamSpec(name="oscillators", symbol="N", meaning="number of oscillators, each coupled to all "
                  "the others", lower=2.0, upper=5000.0, default=100.0, default_origin="source",
                  default_reason=_SIM_MS + "; the upper bound is ours"),
        ParamSpec(name="rise", symbol="f", meaning="how the state x rises to the threshold 1 during a "
                  "cycle. leaky: Peskin's leaky integrator dx/dt = S0 − γ x (uses drive and leak). "
                  "logarithmic: x = ln(1 + (e^b − 1) φ) / b for the phase φ from 0 to 1 (uses "
                  "dissipation; the period is then the unit of time)", kind="choice",
                  choices=("leaky", "logarithmic"), default="leaky", default_origin="source",
                  default_reason=_SIM_MS + " uses Eq. 1.1; the other curve is Eq. 2.15"),
        ParamSpec(name="drive", symbol="S₀", meaning="constant input of the leaky integrator; must be "
                  "larger than the leak, or the state never reaches the threshold", lower=0.0,
                  default=2.0, default_origin="source", default_reason=_SIM_MS, source_symbol="S_0"),
        ParamSpec(name="leak", symbol="γ", meaning="leak rate of the leaky integrator", lower=0.0,
                  default=1.0, default_origin="source", default_reason=_SIM_MS),
        ParamSpec(name="dissipation", symbol="b", meaning="how strongly the logarithmic curve bends "
                  "(near 0: a straight line, no synchrony)", lower=0.0, upper=50.0, default=3.0,
                  default_origin="chosen",
                  default_reason="the source runs no simulation with this curve; its Figs. 3 and 4 "
                                 "draw b = 1, 3 and 10, and 3 is the middle one. The upper bound is ours"),
        ParamSpec(name="pulse", symbol="ε", meaning="amount by which a firing oscillator raises the "
                  "state of every other oscillator", lower=0.0, upper=1.0, default=0.3,
                  default_origin="source", default_reason=_SIM_MS),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1137/0150098",
        implemented_from="R. E. Mirollo and S. H. Strogatz, 'Synchronization of pulse-coupled "
                         "biological oscillators', SIAM Journal on Applied Mathematics 50(6), "
                         "1645-1662 (1990); the published article, as a scanned copy on a course "
                         "page of IASI-CNR",
        url="https://www.iasi.cnr.it/~vbonifaci/semcn/Mirollo1990.pdf",
        read="full",
        locations="Eqs. 1.1-1.2 (Peskin's model and the pulse rule); Section 2.1 (the general curve "
                  "f and its inverse g); Eqs. 2.1-2.2 (firing map and return map of two "
                  "oscillators); Section 2.5, Eqs. 2.10-2.17 (the solvable curve, its return map "
                  "and fixed point); Section 3.4 (the simulation: N = 100, S0 = 2, γ = 1, ε = 0.3, "
                  "uniform random states, and the two conventions for absorbed oscillators and "
                  "group pulses; Figs. 5-6); Theorems 3.1-3.2 (synchrony for almost all starts)",
        notes="All 18 pages were read (text, equations, captions; the text layer of the scan is "
              "poor, so the equations were read from the page images). The Example of Section 2.1 "
              "prints f(φ) = C (1 − e^{−γφ}) with C = 1 − e^{−γ}; f(1) = 1 needs C = 1/(1 − e^{−γ}), "
              "and with a period T other than 1 the exponent is γTφ: the implementation takes the "
              "curve from Eq. 1.1 itself (REGISTRY_ISSUES 20.B.1). The registry assigns the model "
              "to engine E5 (point processes) and to a static network. It keeps the code E5 and is "
              "run by the differential-equation engine registered under that code, through its "
              "hook for schemes that advance themselves; the scheme is exact, firing by firing. "
              "The source defines and proves the model for all-to-all coupling only; other "
              "networks are named in its Section 4.2.1 as future work, where 'absorptions' no "
              "longer exist, so no network can be given. The run follows the two conventions of "
              "the source's simulation: an oscillator pulled to the threshold does not fire at "
              "that moment and joins the group that fired; a group of m oscillators pulls with "
              "m ε. The alternative conventions the source mentions (chain reactions, "
              "non-additive pulses) are not implemented.",
    ),
    analytic=("pulse_coupled_period", "pulse_coupled_firing_map", "pulse_coupled_fixed_point"),
    verification=(
        _PULSE + "test_two_oscillators_follow_the_firing_map",
        _PULSE + "test_return_map_and_fixed_point_of_the_solvable_curve",
        _PULSE + "test_engine_repeats_a_direct_integration_of_peskins_equation",
        _PULSE + "test_population_synchronizes_as_in_section_3_4",
        _PULSE + "test_no_synchrony_without_pulses_and_absorption_at_strong_pulses",
    ),
    notes="Runs without a network: every oscillator is coupled to all the others. A run needs a "
          "time limit. With the leaky curve the time is that of dx/dt = S0 − γ x and one cycle "
          "lasts T = ln(S0/(S0 − γ))/γ (0.693 for the defaults); with the logarithmic curve one "
          "cycle lasts 1. A row of the output covers 1/200 of the time limit; a limit of 20 "
          "cycles gives rows of a tenth of a cycle, the bins of the source's Fig. 5. Once all "
          "oscillators fire together nothing changes any more.",
)

LIF_NETWORK = ModelSpec(
    id="PM-071", name="Leaky integrate-and-fire network", engine="E5",
    summary="Excitatory and inhibitory neurons, each a leaky integrator of the pulses it receives: "
            "a pulse from an excitatory neuron raises its potential, one from an inhibitory neuron "
            "lowers it, and between pulses the potential decays. At a threshold the neuron fires, "
            "rests briefly and restarts. Every neuron listens to a fixed number of randomly chosen "
            "others and to random input from outside. Depending on the strength of inhibition and "
            "of the outside input the network fires regularly and in step, irregularly at a steady "
            "overall rate, or irregularly with a fast or slow rhythm of the overall rate.",
    rule=OdeRule(system="lif-network", variables=("V",)),
    params=(
        ParamSpec(name="n_excitatory", symbol="N_E", meaning="number of excitatory neurons", lower=2.0,
                  upper=200000.0, default=10000.0, default_origin="source",
                  default_reason=_BRUNEL_SIM + "; the upper bound is ours"),
        ParamSpec(name="n_inhibitory", symbol="N_I", meaning="number of inhibitory neurons", lower=0.0,
                  upper=200000.0, default=2500.0, default_origin="source",
                  default_reason=_BRUNEL_SIM + " (a quarter of the excitatory ones, Section 2); the "
                                               "upper bound is ours"),
        ParamSpec(name="connection_probability", symbol="ε", meaning="share of the neurons of each "
                  "kind that send to a given neuron: every neuron receives exactly C_E = ε N_E "
                  "excitatory and C_I = ε N_I inhibitory connections (rounded), and C_E external "
                  "ones", lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason=_BRUNEL_SIM + " (C_E = 1000)"),
        ParamSpec(name="psp_amplitude", symbol="J", meaning="jump of the potential at the arrival of "
                  "an excitatory pulse, recurrent or external", unit="mV", lower=0.001, upper=20.0,
                  default=0.1, default_origin="source",
                  default_reason=_BRUNEL_SIM + "; the bounds are ours"),
        ParamSpec(name="relative_inhibition", symbol="g", meaning="strength of an inhibitory pulse "
                  "relative to an excitatory one: it lowers the potential by g J. With four times "
                  "fewer inhibitory inputs, inhibition dominates above g = 4", lower=0.0,
                  upper=100.0, default=5.0, default_origin="source",
                  default_reason="Fig. 8C and Table 1, the asynchronous irregular state "
                                 "(g = 5, ν_ext/ν_thr = 2); the upper bound is ours"),
        ParamSpec(name="external_rate_ratio", symbol="ν_ext/ν_thr", meaning="rate of each external "
                  "synapse in units of ν_thr = θ/(J C_E τ), the rate at which the mean external "
                  "input alone reaches the threshold", lower=0.0, upper=100.0, default=2.0,
                  default_origin="source",
                  default_reason="Fig. 8C and Table 1, the asynchronous irregular state "
                                 "(g = 5, ν_ext/ν_thr = 2); the upper bound is ours"),
        ParamSpec(name="delay", symbol="D", meaning="time between a spike and the arrival of its "
                  "pulses", unit="ms", lower=0.1, upper=100.0, default=1.5, default_origin="source",
                  default_reason=_BRUNEL_SIM + "; the bounds are ours (the exact scheme needs a "
                                               "positive delay)"),
        ParamSpec(name="membrane_time", symbol="τ", meaning="time constant of the decay of the "
                  "potential", unit="ms", lower=0.1, upper=1000.0, default=20.0,
                  default_origin="source", default_reason=_BRUNEL_MODEL + " (τ_E = 20 ms); the bounds are ours"),
        ParamSpec(name="threshold", symbol="θ", meaning="potential at which a neuron fires", unit="mV",
                  lower=0.001, upper=1000.0, default=20.0, default_origin="source",
                  default_reason=_BRUNEL_MODEL + "; the bounds are ours"),
        ParamSpec(name="reset_potential", symbol="V_r", meaning="potential from which a neuron "
                  "restarts after a spike; must be below the threshold", unit="mV", lower=-1000.0,
                  upper=1000.0, default=10.0, default_origin="source",
                  default_reason=_BRUNEL_MODEL + "; the bounds are ours"),
        ParamSpec(name="refractory_time", symbol="τ_rp", meaning="time after a spike during which the "
                  "neuron ignores all pulses", unit="ms", lower=0.1, upper=1000.0, default=2.0,
                  default_origin="source",
                  default_reason=_BRUNEL_MODEL + "; the bounds are ours (the scheme reserves room "
                                                 "for the spikes of one delay)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1023/a:1008925309027",
        implemented_from="N. Brunel, 'Dynamics of sparsely connected networks of excitatory and "
                         "inhibitory spiking neurons', Journal of Computational Neuroscience 8, "
                         "183-208 (2000); the published article (the author's file brunel00JCNS.pdf, "
                         "the one listed in the Bocconi repository), as a copy on a university "
                         "course archive",
        url="https://neuro.bstu.by/ai/To-dom/My_research/Papers-2.1-done/LIF/Recurrent-not-copy/0/Ref/brunel00JCNS.pdf",
        read="sections",
        locations="Section 2 (the model: Eqs. 1-2, the wiring, the external Poisson input, "
                  "threshold, reset and refractory period, ν_thr, models A and B, the parameter "
                  "values); Section 3 up to Eq. 5; Section 4.1 with Eqs. 19-24 and Fig. 1 (the "
                  "stationary rates); Sections 5.1-5.3 (the three instabilities, read for the "
                  "regimes); Section 6 with Table 1 and Figs. 7-9 (the simulations: sizes, "
                  "parameters, rates and frequencies); Section 7, first part (each neuron "
                  "receives exactly the same number of inputs); Appendix A.1-A.2",
        notes="Read in full: Sections 1, 2, 4.1, 6 and the first page of Section 7; read for their "
              "statements, not checked line by line: Sections 3, 4.2, 5 and the appendices beyond "
              "A.2. Only model A (identical excitatory and inhibitory neurons, one delay) is "
              "implemented; model B (different time constants, strengths and delays for the two "
              "kinds) and randomly distributed delays (Section 5.2) are not. The source does not "
              "say how its simulations were computed (time step, starting potentials). The "
              "implementation solves Eqs. 1-2 exactly, pulse by pulse, and starts every neuron at "
              "rest (V = 0); with the parameters of Fig. 8 it gives 38.4, 63.3 and 5.8 Hz in "
              "states C, B and D against the source's simulated 37.7, 60.7 and 5.5 Hz, and "
              "global rhythms near 173 and 20 to 26 Hz against 180 and 22 Hz (REGISTRY_ISSUES "
              "20.B.3). "
              "The registry assigns the model to engine E5 (point processes) and to static and "
              "adaptive networks. It keeps the code E5 and is run by the differential-equation "
              "engine registered under that code, through its hook for schemes that advance "
              "themselves, and without a network to give: the source's network is its own random "
              "wiring with a fixed number of inputs per neuron and a division into excitatory "
              "and inhibitory neurons, which a given network does not have. The source has no "
              "adaptive (changing) network.",
    ),
    analytic=("brunel_threshold_rate", "brunel_stationary_rates", "brunel_rate_estimate"),
    verification=(
        _LIF + "test_potential_without_spikes_has_the_moments_of_shot_noise",
        _LIF + "test_stationary_rates_of_eq_21_reproduce_table_1",
        _LIF + "test_simple_estimates_of_eqs_23_24",
        _LIF + "test_small_network_follows_eq_21_and_fires_irregularly",
        _LIF + "test_denser_network_keeps_to_eq_21",
        _LIF + "test_simulation_reproduces_table_1_and_fig_8",
    ),
    notes="Runs without a network: the wiring is drawn inside the model, afresh for every "
          "realisation. Time is in milliseconds, potentials in mV, rates in spikes per neuron per "
          "second; a run needs a time limit. The default network is the source's (12 500 neurons, "
          "15.6 million connections): it takes 20 to 35 seconds of computing per second of model "
          "time, plus about a second to draw the wiring. To try the model quickly, use "
          "n_excitatory = 2000, n_inhibitory = 500 and psp_amplitude = 0.2 (C_E = 200 inputs, each "
          "twice as strong): about 1.5 seconds of computing per second of model time, and 64 Hz "
          "where Eqs. 20-21 give 63. All neurons start at rest.",
)

BALANCED_NETWORK = ModelSpec(
    id="PM-219", name="Balanced excitatory–inhibitory network", engine="E1",
    summary="Units that are either active or quiescent, some excitatory and some inhibitory, wired "
            "at random with strong connections: a unit needs only about the square root of its "
            "number of inputs to cross its threshold. The excitatory and inhibitory inputs of a "
            "unit are each much larger than the threshold, and the activity of the two "
            "populations settles where they nearly cancel. What is left fluctuates around the "
            "threshold, so the units switch on and off irregularly although nothing in the "
            "network is random once it is wired, except the order in which units are updated.",
    rule=OdeRule(system="balanced-binary", variables=("state",)),
    params=(
        ParamSpec(name="n_excitatory", symbol="N_E", meaning="number of excitatory units", lower=1.0,
                  upper=200000.0, default=5000.0, default_origin="chosen", default_reason=_NO_SIZE),
        ParamSpec(name="n_inhibitory", symbol="N_I", meaning="number of inhibitory units", lower=1.0,
                  upper=200000.0, default=5000.0, default_origin="chosen", default_reason=_NO_SIZE),
        ParamSpec(name="k_inputs", symbol="K", meaning="mean number of inputs a unit receives from "
                  "each population: a unit of a population of size N sends to any other unit with "
                  "probability K/N", lower=1.0, upper=200000.0, default=1000.0,
                  default_origin="source", default_reason=_FIG2),
        ParamSpec(name="external_activity", symbol="m₀", meaning="activity of the units outside the "
                  "network; a unit of population k receives the constant input K·J_k0·m₀ from "
                  "them", lower=0.0, upper=1.0, default=0.08, default_origin="source",
                  default_reason=_FIG2 + ", panel A", source_symbol="m_0"),
        ParamSpec(name="j_e0", symbol="J_E0", meaning="strength of an external input onto an "
                  "excitatory unit", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="j_i0", symbol="J_I0", meaning="strength of an external input onto an "
                  "inhibitory unit", lower=0.0, default=0.8, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="j_ee", symbol="J_EE", meaning="strength of a connection from an excitatory "
                  "unit onto an excitatory unit", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="j_ie", symbol="J_IE", meaning="strength of a connection from an excitatory "
                  "unit onto an inhibitory unit", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="j_ei", symbol="J_EI", meaning="strength of a connection from an inhibitory "
                  "unit onto an excitatory unit (negative)", upper=0.0, default=-2.0,
                  default_origin="source", default_reason=_FIG2),
        ParamSpec(name="j_ii", symbol="J_II", meaning="strength of a connection from an inhibitory "
                  "unit onto an inhibitory unit (negative)", upper=0.0, default=-1.8,
                  default_origin="source", default_reason=_FIG2),
        ParamSpec(name="theta_e", symbol="θ_E", meaning="lowest threshold of an excitatory unit, in "
                  "units of √K", lower=0.0, default=1.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="theta_i", symbol="θ_I", meaning="lowest threshold of an inhibitory unit, in "
                  "units of √K", lower=0.0, default=0.8, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="threshold_spread", symbol="D", meaning="the thresholds of population k are "
                  "spread evenly between θ_k √K and (θ_k + D) √K", lower=0.0, default=0.3,
                  default_origin="source", default_reason=_FIG2 + " and note 7"),
        ParamSpec(name="inhibitory_time", symbol="τ", meaning="mean time between two updates of an "
                  "inhibitory unit; an excitatory unit is updated once per unit of time on "
                  "average", lower=0.01, upper=100.0, default=0.9, default_origin="source",
                  default_reason=_FIG2 + ", panel A, and note 6; the bounds are ours"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.274.5293.1724",
        implemented_from="C. van Vreeswijk and H. Sompolinsky, 'Chaos in neuronal networks with "
                         "balanced excitatory and inhibitory activity', Science 274, 1724-1726 "
                         "(1996); the published article, as a copy on a course page of UCSD",
        url="https://neurophysics.ucsd.edu/courses/physics_171/Vreeswijk_Sompolinsky.pdf",
        read="full",
        locations="the main text (two-state units updated one at a time, active when the input "
                  "exceeds the threshold; the constant external input); note 6 (the unit to update "
                  "is chosen at random; the time scales 1 and τ); note 7 (connection "
                  "probabilities K/N, strengths J_kl, thresholds uniform between θ_k √K and "
                  "(θ_k + D) √K); note 8 with Eqs. 1-2 (mean and variance of the input); note 10 "
                  "with Eq. 3 (the linear relation of the balanced state); the caption of Fig. 2 "
                  "(parameter values)",
        notes="All three pages were read, with the notes and captions; the figures were measured "
              "only as far as said here. The source is a short report: it states the rule in "
              "full but gives no population sizes and no starting state. The implementation "
              "starts with all units quiescent and draws the wiring by the stated "
              "probabilities, without connections of a unit to itself. Note 7 gives external "
              "units a connection probability too, while the text and note 8 say that the "
              "external input is constant and does not fluctuate: every unit of population k "
              "receives exactly K J_k0 m0. Fig. 2B of the source does not follow from its "
              "printed parameters: with them Eq. 3 gives m_E = m_I = m0 − 1/√K, slopes of 1, "
              "while the figure shows slopes of about 1.7 and 1.4; the simulation agrees with "
              "Eq. 3 and with the Gaussian theory of Eqs. 1-2 (REGISTRY_ISSUES 20.B.2). The "
              "registry assigns the model to engine E1 and to a static network. It keeps the "
              "code E1 and is run by the differential-equation engine registered under that "
              "code, through its hook for schemes that advance themselves, and without a "
              "network to give: the source's network is its own random wiring between two "
              "populations with one strength per pair of populations.",
    ),
    analytic=("balanced_linear_rates", "balanced_gaussian_rates"),
    verification=(
        _BINARY + "test_fully_connected_units_match_the_exact_markov_chain",
        _BINARY + "test_linear_relation_of_eq_3_by_hand",
        _BINARY + "test_activities_follow_the_gaussian_theory_of_eqs_1_2",
        _BINARY + "test_balance_large_inputs_cancel_and_rates_rise_linearly",
    ),
    notes="Runs without a network: the wiring and the thresholds are drawn inside the model, "
          "afresh for every realisation. A run needs a time limit; one unit of time is the mean "
          "time between two updates of an excitatory unit (the source reads it as about 10 ms). "
          "All units start quiescent. With fewer inputs per unit (K of a few hundred or less) the "
          "external input K·J·m₀ may stay below every threshold, and then nothing ever turns on.",
)

NEURONS2_SPECS = (PULSE_COUPLED, LIF_NETWORK, BALANCED_NETWORK)
