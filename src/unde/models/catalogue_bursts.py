"""Specs of the network of spiking neurons of Izhikevich (PM-121) and of the
SEIZ model of news and rumours (PM-165), both run by the differential-equation
engine without a network to give (under the registry's codes E5 and E1), and the reason why the CASCADE model (PM-126) is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_IZH = "tests/verification/test_e4_izhikevich_network.py::"
_SEIZ = "tests/verification/test_e4_seiz.py::"
_PROGRAM = "the program printed in Section IV"
_NO_VALUES = ("the source fits every rate, probability and initial number to its tweet counts and "
              "prints none of the fitted values (only three ratios for one event, Table 4). ")

IZHIKEVICH_NETWORK = ModelSpec(
    id="PM-121", name="Izhikevich network", engine="E5",
    summary="Spiking neurons with two variables each, a membrane potential and a slower recovery "
            "variable, and a reset after every spike. Four numbers per neuron decide whether it "
            "fires regularly, in bursts or fast. Excitatory and inhibitory neurons are all "
            "connected to each other with random strengths and driven by noise; the network "
            "fires irregularly at a few spikes per neuron per second, with episodes in which "
            "many neurons fire together.",
    rule=OdeRule(system="izhikevich-network", variables=("v",)),
    params=(
        ParamSpec(name="n_excitatory", symbol="Ne", meaning="number of excitatory neurons", lower=0.0,
                  upper=3000.0, default=800.0, default_origin="source", default_reason=_PROGRAM),
        ParamSpec(name="n_inhibitory", symbol="Ni", meaning="number of inhibitory neurons", lower=0.0,
                  upper=3000.0, default=200.0, default_origin="source", default_reason=_PROGRAM),
        ParamSpec(name="excitatory_weight", symbol="", meaning="largest strength of a connection from "
                  "an excitatory neuron: each is drawn uniformly between 0 and this value and is "
                  "added to the input of the receiving neuron when the sender fires", unit="mV",
                  lower=0.0, upper=1000.0, default=0.5, default_origin="source",
                  default_reason=_PROGRAM + " (S = [0.5*rand, -rand]); the upper bound is ours"),
        ParamSpec(name="inhibitory_weight", symbol="", meaning="largest strength of a connection from "
                  "an inhibitory neuron: each is drawn uniformly between 0 and this value and is "
                  "subtracted from the input of the receiving neuron when the sender fires",
                  unit="mV", lower=0.0, upper=1000.0, default=1.0, default_origin="source",
                  default_reason=_PROGRAM + " (S = [0.5*rand, -rand]); the upper bound is ours"),
        ParamSpec(name="excitatory_input", symbol="", meaning="strength of the noisy (thalamic) input "
                  "to an excitatory neuron: every millisecond it receives a normal variate times "
                  "this value", lower=0.0, upper=1000.0, default=5.0, default_origin="source",
                  default_reason=_PROGRAM + " (I = [5*randn; 2*randn]); the upper bound is ours"),
        ParamSpec(name="inhibitory_input", symbol="", meaning="strength of the noisy (thalamic) input "
                  "to an inhibitory neuron", lower=0.0, upper=1000.0, default=2.0,
                  default_origin="source",
                  default_reason=_PROGRAM + " (I = [5*randn; 2*randn]); the upper bound is ours"),
        ParamSpec(name="constant_input", symbol="I", meaning="constant current added to the input of "
                  "every neuron", lower=-1000.0, upper=1000.0, default=0.0, default_origin="source",
                  default_reason="the program of Section IV has no constant current. Section II "
                                 "delivers 'injected dc-currents' through the same variable I, and "
                                 "Fig. 2 uses a step of I = 10 for single neurons"),
        ParamSpec(name="heterogeneity", symbol="", meaning="how much the neurons differ: excitatory "
                  "neuron i has (c, d) = (c_excitatory, d_excitatory) + heterogeneity × (15, −6) × "
                  "r², inhibitory neuron i has (a, b) = (a_inhibitory, b_inhibitory) + "
                  "heterogeneity × (0.08, −0.05) × r, with r uniform between 0 and 1 for each "
                  "neuron. 0: all neurons of a kind are alike", lower=0.0, upper=1.0, default=1.0,
                  default_origin="source",
                  default_reason="Section IV, the paragraph before the program, gives the spreads "
                                 "(15, −6) r² and (0.08, −0.05) r; the factor in front of them is "
                                 "ours and is 1 in the source"),
        ParamSpec(name="a_excitatory", symbol="a", meaning="rate of the recovery variable of an "
                  "excitatory neuron (smaller: slower recovery)", unit="1/ms", lower=0.0, upper=1.0,
                  default=0.02, default_origin="source",
                  default_reason="Section IV: excitatory cells have (a, b) = (0.02, 0.2)"),
        ParamSpec(name="b_excitatory", symbol="b", meaning="sensitivity of the recovery variable of an "
                  "excitatory neuron to the membrane potential", lower=-1.0, upper=1.0, default=0.2,
                  default_origin="source",
                  default_reason="Section IV: excitatory cells have (a, b) = (0.02, 0.2)"),
        ParamSpec(name="c_excitatory", symbol="c", meaning="membrane potential of an excitatory neuron "
                  "just after a spike (for the neuron with r = 0)", unit="mV", lower=-200.0,
                  upper=29.0, default=-65.0, default_origin="source",
                  default_reason="Section IV: (c, d) = (−65, 8) + (15, −6) r², the regular spiking "
                                 "cell for r = 0"),
        ParamSpec(name="d_excitatory", symbol="d", meaning="jump of the recovery variable of an "
                  "excitatory neuron at a spike (for the neuron with r = 0)", lower=-100.0,
                  upper=100.0, default=8.0, default_origin="source",
                  default_reason="Section IV: (c, d) = (−65, 8) + (15, −6) r²"),
        ParamSpec(name="a_inhibitory", symbol="a", meaning="rate of the recovery variable of an "
                  "inhibitory neuron (for the neuron with r = 0)", unit="1/ms", lower=0.0, upper=1.0,
                  default=0.02, default_origin="source",
                  default_reason="Section IV: (a, b) = (0.02, 0.25) + (0.08, −0.05) r"),
        ParamSpec(name="b_inhibitory", symbol="b", meaning="sensitivity of the recovery variable of an "
                  "inhibitory neuron to the membrane potential (for the neuron with r = 0)",
                  lower=-1.0, upper=1.0, default=0.25, default_origin="source",
                  default_reason="Section IV: (a, b) = (0.02, 0.25) + (0.08, −0.05) r"),
        ParamSpec(name="c_inhibitory", symbol="c", meaning="membrane potential of an inhibitory neuron "
                  "just after a spike", unit="mV", lower=-200.0, upper=29.0, default=-65.0,
                  default_origin="source", default_reason="Section IV: (c, d) = (−65, 2)"),
        ParamSpec(name="d_inhibitory", symbol="d", meaning="jump of the recovery variable of an "
                  "inhibitory neuron at a spike", lower=-100.0, upper=100.0, default=2.0,
                  default_origin="source", default_reason="Section IV: (c, d) = (−65, 2)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tnn.2003.820440",
        implemented_from="E. M. Izhikevich, 'Simple model of spiking neurons', IEEE Transactions on "
                         "Neural Networks 14(6), 1569-1572 (2003); the published article, as the "
                         "copy on the author's own site",
        url="https://www.izhikevich.org/publications/spikes.pdf",
        read="full",
        locations="Eqs. 1-3 (the neuron and its reset); Section II (meaning and typical values of a, "
                  "b, c, d); Section III (the parameter values of the cell types); Section IV "
                  "(heterogeneity of the neurons, the pulse coupling through the matrix S, the "
                  "printed program: sizes, weights, inputs, initial values, order of the steps, "
                  "step lengths; the mean rate of about 8 Hz and the rhythms of Fig. 3)",
        notes="All four pages were read (text, equations, captions, the program); the figures "
              "themselves were not measured, and the parameter values that appear only inside "
              "Fig. 2 as an image were not used. The implementation follows the printed program "
              "line for line, with its step of 1 ms (two half steps for v); the step is not a "
              "parameter, because the program gives the noise per step and the source does not "
              "say how it would change with the step. The registry assigns the model to engine E5 "
              "(point processes) and to a static network. It keeps the code E5 and is run by the "
              "differential-equation engine (the one of E4, registered under E5 for this kind "
              "of rule), like the other network of integrate-and-fire neurons of the "
              "catalogue, through that engine's hook for fixed-step schemes with resets; and "
              "without a network to give, because the "
              "source's network is its random weight matrix between all pairs, which the engine "
              "draws. Running it on a given weighted network is not implemented: the source's "
              "program does not say which neurons of a given network would be inhibitory. The "
              "numbers of neurons, the weights and inputs, and a constant current can be set. "
              "The source's random numbers are those of its program run in its own software, so "
              "a run cannot be compared with the paper spike by spike. See REGISTRY_ISSUES 18.F.1.",
    ),
    analytic=("izhikevich_rest_potential", "izhikevich_threshold_current"),
    verification=(
        _IZH + "test_first_steps_of_one_neuron_by_hand",
        _IZH + "test_engine_repeats_a_transcription_of_the_printed_program",
        _IZH + "test_resting_potential_and_onset_of_firing",
        _IZH + "test_cell_types_of_section_iii",
        _IZH + "test_network_fires_at_about_8_hz_with_an_alpha_rhythm",
    ),
    notes="Runs without a network: the neurons and their connections are drawn inside the model, "
          "afresh for every realisation. Time is in milliseconds and advances in steps of 1 ms; a "
          "run needs a time limit, and a row of the output covers 1/200 of it (5 ms for a run of "
          "1000 ms; give a limit of at least 200 ms). Potentials are in mV. One neuron alone "
          "(n_excitatory = 1, n_inhibitory = 0, no noise, a constant input) shows the firing "
          "patterns of the source's cell types at the program's resolution of 1 ms; the source's "
          "Fig. 2 used 0.1 ms.",
)

SEIZ_RUMOR = ModelSpec(
    id="PM-165", name="SEIZ rumor", engine="E1",
    summary="A story spreads in a mixed population of four groups: susceptible users have not heard "
            "it, infected users have posted about it, skeptics have heard it and do not post, and "
            "exposed users have heard it and may post later. A susceptible user who meets an "
            "infected one posts at once or becomes exposed; one who meets a skeptic becomes a "
            "skeptic or becomes exposed. Exposed users post after a delay or after further "
            "contact with infected users.",
    rule=OdeRule(system="seiz", variables=("S", "E", "I", "Z")),
    params=(
        ParamSpec(name="contact_rate", symbol="β", meaning="rate at which a susceptible individual "
                  "meets infected ones (per unit of time, when everyone is infected)", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "1 sets the unit of time: one contact with the "
                                              "infected per unit of time"),
        ParamSpec(name="skeptic_contact_rate", symbol="b", meaning="rate at which a susceptible "
                  "individual meets skeptics", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "Equal to the contact rate with the infected, so "
                                              "that neither group is favoured"),
        ParamSpec(name="exposed_contact_rate", symbol="ρ", meaning="rate at which an exposed "
                  "individual meets infected ones and then becomes infected", lower=0.0,
                  default=0.5, default_origin="chosen",
                  default_reason=_NO_VALUES + "Half the contact rate: an illustrative value"),
        ParamSpec(name="incubation_rate", symbol="ε", meaning="rate at which an exposed individual "
                  "becomes infected without further contact; 1/ε is the mean delay", lower=0.0,
                  default=0.2, default_origin="chosen",
                  default_reason=_NO_VALUES + "A mean delay of five time units, long enough for "
                                              "the exposed group to be visible"),
        ParamSpec(name="adoption_probability", symbol="p", meaning="probability that a susceptible "
                  "individual who meets an infected one becomes infected at once (otherwise "
                  "exposed)", lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason=_NO_VALUES + "One half: both outcomes equally likely"),
        ParamSpec(name="skeptic_probability", symbol="l", meaning="probability that a susceptible "
                  "individual who meets a skeptic becomes a skeptic (otherwise exposed)", lower=0.0,
                  upper=1.0, default=0.5, default_origin="chosen",
                  default_reason=_NO_VALUES + "One half: both outcomes equally likely"),
        ParamSpec(name="susceptible_0", symbol="S(0)", meaning="susceptible individuals at the start",
                  lower=0.0, default=980.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "A population of 1000 with almost everyone "
                                              "susceptible, the situation the source describes"),
        ParamSpec(name="exposed_0", symbol="E(0)", meaning="exposed individuals at the start",
                  lower=0.0, default=0.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "Nobody exposed before the story starts"),
        ParamSpec(name="infected_0", symbol="I(0)", meaning="infected individuals at the start",
                  lower=0.0, default=10.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "One per cent of the population starts the story"),
        ParamSpec(name="skeptic_0", symbol="Z(0)", meaning="skeptics at the start", lower=0.0,
                  default=10.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "As many skeptics as infected individuals"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/2501025.2501027",
        implemented_from="F. Jin, E. Dougherty, P. Saraf, Y. Cao, N. Ramakrishnan, 'Epidemiological "
                         "modeling of news and rumors on Twitter', Proc. 7th Workshop on Social "
                         "Network Mining and Analysis (SNA-KDD '13), ACM 2013; the workshop paper, "
                         "as the copy on the last author's page at Virginia Tech",
        url="https://people.cs.vt.edu/naren/papers/news-rumor-epi-snakdd13.pdf",
        read="full",
        locations="Section 4.2 (the four groups, the rules, Table 2 with the meaning of the "
                  "parameters, Eq. 2a-2d); Section 4.3 (N constant, N and the initial numbers "
                  "unknown and fitted); Section 4.4 (forward Euler with a step of at most 0.05, "
                  "compared with a Runge-Kutta solver); Section 5.3 (the ratio R_SI, Eq. 3); "
                  "Table 4",
        notes="The whole paper was read (text, tables, captions; the figures were not measured). "
              "The source defines the model as four differential equations for a mixed population, "
              "without a network and without randomness; the registry lists it as a stochastic "
              "model on a static network for engine E1. What the source defines is implemented: "
              "it keeps the code E1 and is run by the differential-equation engine (the one of "
              "E4, registered under E1 for this kind of rule); no network version was invented. The equations are integrated with "
              "the engine's adaptive Runge-Kutta scheme, not with the source's forward Euler; the "
              "source reports that the two agree. N is taken as the sum of the four initial "
              "numbers, which the equations keep constant; the source fits N and the initial "
              "numbers and does not say whether its fitted N equals their sum. Not implemented: "
              "the fit to tweet counts (the data are not published) and the SIS model the source "
              "compares with. No parameter value of the source can be used as a default: it "
              "prints none. In Table 2 the 'effective rate of S -> I' is printed βρ; the equations "
              "and Table 4 show it is βp. See REGISTRY_ISSUES 18.F.3.",
    ),
    analytic=("seiz_exposed_ratio", "seiz_skeptic_logistic", "seiz_adoption_logistic"),
    verification=(
        _SEIZ + "test_population_is_conserved_and_flows_have_the_signs_of_eq_2",
        _SEIZ + "test_skeptics_follow_a_logistic_curve_without_infected_contact",
        _SEIZ + "test_adoption_is_logistic_when_everyone_adopts_at_once",
        _SEIZ + "test_forward_euler_of_the_source_converges_to_the_engine",
        _SEIZ + "test_exposed_ratio_of_eq_3",
    ),
    notes="Runs without a network and without randomness: every realisation is the same. The unit "
          "of time is that of the rates. A run needs a time limit. The numbers of individuals are "
          "continuous quantities, not whole numbers.",
)

BURSTS_SPECS = (IZHIKEVICH_NETWORK, SEIZ_RUMOR)

#: PM-126, attempted and not implemented
BLOCKED_BURSTS: dict[str, str] = {
    "PM-126": "CASCADE: the registry's source (Dobson, Carreras, Newman, 'A loading-dependent model "
              "of probabilistic cascading failure', Probability in the Engineering and "
              "Informational Sciences 19, 15-32 (2005)) could not be read. The publisher's page "
              "gives the abstract only; the open-access indexes list no open copy; the first "
              "author's page (iandobson.ece.iastate.edu) rejected a plain request ('Request "
              "Rejected'); the older addresses of the authors' preprint (University of Wisconsin, "
              "Oak Ridge, PSERC) now redirect to home pages; the CiteSeerX copies redirect to an "
              "archive snapshot, and the session's permission system refused that fetch, so it "
              "was not tried another way. No arXiv version was found. Nothing was implemented; "
              "see REGISTRY_ISSUES 18.F.2.",
}
