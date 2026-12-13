"""Specs of the repressilator (PM-068) and of the synfire chain (PM-240), both
engine E4 without a network, and the reason why the cross-inhibition model of
honeybee swarms (PM-307) is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..analytic_circuits import repressilator_rates
from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_REP = "tests/verification/test_e4_repressilator.py::"
_SYN = "tests/verification/test_e4_synfire_chain.py::"

# Box 1, the values listed for Fig. 1c: promoter strength 5e-4 (repressed) to 0.5 (fully induced)
# transcripts per second, 20 proteins per transcript, protein half-life 10 min, mRNA half-life
# 2 min, K_M 40 monomers per cell
_ALPHA, _ALPHA0, _BETA = repressilator_rates(5e-4, 0.5, 20.0, 600.0, 120.0, 40.0)
_FIG1C = ("Box 1, the values listed for the solution of Fig. 1c (0.5 and 5e-4 transcripts per "
          "second, 20 proteins per transcript, protein half-life 10 min, mRNA half-life 2 min, K_M "
          "40 monomers per cell), converted with Box 1's definitions by "
          "unde.analytic.repressilator_rates; the conversion is not printed in the source")
_NO_START = "the source does not give the starting state of its solution. "

REPRESSILATOR = ModelSpec(
    id="PM-068", name="Hill-function regulatory network", engine="E4",
    summary="Three genes in a ring: the protein of each gene represses the next gene, and the "
            "third represses the first (the repressilator). Repression follows a Hill function of "
            "the repressor level. Depending on the promoter strength, its leakiness, the Hill "
            "coefficient and the ratio of protein to mRNA decay, the levels settle to one steady "
            "state or oscillate for ever, each protein peaking a third of a period after the one "
            "before it.",
    rule=OdeRule(system="repressilator",
                 variables=("m_lacI", "m_tetR", "m_cI", "p_lacI", "p_tetR", "p_cI")),
    params=(
        ParamSpec(name="alpha", symbol="α", meaning="promoter strength: α + α₀ is the number of "
                  "proteins per cell, in units of K_M, that a promoter free of repressor maintains",
                  lower=0.0, default=_ALPHA, default_origin="source", default_reason=_FIG1C),
        ParamSpec(name="alpha0", symbol="α₀", meaning="leakiness: the number of proteins per cell, in "
                  "units of K_M, that a fully repressed promoter maintains", lower=0.0,
                  default=_ALPHA0, default_origin="source", default_reason=_FIG1C),
        ParamSpec(name="beta", symbol="β", meaning="ratio of the protein decay rate to the mRNA decay "
                  "rate", lower=0.0, default=_BETA, default_origin="source", default_reason=_FIG1C),
        ParamSpec(name="hill", symbol="n", meaning="Hill coefficient of repression", lower=0.0,
                  default=2.0, default_origin="source", default_reason="Box 1, values for Fig. 1c: n = 2"),
        ParamSpec(name="initial_mrna", symbol="m(0)", kind="vector", meaning="mRNA levels of lacI, "
                  "tetR and cI at the start", default=(0.0, 0.0, 0.0), default_origin="chosen",
                  default_reason=_NO_START + "No mRNA is the plainest start"),
        ParamSpec(name="initial_protein", symbol="p(0)", kind="vector", meaning="protein levels of "
                  "LacI, TetR and CI at the start, in units of K_M", default=(1.0, 0.0, 0.0),
                  default_origin="chosen",
                  default_reason=_NO_START + "The three genes must not start equal: equal levels stay "
                                 "equal for ever and go to the steady state even when it is "
                                 "unstable. One K_M of the first repressor and nothing else is a "
                                 "plain unequal start"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/35002125",
        implemented_from="Elowitz, Leibler, 'A synthetic oscillatory network of transcriptional "
                         "regulators', Nature 403, 335-338 (2000); the published article, as a copy "
                         "of the journal pages on a course page of Rensselaer Polytechnic Institute "
                         "(not an authors' copy; the publisher's page is closed)",
        url="https://sites.ecse.rpi.edu/~agung/ese680files/elowitz00.pdf",
        read="full",
        locations="Box 1, 'Deterministic, continuous approximation': the six equations, the "
                  "definitions of α, α₀, β and n and of the units, the parameter values of Fig. 1c, "
                  "the steady state and the condition for its instability; caption of Fig. 1b",
        notes="All four pages were read as text extracted from the PDF (main text, Box 1, Methods, "
              "captions); the figures themselves were not measured. The registry row describes "
              "sigmoidal activation and repression on a static network; the source defines one "
              "network, the ring of three repressors with identical genes, and that is what runs, "
              "without a network. Activation, other ring sizes and unequal genes, which the source "
              "only mentions, are not implemented. Not implemented either: the stochastic version "
              "of Box 1. It is listed as reactions with rates, but the source does not say what a "
              "promoter with one of its two operator sites occupied transcribes, nor whether "
              "bound protein decays, and it refers to Gillespie's method for the rest. The "
              "instability condition as printed, (β+1)²/β < 3X²/(4+2X), is meant for 4 + 2X > 0; "
              "for X ≤ −2 the state is unstable for every β (see REGISTRY_ISSUES 19.E.2). The "
              "default α, α₀ and β are computed from the dimensional values of Box 1; the source "
              "does not print them.",
    ),
    analytic=("repressilator_rates", "repressilator_steady_state", "repressilator_feedback",
              "repressilator_unstable", "repressilator_hopf_frequency", "repressilator_jacobian"),
    verification=(
        _REP + "test_defaults_are_the_values_of_box_1",
        _REP + "test_settles_on_the_steady_state_of_box_1",
        _REP + "test_small_departures_follow_the_linearised_equations",
        _REP + "test_instability_condition_of_box_1_against_eigenvalues",
        _REP + "test_oscillates_exactly_where_box_1_says",
        _REP + "test_agrees_with_a_second_integrator",
        _REP + "test_three_proteins_a_third_of_a_period_apart",
        _REP + "test_statements_about_figure_1b",
    ),
    notes="Runs without a network and needs a time limit. Time is in mRNA lifetimes (the mRNA "
          "half-life divided by ln 2: 2.885 min for the source's 2 min), protein levels in units of "
          "K_M (40 per cell in the source), mRNA levels in units of the proteins one transcript "
          "gives. There is no randomness. The period reported is that of the first protein, from "
          "maxima located between the recorded times.",
)

_METHODS = "Methods, 'Model neuron'"
_FIG1 = "caption of Fig. 1 (d: stable propagation)"

SYNFIRE_CHAIN = ModelSpec(
    id="PM-240", name="Synfire chain", engine="E4",
    summary="Groups of integrate-and-fire neurons in a row; every neuron of a group excites every "
            "neuron of the next, and all neurons receive a steady rain of background spikes. A "
            "volley of nearly simultaneous spikes given to the first group either travels down the "
            "chain, becoming sharper and fuller from group to group, or spreads out and dies. "
            "Which of the two depends on how many spikes the volley has, how spread out they are, "
            "and how large the groups are.",
    rule=OdeRule(system="synfire-chain", variables=("potential",)),
    params=(
        ParamSpec(name="group_size", symbol="w", meaning="neurons per group", lower=1.0, default=100.0,
                  default_origin="source", default_reason="Fig. 1d, e and Fig. 3: groups of 100 neurons"),
        ParamSpec(name="groups", symbol="", meaning="number of groups in the chain", lower=1.0,
                  default=10.0, default_origin="source", default_reason="Fig. 1d, e: 10 successive groups"),
        ParamSpec(name="packet_spikes", symbol="a", meaning="number of spikes in the pulse packet "
                  "given to the first group", lower=0.0, upper=1e6, default=50.0, default_origin="source",
                  default_reason=_FIG1 + ": a = 50"),
        ParamSpec(name="packet_dispersion", symbol="σ", meaning="standard deviation of the spike "
                  "times of the pulse packet (0: all at once)", unit="ms", lower=0.0, default=0.0,
                  default_origin="source", default_reason=_FIG1 + ": σ = 0 ms"),
        ParamSpec(name="membrane_time", symbol="τ", meaning="membrane time constant", unit="ms",
                  lower=0.0, default=10.0, default_origin="source", default_reason=_METHODS),
        ParamSpec(name="resting_potential", symbol="", meaning="potential of a neuron without input",
                  unit="mV", default=-70.0, default_origin="source", default_reason=_METHODS),
        ParamSpec(name="threshold", symbol="", meaning="potential at which a neuron fires", unit="mV",
                  default=-55.0, default_origin="source", default_reason=_METHODS),
        ParamSpec(name="reset_potential", symbol="", meaning="potential a neuron is put to when it "
                  "fires, and held at while refractory", unit="mV", default=-70.0,
                  default_origin="chosen",
                  default_reason="the source does not say where the potential goes after a spike. "
                                 "The resting potential is the only other level it gives"),
        ParamSpec(name="refractory", symbol="", meaning="time after a spike during which the neuron "
                  "is held at the reset potential", unit="ms", lower=0.0, default=1.0,
                  default_origin="source", default_reason=_METHODS + ": absolute refractoriness 1 ms"),
        ParamSpec(name="psp_amplitude", symbol="", meaning="height of the potential change one "
                  "arriving spike causes (the same for chain and background synapses; negative "
                  "sign for inhibitory ones)", unit="mV", lower=0.0, default=0.14,
                  default_origin="source", default_reason=_METHODS + ": peak amplitude 0.14 mV"),
        ParamSpec(name="psp_time_to_peak", symbol="", meaning="time from the arrival of a spike to "
                  "the peak of the potential change it causes; fixes the time constant of the "
                  "alpha-function current", unit="ms", lower=0.0, default=1.7, default_origin="source",
                  default_reason=_METHODS + ": time-to-peak 1.7 ms. The half-width that follows, "
                                 "8.54 ms, agrees with the 8.5 ms the source gives"),
        ParamSpec(name="excitatory_synapses", symbol="", meaning="number of excitatory background "
                  "synapses per neuron", lower=0.0, default=17600.0, default_origin="source",
                  default_reason=_METHODS + ": 20,000 synapses, 88% excitatory"),
        ParamSpec(name="inhibitory_synapses", symbol="", meaning="number of inhibitory background "
                  "synapses per neuron", lower=0.0, default=2400.0, default_origin="source",
                  default_reason=_METHODS + ": 20,000 synapses, 12% inhibitory"),
        ParamSpec(name="excitatory_rate", symbol="", meaning="firing rate of each excitatory "
                  "background cell (Poisson)", unit="Hz", lower=0.0, default=2.0,
                  default_origin="source", default_reason=_METHODS),
        ParamSpec(name="inhibitory_rate", symbol="", meaning="firing rate of each inhibitory "
                  "background cell (Poisson)", unit="Hz", lower=0.0, default=12.5,
                  default_origin="source", default_reason=_METHODS),
        ParamSpec(name="delay", symbol="", meaning="time a spike takes from a neuron to the next "
                  "group", unit="ms", lower=0.0, default=5.0, default_origin="source",
                  default_reason="caption of Fig. 1: 'synaptic delays arbitrarily set to 5 ms'"),
        ParamSpec(name="time_step", symbol="", meaning="time step; spike times lie on its grid",
                  unit="ms", lower=0.0, default=0.1, default_origin="source",
                  default_reason=_METHODS + ": simulations in 0.1 ms time steps"),
        ParamSpec(name="packet_time", symbol="", meaning="time of the centre of the pulse packet",
                  unit="ms", lower=0.0, default=10.0, default_origin="chosen",
                  default_reason="not part of the model. 10 ms leaves room before the packet for "
                                 "three standard deviations of the widest packets of the source's "
                                 "figures (3 ms); packet spikes drawn before the first step are "
                                 "put on the first step"),
        ParamSpec(name="warm_up", symbol="", meaning="time the network runs on background input "
                  "alone before time 0", unit="ms", lower=0.0, default=50.0, default_origin="chosen",
                  default_reason="the source does not describe the start of a run. Five membrane "
                                 "time constants bring the potentials from rest to their "
                                 "stationary spread (the mean to within 1%)"),
        ParamSpec(name="volley_window", symbol="", meaning="half-width of the time window in which "
                  "the spikes of a group are counted as its volley; the window is centred one "
                  "delay after the volley of the group before", unit="ms", lower=0.0, default=5.0,
                  default_origin="chosen",
                  default_reason="a convention of the report, not of the model: the source counts "
                                 "volleys from trial averages. A neuron answers a volley within "
                                 "about 2 ms and a settled volley lies within ±1 ms (the source), so "
                                 "±5 ms holds volleys of dispersion up to about 1.5 ms whole and "
                                 "about three background spikes per 100 neurons"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/990101",
        implemented_from="Diesmann, Gewaltig, Aertsen, 'Stable propagation of synchronous spiking in "
                         "cortical neural networks', Nature 402, 529-533 (1999); the published "
                         "article, as the copy on the publication page of the last author's group "
                         "at the University of Freiburg",
        url="https://brainworks.biologie.uni-freiburg.de/1999/journal%20papers/Nature-PP.pdf",
        read="full",
        locations="Methods, 'Model neuron' (the neuron, the synapses, the background input and "
                  "its statistics, the time step); caption of Fig. 1 (the chain: full connection "
                  "between successive groups, no connections inside a group, the delay, the "
                  "initial volleys); the text on pulse packets (activity a, dispersion σ) and on "
                  "Figs. 3 and 4 (the fixed points and the smallest group)",
        notes="All five pages were read as text extracted from the PDF (main text, Methods, "
              "captions); the figures themselves were not measured. The source leaves three "
              "things open. (1) Its neuron has a 'relative refractoriness (t < 15 ms) modelled by "
              "K-conductances', with no equation or value: this is NOT in the model. (2) The "
              "potential after a spike is not given: the resting potential is used. (3) The "
              "numerical scheme inside a time step is not given: the linear equations are "
              "advanced exactly. With this reading the engine reproduces the source's shape of "
              "the postsynaptic potential and the standard deviation of the background "
              "fluctuations, and the source's central result in kind: a volley settles on one "
              "stable state of sub-millisecond dispersion or dies, survival depends sharply on "
              "the number of spikes of a synchronous packet, and groups below a certain size "
              "carry nothing. The published positions are not reproduced (measured over 40 "
              "runs each): the stable volley holds about 101 spikes of 100 neurons with a "
              "dispersion of 0.22-0.28 ms (source: about 95 and 0.5 ms); half the synchronous "
              "packets of 42 spikes survive and all of 48 (source: 50 survive, 48 die); groups "
              "of 85 carry a volley through 20 groups in every run, groups of 80 in a quarter "
              "of the runs, groups of 75 in none (source: 89 at least); the background firing "
              "rate is 2.8 Hz (source: 2 Hz) and the mean potential of a neuron that never "
              "fires 8.40 mV above rest (source: 8.25 mV). The neuron here is more excitable "
              "than the source's, as leaving out the relative refractoriness would make it. "
              "None of these numbers is asserted by a test; see "
              "REGISTRY_ISSUES 19.E.3. The registry lists a static network; the source's network "
              "is a row of groups given by two numbers, so the model runs without a network and "
              "the chain is a parameter. The source's state-space analysis iterates the "
              "single-neuron response; the engine simulates the network, as the source's Fig. 1 "
              "does, so every run is one realisation.",
    ),
    analytic=("alpha_psp", "alpha_psp_peak", "alpha_psp_time_constant", "alpha_psp_half_width",
              "shot_noise_mean_sd"),
    verification=(
        _SYN + "test_alpha_psp_solves_the_membrane_equation",
        _SYN + "test_single_spike_gives_the_published_psp",
        _SYN + "test_subthreshold_response_is_the_exact_sum_of_psps",
        _SYN + "test_background_fluctuations_follow_campbells_theorem",
        _SYN + "test_volley_of_one_group_without_noise_is_exact",
        _SYN + "test_strong_packet_travels_and_weak_packet_dies",
        _SYN + "test_stable_volley_has_submillisecond_dispersion",
        _SYN + "test_work_ceiling_ends_the_run",
    ),
    notes="Runs without a network and needs a time limit. Times are in milliseconds, potentials in "
          "millivolts, rates in spikes per second. Time is counted in whole steps: a recorded "
          "row shows the network at the multiple of the time step nearest to its time. Every run is one realisation of the background "
          "input; near the border between survival and extinction the outcome differs from run "
          "to run. The neuron has no relative refractoriness (the source's is not specified), so "
          "a neuron can fire twice in a strong volley and a volley can hold slightly more spikes "
          "than its group has neurons. At most 20,000 neurons; a run that would take more "
          "than about 20 seconds of computing (100,000 time steps of a network of 500 neurons) "
          "or that records more than five million spikes ends with the reason size-limit.",
)

CIRCUITS_SPECS = (REPRESSILATOR, SYNFIRE_CHAIN)

#: PM-307, not implemented
BLOCKED_CIRCUITS: dict[str, str] = {
    "PM-307": "Cross-inhibition collective decision: the registry's source (Seeley, Visscher, "
              "Schlegel, Hogan, Franks, Marshall, Science 335, 108-111 (2012); the published "
              "article was read in full, as the copy in the publication archive of the Shoals "
              "Marine Laboratory, where the experiments were done) describes its three models in "
              "words and shows their flow in Fig. 3, but contains no equation and no rate: 'the "
              "results of this modeling work [are] presented in detail in (18)', the Supporting "
              "Online Material. The supplement could not be read: the publisher refuses plain "
              "requests for it (HTTP 403 on four addresses), and no copy was found in an open "
              "repository (OpenAlex, Unpaywall, CORE and Europe PMC list none). The equations are "
              "also in later papers by some of the authors; those are different papers. Nothing "
              "was implemented; see REGISTRY_ISSUES 19.E.1.",
}
