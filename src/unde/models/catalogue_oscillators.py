"""Specifications of three models of coupled units: the network of tipping
elements (PM-206, engine E4), the population of quadratic integrate-and-fire
neurons (PM-185, engine E4) and swarmalators (PM-184, engine E12).  They are
listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, OdeRule, ParamSpec, SourceRef, TippingCascadeRule

_TIP = "tests/verification/test_e4_tipping.py::"
_QIF = "tests/verification/test_e4_qif.py::"
_SWARM = "tests/verification/test_e12_swarmalators.py::"

TIPPING_NETWORK = ModelSpec(
    id="PM-206", name="Tipping-element network", engine="E4",
    summary="Every node has two resting states and a tipping point between them. One node is pushed "
            "slowly over its tipping point; whether its neighbours follow, and theirs, depends on the "
            "coupling strength and on the shape of the network.",
    rule=TippingCascadeRule(cubic="a", linear="b", midpoint="x0", coupling="coupling",
                            ramp_step="ramp_step", rest_speed="rest_speed",
                            check_interval="check_interval"),
    params=(
        ParamSpec(name="coupling", symbol="d", meaning="coupling strength: how much the state of a node "
                  "adds to the control parameter of every node it has a link to", lower=0.0,
                  default=0.2, default_origin="source",
                  default_reason="Fig. 2 caption ('a coupling strength of d = 0.2')"),
        ParamSpec(name="a", symbol="a", meaning="strength of the cubic term, which keeps the state bounded",
                  lower=0.0, default=4.0, default_origin="source",
                  default_reason="Sec. II C ('The resulting parameters are a = 4, b = 1 and x0 = 0.5')"),
        ParamSpec(name="b", symbol="b", meaning="strength of the linear term, which drives the state away "
                  "from the midpoint", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Sec. II C"),
        ParamSpec(name="x0", symbol="x₀", meaning="midpoint between the two resting states; a node counts "
                  "as tipped when its state is above it", default=0.5, default_origin="source",
                  default_reason="Sec. II C"),
        ParamSpec(name="ramp_step", symbol="Δr", meaning="amount by which the control parameter of the "
                  "start node is raised each time the system has come to rest", lower=0.0, default=0.01,
                  default_origin="source", default_reason="Sec. II C ('In all simulations, Δr = 0.01 and "
                                                           "ε = 0.005 was used')"),
        ParamSpec(name="rest_speed", symbol="ε", meaning="the system counts as at rest when no state "
                  "changes faster than this", unit="1/time", lower=0.0, default=0.005,
                  default_origin="source", default_reason="Sec. II C"),
        ParamSpec(name="check_interval", symbol="", meaning="time integrated between two tests of whether "
                  "the system is at rest; also the spacing of the recorded time series", unit="time",
                  lower=0.0, default=0.5, default_origin="chosen",
                  default_reason="the source does not say how often its integration tests for rest. 0.5 is "
                                 "the relaxation time of an element in its lower state (slope −2 for a = 4, "
                                 "b = 1). On 100 random networks at d = 0.16 the mean cascade size was 0.446, "
                                 "0.446 and 0.456 for intervals of 0.1, 0.5 and 2"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.101.042311",
        implemented_from="Krönke, Wunderling, Winkelmann, Staal, Stumpf, Tuinenburg, Donges, 'Dynamics of "
                         "tipping cascades on complex networks', Phys. Rev. E 101, 042311 (2020); the "
                         "authors' preprint arXiv:1905.05476v2 (15 Jan 2020) of that paper",
        url="https://arxiv.org/abs/1905.05476v2", read="full",
        locations="Sec. II A: Eqs. 1-3 and the two-element case with d_c = r_crit/(x+ − x−); Sec. II B: the "
                  "network models; Sec. II C: parameter values, the four steps of a cascade simulation, the "
                  "definition of the cascade size L, Δr and ε; captions of Figs. 2, 3 and 6; Sec. III A",
        notes="Read in full (22 pages). Three things in the source do not agree with each other. (1) Eq. 3 "
              "says a_ij = 1 'if there is a directed link from element i to j', but the text after Fig. 1 "
              "takes a_21 = 1 to mean that element 1 acts on element 2, and Fig. 1 says the effective "
              "control parameter of a node depends on the nodes it is coupled to. The engine follows the "
              "text and Eq. 2: a link from j to i adds d x_j to the equation of x_i. (2) Sec. II C says "
              "the parameters are chosen 'such that r_crit = 0.183' and gives a = 4, b = 1, x0 = 0.5. For "
              "those values the tipping point of Eq. 1 is r_crit = (2b/3) sqrt(b/(3a)) = 0.19245. The "
              "engine uses a = 4, b = 1. The number 0.183 is what the source's own procedure gives for the "
              "critical coupling of two elements, 1 → 2: element 1 tips when its control parameter "
              "reaches 0.20 and rests at x = 1.0799, and element 2 then moves faster than ε = 0.005 only "
              "if 1.0799 d − 0.19245 > 0.005, that is d > 0.1828; the engine gives 0.1828. (3) The mean "
              "degree is defined as ⟨k_in + k_out⟩ but the random network is said to have ⟨k⟩ ≈ p(N − 1) "
              "for link probability p, which is the mean in-degree alone. The published cascade "
              "statistics for random networks (Fig. 6) are reproduced with link probability "
              "5/(N − 1), not with half of it. The network generators of Sec. II B are not part of "
              "the model; the directed random network exists in this library as 'directed_random', the "
              "others (directed small-world and scale-free variants, tunable reciprocity and "
              "clustering, the Amazon moisture network) do not.",
    ),
    analytic=("cusp_critical_control", "cusp_resting_states"),
    verification=(
        _TIP + "test_fold_of_the_cubic",
        _TIP + "test_an_uncoupled_element_tips_at_the_first_raise_that_beats_the_rest_speed[0.01]",
        _TIP + "test_an_uncoupled_element_tips_at_the_first_raise_that_beats_the_rest_speed[0.004]",
        _TIP + "test_an_uncoupled_element_tips_at_the_first_raise_that_beats_the_rest_speed[0.003]",
        _TIP + "test_an_uncoupled_element_tips_at_the_first_raise_that_beats_the_rest_speed[0.02]",
        _TIP + "test_two_elements_exact_resting_states[0.1-False]",
        _TIP + "test_two_elements_exact_resting_states[0.17-False]",
        _TIP + "test_two_elements_exact_resting_states[0.185-True]",
        _TIP + "test_two_elements_exact_resting_states[0.19-True]",
        _TIP + "test_two_elements_exact_resting_states[0.25-True]",
        _TIP + "test_between_the_fold_and_the_rest_speed_the_second_element_is_left_creeping",
        _TIP + "test_critical_coupling_of_two_elements_is_the_published_0183",
        _TIP + "test_a_link_acts_from_its_tail_to_its_head_only",
        _TIP + "test_small_networks_against_an_independent_integration[1-0.12]",
        _TIP + "test_small_networks_against_an_independent_integration[2-0.15]",
        _TIP + "test_small_networks_against_an_independent_integration[3-0.17]",
        _TIP + "test_small_networks_against_an_independent_integration[4-0.2]",
        _TIP + "test_small_networks_against_an_independent_integration[5-0.3]",
        _TIP + "test_cascade_statistics_on_random_networks_of_fig_6",
    ),
    notes="A run is one cascade experiment and ends by itself. The start node is chosen at random "
          "(initial condition 'random' with a count of 1) or named. The rest condition of the source, "
          "'dx_i/dt < ε for all i', is applied to the absolute value. Which nodes have tipped is "
          "decided by x_i > x0; the source does not state its criterion, but at rest no state can lie "
          "between x0 − sqrt(b/(3a)) and x0 + sqrt(b/(3a)), so any threshold in that band gives the same "
          "count. The cascade size is the number of tipped nodes other than the start node divided by "
          "the number of nodes that can be reached from the start node along the links; when no node can "
          "be reached it is reported as 0 (the source does not cover that case). All elements start in "
          "the lower resting state of an uncoupled element, x0 − sqrt(b/a), which is 0 for the default "
          "values. Links carry no weights: every link has strength d. On an undirected network every "
          "link acts in both directions. Time on the axis is the time integrated, summed over all "
          "raises of the control parameter.",
)

_QIF_PARAMS = (
    ParamSpec(name="eta_mean", symbol="η̄", meaning="centre of the distribution of the neurons' constant "
              "input currents", default=-5.0, default_origin="source",
              default_reason="Fig. 2 caption ('Parameters: J = 15, η̄ = −5, Δ = 1')", source_symbol="η̄"),
    ParamSpec(name="delta", symbol="Δ", meaning="half-width of the (Lorentzian) distribution of input "
              "currents: how different the neurons are", lower=0.0, default=1.0, default_origin="source",
              default_reason="Fig. 2 caption; Appendix A"),
    ParamSpec(name="coupling", symbol="J", meaning="synaptic weight: input every neuron receives per unit "
              "of population firing rate (positive: excitatory)", default=15.0, default_origin="source",
              default_reason="Fig. 2 caption"),
    ParamSpec(name="stimulus", symbol="", kind="choice", choices=("step", "sine", "none"),
              meaning="current I(t) injected into all neurons: a constant amplitude for a limited time, "
                      "a sine that starts and goes on, or nothing",
              default="step", default_origin="source",
              default_reason="Fig. 2, left panels: a current I = 3 applied at t = 0 and removed at t = 30"),
    ParamSpec(name="stimulus_amplitude", symbol="I₀", meaning="amplitude of the injected current",
              default=3.0, default_origin="source", default_reason="Fig. 2 caption (I = 3; I₀ = 3)"),
    ParamSpec(name="stimulus_start", symbol="", meaning="time at which the stimulus starts", unit="time",
              lower=0.0, default=10.0, default_origin="chosen",
              default_reason="the source counts time from the start of the stimulus and its Fig. 2 shows "
                             "the 10 time units before it; here time starts at 0, so the stimulus starts "
                             "at 10"),
    ParamSpec(name="stimulus_duration", symbol="", meaning="how long the step stimulus stays on (not used "
              "by the sine, which goes on to the end)", unit="time", lower=0.0, default=30.0,
              default_origin="source", default_reason="Fig. 2 caption (applied at t = 0, 'set to zero again "
                                                       "at t = 30')"),
    ParamSpec(name="stimulus_frequency", symbol="ω", meaning="angular frequency of the sine stimulus "
              "I₀ sin(ω t)", unit="rad/time", lower=0.0, default=0.15707963267948966,
              default_origin="source", default_reason="Fig. 2 caption (ω = π/20)"),
    ParamSpec(name="initial_potential", symbol="V₀", meaning="membrane potential of every neuron at the "
              "start", default=-2.0, default_origin="chosen",
              default_reason="the source says only that its runs start 'in the low activity state'. With "
                             "all neurons at one potential the matching state of the rate equations is "
                             "exactly r = 0, v = V₀; from −2 and the default parameters both settle in "
                             "the low-activity state (r = 0.081, v = −1.96) before the stimulus"),
    ParamSpec(name="neurons", symbol="N", meaning="number of neurons (not used by the rate equations)",
              lower=2.0, default=10_000.0, default_origin="source",
              default_reason="Appendix A ('The population had N = 10^4 neurons')"),
    ParamSpec(name="time_step", symbol="dt", meaning="length of an Euler step (not used by the rate "
              "equations)", unit="time", lower=0.0, default=1e-4, default_origin="source",
              default_reason="Appendix A ('the Euler method, with time step dt = 10^-4')"),
    ParamSpec(name="peak_potential", symbol="V_p", meaning="potential at which a neuron is taken to be on "
              "its way to a spike; it is then held for a time 2/V at minus its potential (not used by the "
              "rate equations)", lower=0.0, default=100.0, default_origin="source",
              default_reason="Appendix A ('we considered V_p = −V_r = 100')"),
    ParamSpec(name="synaptic_time", symbol="τ", meaning="how long one spike keeps acting on the other "
              "neurons (not used by the rate equations)", unit="time", lower=0.0, default=1e-3,
              default_origin="source", default_reason="Appendix A (square pulse of length τ = 10^-3)"),
    ParamSpec(name="rate_window", symbol="δt", meaning="length of the sliding window in which spikes are "
              "counted for the reported firing rate (changes what is reported, not what happens; not "
              "used by the rate equations)", unit="time", lower=0.0, default=2e-2, default_origin="source",
              default_reason="Appendix A (δt = 2 × 10^-2 for Fig. 2)"),
)

QIF_NETWORK = ModelSpec(
    id="PM-185", name="Quadratic integrate-and-fire network", engine="E4",
    summary="A large population of spiking neurons, each exciting all the others. Its firing rate and "
            "mean membrane potential follow two exact equations, which predict two coexisting activity "
            "levels and bursts of synchronised firing after a change of input.",
    rule=OdeRule(system="qif-network", variables=("V",)),
    variants={"rate-equations": OdeRule(system="qif-rate", variables=("r", "v"))},
    params=_QIF_PARAMS,
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevx.5.021028",
        implemented_from="Montbrió, Pazó, Roxin, 'Macroscopic description for networks of spiking neurons', "
                         "Phys. Rev. X 5, 021028 (2015); the authors' preprint arXiv:1506.06581v1 "
                         "(22 Jun 2015) of that paper",
        url="https://arxiv.org/abs/1506.06581v1", read="full",
        locations="Sec. I: Eqs. 1-3 (neurons, input currents, synaptic activation); Sec. II B: Eq. 11 "
                  "(Lorentzian inputs) and Eq. 12 (firing-rate equations); caption of Fig. 1 (saddle-node "
                  "curve, focus boundary); Sec. II D and caption of Fig. 2 (step and sine stimulus, "
                  "parameter values); Sec. II F: Eq. 18; Appendix A (numerical scheme and its constants)",
        notes="Read in full (main text and Appendices A-E). The source's population is coupled all-to-all "
              "through its mean activity; it has no network of links, so the model runs without one, "
              "although the registry lists a static network. Appendix A of the preprint prints the "
              "inputs as η_j = η̄ + Δ arctan[π/2 (2j − N − 1)/(N + 1)]; the N quantiles of the Lorentzian "
              "of Eq. 11, which the same sentence says were generated, are η̄ + Δ tan[...], and that is "
              "used (with arctan every input would lie within 1.6 Δ of η̄ and the population would not "
              "follow Eq. 12). Not implemented: distributions of inputs other than the Lorentzian "
              "(Appendix C), noise-driven identical neurons (Appendix D), distributed synaptic weights "
              "and the excitatory-inhibitory pair (Appendix E), and the fast sine forcing of Fig. 3 is "
              "available only by setting the parameters (I₀ = 3, ω = π, η̄ = −2.5, J = 10.5).",
    ),
    analytic=("qif_fixed_points", "qif_saddle_node", "qif_focus_boundary", "qif_kuramoto_order",
              "qif_lorentzian_inputs"),
    verification=(
        _QIF + "test_fixed_points_are_zeros_of_eq_12_and_fig_1d_has_three",
        _QIF + "test_saddle_node_curve_of_fig_1[0.2]",
        _QIF + "test_saddle_node_curve_of_fig_1[0.4]",
        _QIF + "test_saddle_node_curve_of_fig_1[0.7]",
        _QIF + "test_saddle_node_curve_of_fig_1[1.0]",
        _QIF + "test_focus_boundary_of_fig_1",
        _QIF + "test_rate_equations_against_an_independent_integration",
        _QIF + "test_bistability_and_the_switch_of_fig_2",
        _QIF + "test_engine_finds_two_states_inside_the_wedge_and_one_outside[left]",
        _QIF + "test_engine_finds_two_states_inside_the_wedge_and_one_outside[right]",
        _QIF + "test_inputs_are_the_quantiles_of_the_lorentzian",
        _QIF + "test_one_neuron_fires_with_the_period_of_the_quadratic_neuron",
        _QIF + "test_network_approaches_the_rate_equations_as_it_grows",
        _QIF + "test_kuramoto_order_parameter_of_eq_18",
    ),
    notes="The main rule simulates the neurons with the scheme of the source's Appendix A; the variant "
          "'rate-equations' integrates the source's Eq. 12 instead, with the same parameters (it ignores "
          "the last five). A run needs an end time. The reported r is the number of spikes in the last "
          "δt per neuron and per unit of time, and v is the mean potential of the neurons that are not "
          "being held after a spike. A recorded row of the network belongs to the whole number of time "
          "steps nearest to its time. With the default 10 000 neurons and step 10^-4, one unit of time "
          "is 10^8 neuron updates. A single run also returns, for every neuron, its input current, its "
          "number of spikes and its final potential.",
)

SWARMALATORS = ModelSpec(
    id="PM-184", name="Swarmalators", engine="E12",
    summary="Oscillators that move: units attract those of similar phase more strongly, and "
            "synchronise more strongly with those nearby. Depending on two couplings they freeze into a "
            "synchronised or unsynchronised disc, form a ring ordered by phase, or keep circulating.",
    rule=AgentRule(model="swarmalators"),
    params=(
        ParamSpec(name="J", symbol="J", meaning="how much phase similarity strengthens spatial attraction "
                  "(positive: like attracts like)", lower=-1.0, upper=1.0, default=1.0,
                  default_origin="source", default_reason="Fig. 2(c) caption: the static phase wave, "
                                                           "(J, K) = (1, 0)"),
        ParamSpec(name="K", symbol="K", meaning="phase coupling strength (positive: nearby units pull "
                  "their phases together; negative: apart)", default=0.0, default_origin="source",
                  default_reason="Fig. 2(c) caption: the static phase wave, (J, K) = (1, 0)"),
        ParamSpec(name="attraction", symbol="", kind="choice", choices=("unit", "linear"),
                  meaning="spatial attraction between two units: of constant size whatever their distance "
                          "(Eq. 3), or growing in proportion to it",
                  default="unit", default_origin="source",
                  default_reason="Eq. 3; the linear kernel I_att(x) = x is the one of Fig. 3 and of the "
                                 "closed-form radii"),
        ParamSpec(name="time_step", symbol="dt", meaning="length of an integration step", unit="time",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="captions of Figs. 2, 4 and 5 ('stepsize dt = 0.1'); Fig. 6 uses 0.01"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/s41467-017-01190-3",
        implemented_from="O'Keeffe, Hong, Strogatz, 'Oscillators that sync and swarm', Nature "
                         "Communications 8, 1504 (2017); the authors' preprint arXiv:1701.05670v2 "
                         "(1 Sep 2017) of that paper",
        url="https://arxiv.org/abs/1701.05670v2", read="full",
        locations="Results, 'The model': Eqs. 1-4 and the reduction to (J, K); 'Numerics': initial "
                  "condition; the five states with Eqs. 7-11; Eq. 12 (order parameter); captions of "
                  "Figs. 2-6; Methods: Eqs. 28-64 (linear attraction kernel)",
        notes="Read in full (main text and Methods, 14 pages; the Supplementary Notes are a separate file "
              "and were not read). Implemented: identical units in the plane without noise, Eqs. 3-4 "
              "with A = B = 1 and v = ω = 0, and the linear attraction kernel. Not implemented: noise "
              "and distributed natural frequencies (Eqs. 19-20), three dimensions (Eqs. 21-22), "
              "alignment (Eqs. 25-27), and the order parameter γ (the share of units that have completed "
              "a full cycle 'after transients have been discarded'; the source does not say how a cycle "
              "is counted). The source ran Figs. 2-5 with an adaptive solver ('odeint') reporting every "
              "0.1 time units and Figs. 6 and 8-10 with Heun's method; the engine uses Heun's method "
              "throughout, with the step as a parameter. The source places the units 'in a box of length "
              "2'; the engine centres the box on the origin, about which the source's order parameter "
              "measures the angle of a position.",
    ),
    analytic=("swarmalator_disc_radius", "swarmalator_phase_wave_radii"),
    verification=(
        _SWARM + "test_rates_are_eqs_3_and_4[False]",
        _SWARM + "test_rates_are_eqs_3_and_4[True]",
        _SWARM + "test_two_units_with_frozen_phases_exact_solution[0.5-1.0-2.0]",
        _SWARM + "test_two_units_with_frozen_phases_exact_solution[1.0-0.3-0.2]",
        _SWARM + "test_two_units_with_frozen_phases_exact_solution[-0.8-0.5-1.0]",
        _SWARM + "test_two_units_with_frozen_phases_exact_solution[1.0-2.5-3.0]",
        _SWARM + "test_two_units_against_the_reduced_pair_of_equations[0.5-1.0]",
        _SWARM + "test_two_units_against_the_reduced_pair_of_equations[1.0--0.75]",
        _SWARM + "test_two_units_against_the_reduced_pair_of_equations[0.2--2.0]",
        _SWARM + "test_centre_of_mass_and_mean_phase_do_not_move[unit]",
        _SWARM + "test_centre_of_mass_and_mean_phase_do_not_move[linear]",
        _SWARM + "test_disc_radius_with_linear_attraction_of_fig_3a[1.0-sync]",
        _SWARM + "test_disc_radius_with_linear_attraction_of_fig_3a[-2.0-async]",
        _SWARM + "test_static_phase_wave_annulus_of_fig_3b[0.5]",
        _SWARM + "test_static_phase_wave_annulus_of_fig_3b[1.0]",
        _SWARM + "test_phase_wave_radii_at_small_coupling",
        _SWARM + "test_the_three_stationary_states_of_fig_2[0.1-1.0-static sync]",
        _SWARM + "test_the_three_stationary_states_of_fig_2[0.1--1.0-static async]",
        _SWARM + "test_the_three_stationary_states_of_fig_2[1.0-0.0-static phase wave]",
    ),
    notes="The number of units is the count of the initial condition; the source uses 800 to 1000. The "
          "work per step grows as the square of that number. One step of the engine is one integration "
          "step, so the step limit times dt is the time simulated: the default 1000 steps of 0.1 are the "
          "100 time units of the source's Fig. 2. S is the larger of S+ and S− of the source's Eq. 12. "
          "Phase coherence |mean exp(iθ)| is reported in addition (1 in the static sync state); the "
          "source does not name it. The radius is the largest distance of a unit from the centre of "
          "mass. Parameter pairs of the source's figures: static sync (J, K) = (0.1, 1); static async "
          "(0.1, −1); static phase wave (1, 0); splintered phase wave (1, −0.1) and active phase wave "
          "(1, −0.75), both after 1000 time units.",
)
