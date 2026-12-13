"""Specs of Cucker-Smale flocking (PM-118) and the burglary model of repeat
victimization (PM-261), both engine E12, and the reason why the Couzin zonal
model (PM-119) is blocked.  They are added to
:data:`unde.models.catalogue.SPECS` and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, ParamSpec, SourceRef

_F = "tests/verification/test_e12_flocking.py::"
_B = "tests/verification/test_e12_burglary.py::"

_NO_VALUE = ("the source is a mathematical paper without a simulation and gives no value; chosen so that "
             "the default run shows a flock forming within the default number of steps")

FLOCKING = ModelSpec(
    id="PM-118", name="Cucker–Smale flocking", engine="E12",
    summary="Birds in space: every bird steers its velocity towards the velocity of every other bird, "
            "and the pull between two birds weakens with their distance. If the pull weakens slowly "
            "enough the birds always end up flying with one common velocity; if it weakens faster, "
            "that depends on how they start.",
    rule=AgentRule(model="cucker-smale"),
    params=(
        ParamSpec(name="K", symbol="K", source_symbol="K", lower=0.0,
                  meaning="coupling strength: the weight between two birds at distance zero is "
                          "K / σ^(2β)",
                  default=1.0, default_origin="chosen", default_reason=_NO_VALUE),
        ParamSpec(name="sigma", symbol="σ", source_symbol="sigma", lower=0.0, unit="length",
                  meaning="distance scale of the weight: beyond about σ the weight starts to fall",
                  default=1.0, default_origin="chosen", default_reason=_NO_VALUE),
        ParamSpec(name="beta", symbol="β", source_symbol="beta", lower=0.0,
                  meaning="decay exponent: the weight between two birds at distance d is "
                          "K / (σ² + d²)^β",
                  default=0.25, default_origin="chosen",
                  default_reason="the source gives no value; 0.25 lies below its critical value 1/2, "
                                 "where Theorem 2 guarantees a flock from every start"),
        ParamSpec(name="time", symbol="", kind="choice", choices=("continuous", "discrete"),
                  meaning="the differential equations of Eq. 5, or the map of Eq. 4",
                  default="continuous", default_origin="chosen",
                  default_reason="the source treats both; the registry lists the model as continuous in "
                                 "time"),
        ParamSpec(name="time_step", symbol="Δt", source_symbol="Delta t", lower=0.0, unit="time",
                  meaning="continuous: length of an integration step. Discrete: the Δt of Eq. 4, by which "
                          "the positions move per step (the velocities change by the full sum per step)",
                  default=0.01, default_origin="chosen",
                  default_reason="the source gives no value (its Example 1 uses Δt = 1 for the map); "
                                 "0.01 keeps the fixed-step integration stable for up to 126 birds at the "
                                 "default K and σ"),
        ParamSpec(name="start_spread", symbol="", lower=0.0, unit="length",
                  meaning="random start: every coordinate of every bird is drawn uniformly from an "
                          "interval of this length centred on zero",
                  default=10.0, default_origin="chosen",
                  default_reason="the source prescribes no start (its theorems hold for any)"),
        ParamSpec(name="start_speed", symbol="", lower=0.0, unit="length per time",
                  meaning="random start: every velocity component of every bird is drawn uniformly "
                          "between minus and plus this value",
                  default=1.0, default_origin="chosen",
                  default_reason="the source prescribes no start (its theorems hold for any)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/tac.2007.895842",
        implemented_from="Cucker, Smale, 'Emergent Behavior in Flocks', IEEE Transactions on Automatic "
                         "Control 52(5), 852-862 (2007): the published article, read from a copy on a "
                         "university seminar page",
        url="https://people.mpi-inf.mpg.de/~mehlhorn/SeminarEvolvability/CuckerSmale.pdf", read="full",
        locations="Sec. I: Eqs. 1-5 (the model, discrete and continuous) and Theorem 1; Sec. II: "
                  "Laplacian, Gamma, Lambda, Lemma 1; Sec. III: Theorem 2 with Eq. 12; Sec. IV: two "
                  "birds; Sec. V: Lemma 3, Theorem 3, Example 1",
        notes="Read in full (11 pages; equations read from page images). The birds influence each other "
              "through a complete weighted graph, so there is no network to supply. Section VI "
              "(language evolution, a different pair of equations) is not implemented. The source has "
              "no simulation, no parameter values and no initial condition: every default is the "
              "implementers'. Example 1 as printed (γ = (K^(1/β) − σ²)/2) does not give the weight 1 it "
              "claims except when γ = 1/2: the squared distance of the two birds is 4γ², not 2γ. With "
              "γ = sqrt(K^(1/β) − σ²)/2 the example works as described (REGISTRY_ISSUES 18.D.1).",
    ),
    analytic=("flock_position_bound", "flock_velocity_decay_rate", "flock_discrete_coupling_limit",
              "flock_period_two_half_distance", "flock_pair_final_separation"),
    verification=(
        _F + "test_rates_are_the_laplacian_of_eqs_2_to_5",
        _F + "test_one_step_of_the_map_is_eq_4",
        _F + "test_mean_velocity_is_conserved[continuous]",
        _F + "test_mean_velocity_is_conserved[discrete]",
        _F + "test_two_birds_on_a_line_exact_final_separation[0.5-1.0-3.0]",
        _F + "test_two_birds_on_a_line_exact_final_separation[0.5-0.0-1.0]",
        _F + "test_two_birds_on_a_line_exact_final_separation[1.0-0.5-1.2]",
        _F + "test_two_birds_on_a_line_exact_final_separation[1.0-2.0-0.4]",
        _F + "test_two_birds_fly_apart_above_the_exact_threshold",
        _F + "test_theorem_2_bounds_hold[0.0]",
        _F + "test_theorem_2_bounds_hold[0.25]",
        _F + "test_theorem_2_bounds_hold[0.4]",
        _F + "test_theorem_2_bounds_hold[0.5]",
        _F + "test_theorem_2_says_nothing_outside_its_conditions",
        _F + "test_spread_is_the_sum_over_pairs",
        _F + "test_integration_converges_at_fourth_order",
        _F + "test_example_1_period_two[1.0-2.0-1.0]",
        _F + "test_example_1_period_two[0.5-3.0-1.0]",
        _F + "test_example_1_period_two[2.0-1.5-0.5]",
        _F + "test_example_1_as_printed_does_not_have_weight_one",
        _F + "test_map_converges_under_theorem_3[0.0]",
        _F + "test_map_converges_under_theorem_3[0.25]",
    ),
    notes="The number of birds is the count of the initial condition; from Python an explicit start "
          "can be given (all positions, then all velocities). The work per step grows as the square of "
          "the number of birds. One step of the engine is one integration step (continuous) or one "
          "step of the map (discrete), so the step limit times Δt is the time simulated. The velocity "
          "spread is the source's Λ = ½ Σ_{i≠j} |v_i − v_j|² and the position spread its Γ, the same "
          "sum over positions; a flock has formed when Λ has fallen to zero and Γ has stopped "
          "changing. The mean velocity never changes (the weights are symmetric). In continuous time "
          "the step must be short enough for the integration to be stable: at most "
          "2.5 σ^(2β) / (2 (k − 1) K) for k birds; a longer step is refused. In discrete time the "
          "source's Theorem 3 needs K < σ^(2β) / ((k − 1) √k); with a larger K the map may oscillate "
          "or grow without bound (the run then ends with the reason size-limit), and the default "
          "K = 1 is above that limit for any number of birds: choose K with the number of birds.",
)

BURGLARY = ModelSpec(
    id="PM-261", name="Repeat-victimization crime model", engine="E12",
    summary="Burglars walk over a grid of houses, drawn towards attractive ones. A burglary makes the "
            "house, and soon its neighbours, more attractive for a while, and the burglar goes home. "
            "Depending on how far that attraction spreads and how many burglars there are, burglaries "
            "stay evenly spread or gather in hotspots.",
    rule=AgentRule(model="burglary"),
    params=(
        ParamSpec(name="eta", symbol="η", source_symbol="eta", lower=0.0, upper=1.0,
                  meaning="neighbourhood effect: the share of a house's dynamic attractiveness that is "
                          "replaced by the average over its neighbours in every time step",
                  default=0.03, default_origin="source",
                  default_reason="Sec. 2.2, Fig. 3(c) (stationary hotspots): 'η = 0.03, θ = 0.56 and "
                                 "Γ = 0.019'"),
        ParamSpec(name="theta", symbol="θ", source_symbol="theta", lower=0.0, unit="1/time",
                  meaning="increase of a house's attractiveness by one burglary there",
                  default=0.56, default_origin="source", default_reason="Sec. 2.2, Fig. 3(c)"),
        ParamSpec(name="Gamma", symbol="Γ", source_symbol="Gamma", lower=0.0, unit="1/time",
                  meaning="rate at which new burglars appear at every house",
                  default=0.019, default_origin="source", default_reason="Sec. 2.2, Fig. 3(c)"),
        ParamSpec(name="omega", symbol="ω", source_symbol="omega", lower=0.0, unit="1/time",
                  meaning="decay rate of the dynamic attractiveness",
                  default=1.0 / 15.0, default_origin="source",
                  default_reason="Sec. 2.2: 'All four were run with ℓ = 1, δt = 1/100, ω = 1/15, and "
                                 "A0 = 1/30', time in days"),
        ParamSpec(name="A0", symbol="A⁰", source_symbol="A^0", lower=0.0, unit="1/time",
                  meaning="static attractiveness, the same for every house (above 0): the burglary rate "
                          "of a burglar at a house nobody has burgled recently",
                  default=1.0 / 30.0, default_origin="source", default_reason="Sec. 2.2: 'A0 = 1/30'"),
        ParamSpec(name="time_step", symbol="δt", source_symbol="delta t", lower=0.0, unit="time",
                  meaning="length of a time step, in which every burglar burgles or moves one house on",
                  default=0.01, default_origin="source", default_reason="Sec. 2.2: 'δt = 1/100'"),
        ParamSpec(name="steps_per_record", symbol="", lower=1.0,
                  meaning="number of time steps in one step of the engine, after which the state is "
                          "recorded (a whole number)",
                  default=100.0, default_origin="chosen",
                  default_reason="not a quantity of the source: with δt = 1/100 one recorded step is one "
                                 "day, the unit in which the source reports time"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1142/s0218202508003029",
        implemented_from="Short, D'Orsogna, Pasour, Tita, Brantingham, Bertozzi, Chayes, 'A statistical "
                         "model of criminal behavior', Mathematical Models and Methods in Applied "
                         "Sciences 18, Suppl., 1249-1267 (2008): the publisher's proof of the article "
                         "(dated 25 July 2008) on an author's university page",
        url="https://www.math.ucla.edu/~bertozzi/papers/M3AS-final.pdf", read="full",
        locations="Sec. 2.1: Eqs. 2.1-2.10 and Fig. 2 (order of a time step); Sec. 2.2: parameter "
                  "values, start and Fig. 3; Sec. 3.1: Eqs. 3.6-3.10; Sec. 3.3: Eqs. 3.14-3.23, Fig. 6",
        notes="Read in full (19 pages). Implemented: the discrete model of Sec. 2 with a uniform A⁰ and "
              "Γ. Not implemented: the continuum equations of Sec. 3 (their linear stability results "
              "are in unde.analytic). The source's lattice is square with periodic boundaries; its rule "
              "refers only to the neighbours of a house and their number z, so the engine accepts any "
              "undirected network in which every node has the same number of links, and refuses others "
              "(the source gives no rule for houses with different numbers of neighbours). Two details "
              "are not in the text and were read as follows: burglars 'generated at each lattice site at "
              "a rate Γ' are a Poisson number with mean Γ δt per house and step; the start 'ns(0) "
              "being, on average, equal to n' is a Poisson number with mean n at every house. Burglar "
              "numbers of Fig. 3(a) and (b) are reproduced; those of the hotspot runs (c) and (d) come "
              "out lower than the single published runs (REGISTRY_ISSUES 18.D.3).",
    ),
    analytic=("burglary_equilibrium_attractiveness", "burglary_equilibrium_burglars",
              "burglary_hotspots_grow", "burglary_hotspot_eta_limit",
              "burglary_fastest_wavenumber_squared", "burglary_hotspot_spacing"),
    verification=(
        _B + "test_house_update_is_eq_2_5",
        _B + "test_attractiveness_budget_is_exact",
        _B + "test_burglar_burgles_or_moves_with_the_probabilities_of_eqs_2_2_and_2_3",
        _B + "test_new_burglars_arrive_at_rate_gamma",
        _B + "test_homogeneous_equilibrium_of_eq_2_10",
        _B + "test_burglar_numbers_of_fig_3a_and_3b[a]",
        _B + "test_burglar_numbers_of_fig_3a_and_3b[b]",
        _B + "test_hotspots_appear_where_eq_3_19_says[0.2-False]",
        _B + "test_hotspots_appear_where_eq_3_19_says[0.03-True]",
        _B + "test_no_instability_without_enough_burglaries",
        _B + "test_eq_3_23_is_the_peak_of_the_growth_rate",
        _B + "test_hotspot_spacing_of_fig_6",
        _B + "test_hotspot_spacing_in_the_simulation",
    ),
    notes="The houses are the nodes of the network; use a square lattice with periodic boundaries for "
          "the source's setting (128 × 128 in its Fig. 3). Every node must have the same number of "
          "links. There is no initial condition to choose: every house starts at the equilibrium "
          "attractiveness θΓ/ω and with a random number of burglars around the equilibrium number. "
          "One step of the engine is steps_per_record time steps (one day by default), so the default "
          "limit of 1000 steps is 1000 days. Reported: the number of burglars on the grid, the "
          "burglaries in the last recorded step, the mean and largest dynamic attractiveness B, and "
          "the hotspot share, the share of houses with B at least twice the equilibrium value (the "
          "red end of the colour scale of the source's Fig. 3). Parameter sets of Fig. 3: (a) η = 0.2, "
          "θ = 0.56, Γ = 0.019, no hotspots; (b) η = 0.2, θ = 5.6, Γ = 0.002, transient hotspots; "
          "(c) the defaults, stationary hotspots; (d) η = 0.03, θ = 5.6, Γ = 0.002, hotspots that "
          "linger and deform.",
)

SWARMS_SPECS = (FLOCKING, BURGLARY)

BLOCKED_SWARMS: dict[str, str] = {
    "PM-119": "Couzin zonal model: the source (Couzin, Krause, James, Ruxton, Franks, J. Theor. Biol. "
              "218, 1-11 (2002), read in full) leaves rules of the simulation open (how a direction is "
              "rotated by the 'spherically wrapped Gaussian' error in three dimensions, the size of the "
              "starting sphere, and Eq. 5 for the angular momentum, which as printed is not bounded by "
              "1 as the text says). Read literally (desired direction ½[d_o + d_a] with d_o and d_a the "
              "sums of Eqs. 2-3) the simulation gives the swarm of Fig. 4 (p = 0.19, m = 0.19 at "
              "r_o = 1) but not its torus or its hysteresis: m = 0.26 where Fig. 4 shows about 0.87 "
              "(r_o = 1.5, increasing), 0.41 where it shows about 0.94 (r_o = 2), and on the way back "
              "p = 0.42 at r_o = 2 where it shows about 0.92. Normalising d_o and d_a before averaging, "
              "which the text does not say, gives 0.85, 0.80 and 0.89. Built, measured and removed; "
              "see REGISTRY_ISSUES 18.D.2.",
}
