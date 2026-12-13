"""Specs of the road-traffic models: Nagel–Schreckenberg (PM-154),
Biham–Middleton–Levine (PM-246) and the intelligent driver model (PM-199).

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from typing import Literal

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef, VehicleCellRule

_RECORD_EVERY = ParamSpec(
    name="record_every", symbol="", meaning="number of time steps between two recorded rows of the "
    "time series (changes what is recorded, not what happens)", lower=1.0, default=1.0,
    default_origin="chosen", default_reason="not a quantity of the source: 1 records every time step; "
                                            "raise it for long runs")

NAGEL_SCHRECKENBERG = ModelSpec(
    id="PM-154", name="Nagel–Schreckenberg", engine="E1",
    summary="Cars on a one-lane ring of cells speed up, brake so as not to hit the car in front, and "
            "now and then slow down for no reason; above a density of about 0.08 cars per cell these "
            "random slowdowns grow into stop-and-go waves that travel backwards.",
    rule=VehicleCellRule(streams=("right",), length="road_length", density="density",
                         max_speed="max_speed", slowdown="slowdown", warmup="warmup",
                         record_every="record_every"),
    params=(
        ParamSpec(name="road_length", symbol="L", meaning="number of cells (sites) of the ring", lower=2.0,
                  default=10000.0, default_origin="source", default_reason="Fig. 4 caption (L = 10^4)"),
        ParamSpec(name="density", symbol="ρ", meaning="cars per cell; the number of cars is ρ L rounded",
                  unit="cars per cell", lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason="Fig. 2 caption ('a higher density of 0.1 cars per site', the figure "
                                 "that shows a traffic jam)"),
        ParamSpec(name="max_speed", symbol="v_max", meaning="largest speed, in cells per time step",
                  unit="cells per time step", lower=1.0, default=5.0, default_origin="source",
                  default_reason="Sec. 2: 'simulations have mainly been carried out with the choice of "
                                 "v_max = 5'"),
        ParamSpec(name="slowdown", symbol="p", meaning="probability that a moving car lowers its speed "
                  "by one in a time step (step 3, randomization)", lower=0.0, upper=1.0, default=0.5,
                  default_origin="chosen",
                  default_reason="the text of the source states no value. 0.5 is our reading of the label "
                                 "printed inside Fig. 6, 'V5/p.5/Xe4/T8e5.d' (v_max = 5, p = 0.5, 10^4 "
                                 "sites, 8·10^5 time steps). It agrees with Sec. 5 ('average velocity in "
                                 "free traffic of 4.5 sites per time step', which is v_max − p), and with "
                                 "it the flows of Fig. 6 are reproduced"),
        ParamSpec(name="warmup", symbol="t₀/L", meaning="time steps left out of the averages at the "
                  "start of a run, per cell of the ring (the averages start after warmup × L time steps)",
                  lower=0.0, default=10.0, default_origin="source",
                  default_reason="Sec. 3: 'begin the collection of data after the first t0 time steps, "
                                 "where we took t0 = 10 × L'"),
        _RECORD_EVERY,
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1051/jp1:1992277",
        implemented_from="Nagel, Schreckenberg, 'A cellular automaton model for freeway traffic', "
                         "Journal de Physique I 2, 2221-2229 (1992); the published article as deposited "
                         "on HAL (jpa-00246697), read as page images",
        url="https://hal.science/jpa-00246697v1", read="full",
        locations="Sec. 2: the four update steps (acceleration, slowing down, randomization, car "
                  "motion) and v_max = 5; Sec. 3: periodic boundaries, density Eq. 1, flow Eq. 4, "
                  "random start at velocity 0, t0 = 10 L, change-over near ρ = 0.08, Eq. 7 and the "
                  "symmetry of q(ρ) for v_max = 1; captions of Figs. 1, 2, 4 and 6; Sec. 5: free "
                  "speed 4.5 sites per time step, maximum flow 0.32",
        notes="Read in full from the nine page images of the scan (its text layer is unusable). Step 1 "
              "of the source accelerates only 'if the distance to the next car ahead is larger than "
              "v + 1' and step 2 brakes to j − 1 when the next car is j ≤ v sites ahead; together they "
              "set the speed to the smaller of v + 1, v_max and the number of empty sites ahead, which "
              "is what the engine does. Only the closed road (periodic boundaries, Sec. 3) is "
              "implemented. The open road of Sec. 4 (a car put on the first site whenever it is empty, "
              "cars deleted on the last six sites) is not: the source does not say at which point of "
              "the update the cars are put in and taken out. The random-sequential variant used for "
              "Eqs. 5-7 is not implemented either. The registry lists a static network as substrate; "
              "the source defines the model on a one-dimensional array of sites only, so the model "
              "runs without a network. The flow reported is the number of cars passing a boundary "
              "between two sites per time step, averaged over all boundaries (Eq. 4 averages over time "
              "at one boundary).",
    ),
    analytic=("traffic_deterministic_flow",),
    verification=(
        "tests/verification/test_e1_traffic.py::test_nagel_schreckenberg_matches_exact_markov_chain",
        "tests/verification/test_e1_traffic.py::test_nagel_schreckenberg_follows_the_four_steps",
        "tests/verification/test_e1_traffic.py::test_nagel_schreckenberg_without_randomness",
        "tests/verification/test_e1_traffic.py::test_nagel_schreckenberg_flows_of_figure_6",
        "tests/verification/test_e1_traffic.py::test_nagel_schreckenberg_vmax_1_is_symmetric",
    ),
    notes="Runs without a network: the source defines the model on a ring of sites. One time step is "
          "about one second and one cell 7.5 m of road in the source's comparison with real traffic "
          "(Sec. 5).",
)



def _bml(schedule: Literal["together", "alternate"]) -> VehicleCellRule:
    return VehicleCellRule(streams=("right", "up"), schedule=schedule, square=True, length="side",
                           density="density", stream_share="right_share", record_every="record_every")


BIHAM_MIDDLETON_LEVINE = ModelSpec(
    id="PM-246", name="Biham–Middleton–Levine traffic", engine="E1",
    summary="Two kinds of cars on a square grid, one kind driving right and the other up, move in "
            "alternate time steps and block each other; below a critical density they sort "
            "themselves into diagonal bands and all move freely, above it they lock into one jam "
            "and none moves.",
    rule=_bml("alternate"),
    variants={"model-II": _bml("together")},
    params=(
        ParamSpec(name="side", symbol="N", meaning="number of cells along each side of the square grid",
                  lower=2.0, default=32.0, default_origin="source",
                  default_reason="captions of Figs. 1 and 2 ('The system size is 32 × 32')"),
        ParamSpec(name="density", symbol="p", meaning="cars per cell, both kinds together",
                  unit="cars per cell", lower=0.0, upper=1.0, default=0.25, default_origin="source",
                  default_reason="Fig. 1 caption (p = 0.25, a typical moving configuration); Fig. 2 "
                                 "shows a jam at p = 418/1024"),
        ParamSpec(name="right_share", symbol="p→/p", meaning="share of the cars that drive right; the "
                  "others drive up", lower=0.0, upper=1.0, default=0.5, default_origin="source",
                  default_reason="'Here we examine the case where p→ = p↑ = p/2'"),
        _RECORD_EVERY,
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreva.46.r6124",
        implemented_from="Biham, Middleton, Levine, 'Self-organization and a dynamical transition in "
                         "traffic-flow models', Phys. Rev. A 46, R6124 (1992); the authors' arXiv version "
                         "cond-mat/9206001v1",
        url="https://arxiv.org/abs/cond-mat/9206001", read="full",
        locations="definition of Model I (traffic light: right arrows move in even time steps, up "
                  "arrows in odd ones; an arrow blocked at the start of the step does not move), "
                  "periodic N × N lattice, conservation rules, densities and the definition of the "
                  "velocity v; Model II; the one-dimensional analog with v = 1 for p < 1/2 and "
                  "v = (1 − p)/p above; notes 7, 11 and 12; Figs. 1-4 and their captions",
        notes="Read in full (text, notes and the four figures). The main rule is the source's Model I "
              "and is deterministic apart from the random start; the variant 'model-II' is its Model II "
              "(no traffic light: all arrows move in every time step, and when a right and an up arrow "
              "aim at the same site one of them, chosen with equal probabilities, moves). Model III "
              "(two arrows may share a site), which the source calls preliminary, is not implemented. "
              "The source's velocity of an arrow is its moves divided by its attempts; the mean speed "
              "reported here is that quantity averaged over the arrows. A time step is one turn of "
              "one kind of arrow, as in the source, so each arrow attempts a move every second step. "
              "The registry lists a static network as substrate; the source defines the model on a "
              "square lattice with periodic boundaries only, so the model runs without a network. The "
              "registry gives the randomness as deterministic: so is the rule of Model I, the start "
              "is random. The source does not say for how long it averaged the velocity; here it is "
              "averaged over the second half of a run and is 0 for a run that ended in a jam.",
    ),
    analytic=("traffic_deterministic_flow",),
    verification=(
        "tests/verification/test_e1_traffic.py::test_bml_matches_direct_array_update",
        "tests/verification/test_e1_traffic.py::test_bml_one_kind_of_arrow_is_rule_184",
        "tests/verification/test_e1_traffic.py::test_bml_conservation_and_special_configurations",
        "tests/verification/test_e1_traffic.py::test_bml_transition_of_figure_3",
        "tests/verification/test_e1_traffic.py::test_bml_model_ii_matches_direct_update",
    ),
    notes="Runs without a network: the source defines the model on a square lattice with periodic "
          "boundaries. A run ends as 'absorbed' when no car can move any more (a jam); a freely "
          "moving state has no end and runs to the step limit.",
)

_IDM_TABLE = "Table I"
_IDM_FIG2 = ("Fig. 2 caption: a single vehicle 'accelerates on a 2.5 km long stretch of free road before "
             "it decelerates when approaching a standing obstacle at x = 2.5 km'")

INTELLIGENT_DRIVER = ModelSpec(
    id="PM-199", name="Intelligent driver model", engine="E4",
    summary="Each car in a lane accelerates towards the speed its driver wants and brakes to keep a "
            "gap to the car in front that grows with speed and with the rate of approach; on a ring "
            "road, at medium densities, a small disturbance grows into stop-and-go waves.",
    rule=OdeRule(system="car-following", variables=("x", "v")),
    params=(
        ParamSpec(name="desired_speed", symbol="v₀", unit="m/s", lower=0.0, default=120.0 / 3.6,
                  default_origin="source", default_reason=_IDM_TABLE + ": 120 km/h",
                  meaning="speed a driver takes on an empty road"),
        ParamSpec(name="time_headway", symbol="T", unit="s", lower=0.0, default=1.6,
                  default_origin="source", default_reason=_IDM_TABLE + ": 1.6 s",
                  meaning="safe time headway: the gap a driver wants grows by T metres for every "
                          "m/s of speed"),
        ParamSpec(name="max_acceleration", symbol="a", unit="m/s²", lower=0.0, default=0.73,
                  default_origin="source", default_reason=_IDM_TABLE + ": 0.73 m/s²",
                  meaning="acceleration from rest on an empty road"),
        ParamSpec(name="comfortable_deceleration", symbol="b", unit="m/s²", lower=0.0, default=1.67,
                  default_origin="source", default_reason=_IDM_TABLE + ": 1.67 m/s² (desired deceleration)",
                  meaning="braking a driver finds comfortable"),
        ParamSpec(name="acceleration_exponent", symbol="δ", lower=0.0, default=4.0,
                  default_origin="source", default_reason=_IDM_TABLE + "; Sec. II C: 'Throughout this "
                  "paper we will use δ = 4'",
                  meaning="how the acceleration fades as the desired speed is approached (1: "
                          "exponential approach; large: constant acceleration)"),
        ParamSpec(name="jam_distance", symbol="s₀", unit="m", lower=0.0, default=2.0,
                  default_origin="source", default_reason=_IDM_TABLE + ": 2 m",
                  meaning="gap kept in standing traffic"),
        ParamSpec(name="jam_distance_1", symbol="s₁", unit="m", lower=0.0, default=0.0,
                  default_origin="source", default_reason=_IDM_TABLE + ": 0 m ('we will set s1 = 0')",
                  meaning="further gap, growing with the square root of the speed (Eq. 7)"),
        ParamSpec(name="vehicle_length", symbol="l", unit="m", lower=0.0, default=5.0,
                  default_origin="source", default_reason=_IDM_TABLE + ": 5 m",
                  meaning="length of a vehicle"),
        ParamSpec(name="road", symbol="", kind="choice", choices=("ring", "line"), default="ring",
                  default_origin="chosen",
                  default_reason="the source studies the collective behaviour of the model on a circular "
                                 "road (Sec. II D, Fig. 4); 'line' gives the single-vehicle cases of its "
                                 "Figs. 2 and 3",
                  meaning="ring: a circular road, every vehicle follows another; line: the first "
                          "vehicle follows an obstacle that moves at a constant speed"),
        ParamSpec(name="vehicles", symbol="n", lower=1.0, default=100.0, default_origin="chosen",
                  default_reason="the source gives no number of vehicles for its circular road; 100 "
                                 "vehicles on the default 2500 m are 40 vehicles per km, inside the range "
                                 "(about 20 to 45 per km, Fig. 4) where the source finds stop-and-go waves "
                                 "with a constant outflow",
                  meaning="number of vehicles"),
        ParamSpec(name="road_length", symbol="L", unit="m", lower=0.0, default=2500.0,
                  default_origin="chosen",
                  default_reason="the source gives no length for its circular road; see 'vehicles'",
                  meaning="length of the circular road (ring only)"),
        ParamSpec(name="perturbation", symbol="", unit="m/s", lower=0.0, default=1.0,
                  default_origin="chosen",
                  default_reason="the source applies 'a very small and a large localized perturbation' "
                                 "(Sec. II D) without giving their form; here one vehicle starts slower "
                                 "than the others by this amount",
                  meaning="how much slower than the others vehicle 0 starts (ring only)"),
        ParamSpec(name="initial_speed", symbol="v(0)", unit="m/s", lower=0.0, default=0.0,
                  default_origin="source", default_reason="Fig. 2: the vehicle starts from rest",
                  meaning="speed of every vehicle at the start (line only)"),
        ParamSpec(name="obstacle_gap", symbol="", unit="m", lower=0.0, default=2500.0,
                  default_origin="source", default_reason=_IDM_FIG2,
                  meaning="gap between the first vehicle and the obstacle at the start (line only)"),
        ParamSpec(name="obstacle_speed", symbol="", unit="m/s", lower=0.0, default=0.0,
                  default_origin="source", default_reason=_IDM_FIG2,
                  meaning="constant speed of the obstacle ahead of the first vehicle; 0 is a standing "
                          "obstacle (line only)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physreve.62.1805",
        implemented_from="Treiber, Hennecke, Helbing, 'Congested traffic states in empirical observations "
                         "and microscopic simulations', Phys. Rev. E 62, 1805 (2000); the authors' arXiv "
                         "version cond-mat/0002177v2",
        url="https://arxiv.org/abs/cond-mat/0002177", read="sections",
        locations="Sec. II B: Eqs. 6 and 7 (acceleration and desired gap), identical vehicles, s1 = 0; "
                  "Sec. II C: Eq. 8 (equilibrium gap), Eqs. 9-11 (equilibrium speed for δ = 1, 2, ∞), "
                  "Eq. 12, δ = 4, braking strategy Eqs. 13-14; Sec. II D and Fig. 4 (circular road); "
                  "Sec. II E; Sec. III first paragraph (0 to 100 km/h in 45 s); Table I; captions of "
                  "Figs. 1-5",
        notes="Read: Secs. I-III, V, Table I and the captions of Figs. 1-8 in full; Sec. IV (the "
              "empirical data and their simulation with measured boundary conditions) was skimmed and "
              "is not implemented, nor is the road with a bottleneck of Sec. III (a time headway that "
              "varies along an open road, Eq. 16, with inflow and outflow boundaries the source does "
              "not specify fully). Implemented: identical vehicles obeying Eqs. 6-7 on a circular road "
              "(Sec. II D) or behind an obstacle moving at constant speed (the situations of Figs. 2 "
              "and 3). The source does not give the form of the disturbance it applies on the circular "
              "road, nor its length; those settings are ours. The source does not say what happens at "
              "negative speeds, which Eq. 6 can produce when a gap falls below s0; nothing is clipped "
              "here, and a run reports its lowest speed. Units are metres and seconds, so the desired "
              "speed 120 km/h is 33.33 m/s and flows are in vehicles per second. The registry lists a "
              "static network as substrate; the source defines the model for a single lane, so it runs "
              "without a network.",
    ),
    analytic=("idm_equilibrium_gap", "idm_equilibrium_speed", "idm_equilibrium_flow"),
    verification=(
        "tests/verification/test_e4_traffic.py::test_idm_matches_independent_integration",
        "tests/verification/test_e4_traffic.py::test_idm_free_road_closed_forms",
        "tests/verification/test_e4_traffic.py::test_idm_zero_to_100_in_45_seconds",
        "tests/verification/test_e4_traffic.py::test_idm_equilibrium_speeds_of_eqs_8_to_11",
        "tests/verification/test_e4_traffic.py::test_idm_figure_3_approach_to_the_equilibrium_gap",
        "tests/verification/test_e4_traffic.py::test_idm_figure_2_braking_for_an_obstacle",
        "tests/verification/test_e4_traffic.py::test_idm_ring_instability_and_jam",
    ),
    notes="Runs without a network: the source defines the model for vehicles in a single lane. "
          "Deterministic: every realisation is the same. With road = 'ring' the parameters "
          "initial_speed, obstacle_gap and obstacle_speed are not used; with road = 'line' road_length "
          "and perturbation are not used.",
)

__all__ = ["BIHAM_MIDDLETON_LEVINE", "INTELLIGENT_DRIVER", "NAGEL_SCHRECKENBERG"]
