"""Specs of two models of growth: the Kardar-Parisi-Zhang equation for a
growing interface (PM-245, engine E4) and the adaptive tube network of the
slime mould Physarum (PM-249, engine E13); and the reason why a third model of
the same work package, the stepping-stone model (PM-230), is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import AdaptiveFlowRule, ModelSpec, OdeRule, ParamSpec, SourceRef

_KPZ = "tests/verification/test_e4_interface_growth.py::"
_PHY = "tests/verification/test_e13_adaptive_flow.py::"
_NO_VALUES = ("The source is analytic and gives no numerical value for any parameter; it does no "
              "simulation of its equation. ")

INTERFACE_GROWTH = ModelSpec(
    id="PM-245", name="KPZ interface growth", engine="E4",
    summary="The height of a growing surface above a line. Three things act on it: a surface "
            "tension that smooths it, growth along the local normal, which makes slopes grow "
            "faster than flat parts, and random deposition. The surface starts flat and "
            "roughens: its width grows as a power of time, faster than it would without the "
            "normal growth, until the size of the system limits it.",
    rule=OdeRule(system="interface-growth", variables=("height",)),
    substrates=("none",),
    params=(
        ParamSpec(name="nu", symbol="ν", meaning="surface tension: how fast height differences "
                  "between neighbouring places even out", unit="length²/time", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "ν = 1 fixes the unit of time once the unit of "
                                 "length is fixed"),
        ParamSpec(name="lam", symbol="λ", meaning="strength of the nonlinear term (λ/2)(∂h/∂x)²: "
                  "the extra growth of a tilted piece of the interface. 0 gives the linear "
                  "(Edwards-Wilkinson) equation; negative values describe a receding interface",
                  unit="length/time per unit slope²", default=3.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "With ν = D = dx = 1 the source's coupling "
                                 "λ²D/ν³ is 9: strong enough for the growth law of the nonlinear "
                                 "equation (width ~ t^(1/3)) to show within the first 50 time "
                                 "units, and the explicit scheme is stable with the default step"),
        ParamSpec(name="D", symbol="D", meaning="noise strength: the random deposition has the "
                  "correlation 2D δ(x − x') δ(t − t')", unit="height²·length/time", lower=0.0,
                  default=1.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "D = 1 fixes the unit of height"),
        ParamSpec(name="sites", symbol="L", meaning="number of sites of the ring on which the "
                  "interface is followed; the length of the system is L·dx", lower=3.0,
                  default=256.0, default_origin="chosen",
                  default_reason=_NO_VALUES + "With the other defaults the width of 256 sites "
                                 "grows as a power of time up to about time 50 and has levelled "
                                 "off by about time 400; a run to time 100 takes less than a "
                                 "second"),
        ParamSpec(name="dx", symbol="Δx", meaning="distance between neighbouring sites",
                  unit="length", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source's line is continuous; the spacing of the sites is "
                                 "part of the numerical method. 1 fixes the unit of length"),
        ParamSpec(name="dt", symbol="Δt", meaning="time step of the integration scheme; ν·Δt/Δx² "
                  "must not exceed 0.125", unit="time", lower=0.0, default=0.02,
                  default_origin="chosen",
                  default_reason="the source does not integrate its equation numerically. With "
                                 "ν = Δx = 1 the step 0.02 is about a sixth of the largest accepted "
                                 "one; the stationary width of the linear equation is then within "
                                 "0.2% of its exact value"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.56.889",
        implemented_from="Kardar, Parisi, Zhang, 'Dynamic Scaling of Growing Interfaces', Phys. "
                         "Rev. Lett. 56, 889-892 (1986); the four journal pages as deposited at "
                         "Zenodo (record 1233849)",
        url="https://zenodo.org/records/1233849", read="full",
        locations="Eq. (1) and the noise correlation below it; the justification of the nonlinear "
                  "term by growth along the normal (Fig. 1 inset); the transformations to Eq. (2) "
                  "(W = exp(λh/2ν)) and Eq. (3) (Burgers); the uniformly moving solution; the "
                  "exact solution Eq. (4) of the deterministic equation; the renormalisation "
                  "flow Eqs. (5a)-(5b) and Eq. (6); case (a) d = 1: z = 3/2 and χ = 1/2 exact, "
                  "the fluctuation-dissipation theorem, χ/z = 1/3; cases (b) and (c); the "
                  "conclusion (three universality classes); notes 12-14",
        notes="Read in full: all four journal pages. The deposited file is a scan of the printed "
              "pages with a text layer; the equations were read from the page images. The source "
              "is a continuum equation in d dimensions, treated analytically; it contains no "
              "simulation, no lattice, no parameter values and no network. Implemented here: the "
              "equation in one dimension, the case for which the source's results are exact, on "
              "a ring of sites, integrated in time with the stochastic Heun scheme. All of the "
              "numerical method is this library's choice: the periodic boundary, the site "
              "spacing, the time step, and the form of the nonlinear term on the sites, "
              "(λ/2)(a² + ab + b²)/(3Δx²) with a and b the height differences to the two "
              "neighbours. That form was chosen because it keeps, exactly on a ring, the "
              "property the source states for d = 1: the stationary distribution is that of the "
              "linear equation (the derivation is in the docstring of engines/e4_interface.py; "
              "the form is, to the implementer's recollection, also known in the later "
              "literature on integrating this equation, which was not consulted). The plain "
              "central difference (λ/2)((a + b)/(2Δx))² was "
              "tried first and is not used: it agrees with Eq. (4) to second order as well, but "
              "its stationary width² is too small by 2% at λ = 1 and by 6 to 9% at λ = 3 "
              "(16 to 64 sites, ν = D = Δx = 1), and its growth exponent over times 14 to 1000 "
              "was 0.31. Measured with the form used (ν = D = Δx = 1, Δt = 0.02): the "
              "deterministic equation follows Eq. (4) with an error that falls by four when the "
              "spacing is halved; at λ = 3 the stationary width² on 16 and 32 sites is "
              "1.338 ± 0.010 and 2.672 ± 0.019 against the exact 1.328 and 2.664 of the linear "
              "equation. The growth exponent of the width from a flat start, fitted run by run, "
              "is 0.315 ± 0.016 on 2048 sites over times 20 to 200 (24 runs) and 0.357 ± 0.016 "
              "on 8192 sites over times 100 to 1000 (16 runs), against the source's 1/3; the "
              "linear equation gives 0.2475 on the same sites (exact; 1/4 on a continuous "
              "line). The verification test asks for agreement with 1/3 within three standard "
              "errors and for the exclusion of 1/4 by the same margin; a sharper test of 1/3 "
              "would need much longer runs. The dynamic exponent z = 3/2 is tested only "
              "through χ/z = 1/3 and χ = 1/2. The time step actually used is the largest one "
              "not above Δt that divides a two-hundredth of the run (the recording interval). "
              "Not implemented: more than "
              "one dimension (the source gives no exact result there), the mapping to the "
              "directed polymer as a simulation method. The registry lists a static network as "
              "substrate; the source has none, and no network version is invented: the model "
              "runs without an input network. A scheme of this kind can become unstable for "
              "large λ or noise; the run then stops with an error that says so.",
    ),
    analytic=("kpz_exponents", "kpz_coupling", "kpz_stationary_width_squared",
              "edwards_wilkinson_width_squared", "kpz_deterministic_height"),
    verification=tuple(_KPZ + name for name in (
        "test_growth_rate_is_the_discrete_equation_on_four_sites",
        "test_noise_free_equation_follows_the_exact_solution_of_equation_4",
        "test_uniformly_moving_solution_of_the_source_solves_the_equation",
        "test_width_of_the_linear_equation_has_the_exact_variance",
        "test_stationary_width_is_that_of_the_linear_equation",
        "test_width_grows_with_the_exponent_one_third",
        "test_linear_equation_grows_with_the_exponent_one_quarter",
        "test_run_is_refused_when_the_step_is_too_long_and_stops_when_it_diverges",
    )),
    notes="Needs an end time. No network: the interface lives on a ring of sites. The run starts "
          "from a flat interface unless initial heights are given (one per site). Reported: the "
          "width (root mean square deviation of the height from its mean), the mean height and "
          "the steepest slope between neighbours; in the summary the exponent fitted to the "
          "width over the last nine tenths of the run and the stationary width the system will "
          "reach. With D = 0 the equation is deterministic.",
)

_SEC4 = "Section 4: 'The initial values of Dij are randomly set, which are distributed uniformly " \
        "within the interval [0.5, 1.0] unless especially noted'"

ADAPTIVE_FLOW = ModelSpec(
    id="PM-249", name="Adaptive flow network (Physarum)", engine="E13",
    summary="A network of tubes carries a fixed flow from one node to another, as the slime "
            "mould Physarum pumps its fluid between two food sources. A tube that carries much "
            "flow grows wider, a tube that carries little shrinks, and a wider tube attracts "
            "more of the flow. Dead ends vanish first; then competing routes are sorted out. "
            "Depending on how strongly width responds to flow, only the shortest route remains, "
            "or one route that depends on the start, or all of them.",
    rule=AdaptiveFlowRule(response="response", exponent="mu", saturation="a", step="dt",
                          start_low="start_low", start_high="start_high", open_above="thin"),
    params=(
        ParamSpec(name="response", symbol="f", kind="choice", choices=("power", "saturating"),
                  meaning="how the growth of a tube's conductivity depends on the flux Q through "
                          "it. 'power': f(Q) = Q^µ (the source's Type I). 'saturating': "
                          "f(Q) = (1 + a) Q^µ / (1 + a Q^µ), which levels off for large fluxes "
                          "(Type II)",
                  default="power", default_origin="chosen",
                  default_reason="the source treats both; Type I comes first and is the one it "
                                 "analyses in closed form"),
        ParamSpec(name="mu", symbol="µ", meaning="exponent of the flux response. For 'power': "
                  "above 1 one of several competing routes wins, depending on the start; at 1 the "
                  "shortest route always wins; below 1 all routes remain. The source uses "
                  "'saturating' with µ above 1 only", lower=0.0, default=1.0,
                  default_origin="source",
                  default_reason="caption of Fig. 9: 'The parameter is set at µ = 1.0', the case "
                                 "in which the shortest path is found whatever the start (the "
                                 "source also shows µ = 0.5, 0.9, 1.2 and 2.0, and µ = 3.0 for "
                                 "Type II)"),
        ParamSpec(name="a", symbol="a", source_symbol="a = (I0/Qh)^µ",
                  meaning="for 'saturating' only: how far the flux is into the saturating range "
                          "(larger for a stronger total flux); unused with 'power'", lower=0.0,
                  default=15.0, default_origin="source",
                  default_reason="caption of Fig. 10: 'Superimposed plots of Dij's vs. time for "
                                 "a = 15.0' (further panels: a = 22.0 and 27.0; all with µ = 3.0)"),
        ParamSpec(name="dt", symbol="δt", meaning="time step of the semi-implicit scheme, in "
                  "units of the lifetime 1/r of an unused tube", unit="time", lower=0.0,
                  default=0.05, default_origin="chosen",
                  default_reason="the source gives its scheme, (D(n+1) − D(n))/δt = f(|Q(n)|) − "
                                 "D(n+1), but not the value of δt. The scheme is stable for any "
                                 "step; with 0.05 the conductivities of two competing tubes "
                                 "differ from the exact solution by less than 0.01 (see the "
                                 "notes)"),
        ParamSpec(name="start_low", symbol="", meaning="lower end of the range from which the "
                  "initial conductivity of every tube is drawn (uniformly, independently), when "
                  "no initial values are given", lower=0.0, default=0.5, default_origin="source",
                  default_reason=_SEC4),
        ParamSpec(name="start_high", symbol="", meaning="upper end of that range", lower=0.0,
                  default=1.0, default_origin="source", default_reason=_SEC4),
        ParamSpec(name="thin", symbol="", meaning="conductivity at or below which a tube is "
                  "reported as vanished. Used for the reported counts only; the dynamics do not "
                  "depend on it", lower=0.0, default=0.001, default_origin="chosen",
                  default_reason="the source speaks of tubes that 'disappear' as their "
                                 "conductivity goes to zero and gives no number; a remaining tube "
                                 "has a conductivity of order 1 (it is 1 on a route that carries "
                                 "all the flux)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.jtbi.2006.07.015",
        implemented_from="Tero, Kobayashi, Nakagaki, 'A mathematical model for adaptive transport "
                         "network in path finding by true slime mold', J. Theor. Biol. 244, "
                         "553-564 (2007); the authors' accepted manuscript of July 11, 2006 from "
                         "the Hokkaido University repository HUSCAP (same paper, not the "
                         "publisher's typeset text)",
        url="https://hdl.handle.net/2115/28041", read="full",
        locations="Section 3.1: Poiseuille flux Eq. (1), conservation Eqs. (2)-(3); Section 3.2: "
                  "adaptation Eq. (4); Section 3.3: the dimensionless form, Type I and Type II "
                  "functions, Eq. (5), the network Poisson equation (6), the semi-implicit "
                  "scheme; Section 4: the maze graph, the table of path lengths, initial values, "
                  "dead end cutting, the cases µ > 1, 0 < µ < 1, µ = 1 (Figs. 5-9) and Type II "
                  "(Fig. 10); Section 5.1: T-shaped graph; Section 5.2: ring-shaped graph, "
                  "Eqs. (7)-(8), equilibria A1, A2, B, the table of final states, the stability "
                  "analysis; Section 5.3: Type II on the ring, the critical value a_c = 24.73 "
                  "(caption of Fig. 15); Section 6",
        notes="Read in full: all 26 pages of the accepted manuscript (text, captions, "
              "references); the figures were not needed beyond their captions. The model is "
              "stated in full and implemented as written: Eq. (6) solved for the pressures at "
              "every step (by sparse factorisation; the source used conjugate gradients; a tube "
              "whose conductance is below 1e-200 of the largest carries no flux), fluxes "
              "from Eq. (1), and the source's semi-implicit step for Eq. (5). Tube lengths are "
              "the link weights (1 without weights). The source's dimensionless form has unit "
              "total flux and unit decay rate, so the registry's 'decay rate' is not a free "
              "parameter here: it is the unit of time. Not stated in the source, and what is "
              "done here: (1) the time step: a parameter; (2) the wiring of the maze graph of "
              "Fig. 2(d): only the lengths of its four competing paths are given (15.425, "
              "16.500, 18.164, 19.000), so the maze itself is not shipped; the verification "
              "uses those four lengths on a graph with the structure of Fig. 4(b) and dead "
              "ends added; (3) when a tube counts as vanished: the reporting parameter 'thin'. "
              "Two tubes between the same pair of nodes (the source's ring-shaped graph) cannot "
              "be given as such, because the network format merges parallel links: put a node "
              "in the middle of each. This changes nothing, since two tubes in series that "
              "start with equal conductivity carry the same flux and stay equal. Reproduced "
              "(see the tests): the T-shaped graph; on the ring the equilibrium B for µ < 1, "
              "the survival of the shorter tube for µ = 1, the separatrix for µ > 1; the "
              "critical value a_c of Section 5.3 is 24.7315 by an independent calculation of "
              "the equilibria (source: 24.73); for the path lengths of the maze the same "
              "calculation gives 22.50 for the pair α and 20.70 for the pair β, which is why "
              "none, only β, and both pairs coexist at a = 15, 22 and 27 in Fig. 10. No "
              "misprint was found. The statement under Fig. 13 that for µ > 1 the tube with "
              "the greater D^(µ−1)/L^µ survives agrees with the separatrix D1/D2 = "
              "(L1/L2)^(µ/(µ−1)) of the caption. Not implemented: the oscillating total flux "
              "cos ωt mentioned in Section 6, and more than two food sources (the source says "
              "these need the oscillator dynamics, which it does not give). The registry lists "
              "adaptive networks as a substrate as well: the network of links is fixed here and "
              "only the conductivities change, as in the source.",
    ),
    analytic=("physarum_flux_response", "physarum_two_tube_equilibrium", "physarum_two_tube_winner",
              "physarum_coexistence_threshold"),
    verification=tuple(_PHY + name for name in (
        "test_fluxes_on_a_bridge_are_kirchhoffs",
        "test_pressures_agree_with_the_solver_of_the_other_e13_models",
        *(f"test_t_shaped_graph_loses_its_dead_end_exponentially[{case}]"
          for case in ("power-0.5", "power-1.0", "power-2.0", "saturating-3.0")),
        *(f"test_ring_with_mu_below_one_ends_at_the_equilibrium_b[start{k}-{mu}]"
          for k in range(3) for mu in ("0.5", "0.8", "0.9")),
        *(f"test_ring_with_mu_one_keeps_the_shorter_tube[lengths{i}-start{k}]"
          for i in range(2) for k in range(3)),
        "test_ring_with_mu_one_and_equal_lengths_keeps_the_initial_ratio",
        "test_ring_with_mu_above_one_is_decided_by_the_separatrix[1.2]",
        "test_ring_with_mu_above_one_is_decided_by_the_separatrix[2.0]",
        *(f"test_run_converges_to_the_solution_of_equation_8_at_first_order[{case}]"
          for case in ("power-0.8-0.0", "power-1.2-0.0", "saturating-3.0-22.0")),
        "test_critical_value_of_the_saturating_response_is_the_sources",
        "test_maze_dead_ends_are_cut_by_time_five",
        *(f"test_maze_type_one_outcomes_of_section_4[{seed}]" for seed in (1, 2, 3)),
        "test_maze_with_mu_above_one_finds_the_shortest_path_from_a_uniform_start",
        "test_maze_type_two_outcomes_of_figure_10",
    )),
    notes="Needs an end time; time is in lifetimes of an unused tube, and with the default "
          "values dead ends are gone by time 5 to 10 and competing routes are sorted out by time "
          "50 to a few hundred (slowest at µ = 1). The two initial nodes are the source and the "
          "sink of the flow; without them two nodes are drawn at random. Link weights are tube "
          "lengths. Initial values, if given, are one conductivity per link in the order of the "
          "link list (smaller node number first, sorted by both ends). The equations are "
          "deterministic: realisations differ only in the initial conductivities and in the "
          "random choice of the two ends.",
)

GROWTHFLOW_SPECS = (INTERFACE_GROWTH, ADAPTIVE_FLOW)

#: PM-230, source not read
BLOCKED_GROWTHFLOW: dict[str, str] = {
    "PM-230": "Stepping-stone model: the registry's source (Kimura & Weiss, 'The stepping stone "
              "model of population structure and the decrease of genetic correlation with "
              "distance', Genetics 49(4), 561-576 (1964)) could not be read. PubMed Central "
              "(PMC1210594), the open copy listed, answered the plain request for the PDF with an "
              "automated-access check (a reCAPTCHA page) and no article; Europe PMC and the "
              "publisher (academic.oup.com) answered HTTP 403; PubMed Central releases no text "
              "of this article through its programmatic interfaces ('the publisher of this "
              "article does not allow downloading of the full text in XML form'), and the "
              "article is not in its open-data bucket. The Internet Archive lists snapshots of "
              "the PDF, but fetching them was not permitted in the build environment. No "
              "preprint exists for a paper of 1964, and a search found no other repository "
              "copy. Not even the abstract was obtained. No substitute approved. Nothing was "
              "implemented; see REGISTRY_ISSUES 15.F.1.",
}
