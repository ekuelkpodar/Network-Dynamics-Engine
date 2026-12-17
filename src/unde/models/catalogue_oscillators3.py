"""Spec of the population of limit-cycle oscillators with all-to-all coupling
(PM-061, engine E4, no network), and the reasons why two other models of the
same work package are not implemented (PM-059 and PM-183).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_SL = "tests/verification/test_e4_stuart_landau.py::"
_FIG1 = "caption of Fig. 1 ('K = 0.8, Δ = 0.4, g(ω) = uniform distribution')"

STUART_LANDAU = ModelSpec(
    id="PM-061", name="Stuart–Landau oscillators (all-to-all)", engine="E4",
    summary="Many oscillators that can change their amplitude as well as their phase, each pulled "
            "towards the average of all. Depending on the coupling strength and on how different their "
            "natural frequencies are, they lock to one frequency, ignore each other, stop altogether "
            "(amplitude death), or the whole population keeps pulsing, regularly or chaotically.",
    rule=OdeRule(system="stuart-landau", variables=("x", "y")),
    params=(
        ParamSpec(name="coupling", symbol="K", meaning="coupling strength: how strongly every oscillator "
                  "is pulled towards the centroid of all oscillators", lower=0.0, default=0.8,
                  default_origin="source", default_reason=_FIG1),
        ParamSpec(name="width", symbol="Δ", meaning="width of the distribution g(ω) of natural "
                  "frequencies, measured as 1/(π g(0))", unit="1/time", lower=0.0, default=0.4,
                  default_origin="source", default_reason=_FIG1),
        ParamSpec(name="frequencies", symbol="g(ω)", kind="choice",
                  choices=("uniform", "triangle", "gaussian", "lorentzian"),
                  meaning="distribution of the natural frequencies; the oscillators are given its "
                          "quantiles, not random draws", default="uniform", default_origin="source",
                  default_reason="Table 1 (the four distributions and the frequency of oscillator j); "
                                 + _FIG1),
        ParamSpec(name="oscillators", symbol="N", meaning="number of oscillators", lower=2.0,
                  default=800.0, default_origin="source",
                  default_reason="Sec. 3 ('The number of oscillators used was 800')"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("square", "aligned", "circle"),
                  meaning="where the oscillators start: at random in the square |x| < 1, |y| < 1; all "
                          "at x = 1, y = 0; or at random on the circle of radius sqrt(1 − K)",
                  default="square", default_origin="source",
                  default_reason="Sec. 3, initial conditions (a), (b) and (c); Fig. 1 starts 'from a "
                                 "random initial condition' off that circle, which is (a)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/0167-2789(91)90129-w",
        implemented_from="Matthews, Mirollo, Strogatz, 'Dynamics of a large system of coupled nonlinear "
                         "oscillators', Physica D 52, 293-331 (1991); the published article, as the scan "
                         "on the third author's web page",
        url="https://www.stevenstrogatz.com/articles/dynamics-of-a-large-system-of-coupled-nonlinear-oscillators",
        read="full",
        locations="Sec. 2: Eqs. 2.1-2.7 and Table 1; Sec. 3: numerical method, number of oscillators, "
                  "initial conditions, the states and the captions of Figs. 1-17; Sec. 4 (boundedness); "
                  "Sec. 5: Eqs. 5.1-5.2; Sec. 6.1: Eqs. 6.1.12-6.1.14; Sec. 7.1: Eqs. 7.1.1-7.1.9; "
                  "Sec. 7.2: Eq. 7.2.6; Sec. 7.6; Sec. 7.7: Eqs. 7.7.6-7.7.7; appendix",
        notes="Read in full (39 pages: the text layer of the scan, with Table 1 and the equations used "
              "checked against the page images). The source defines the model for all-to-all coupling "
              "only ('each oscillator is coupled equally to all the others'); it names coupling on a "
              "random net and on a lattice as the work of another author and as a direction for "
              "future research. The model therefore runs without a network, although the registry "
              "lists static and multilayer networks, and the registry's parameter ω is not free: the "
              "frequencies are the quantiles of Table 1, with mean zero (the frame turning at the mean "
              "frequency). The equation has no amplitude-dependent frequency ('shear') term; the "
              "source leaves it out. The source integrated with a fourth-order Runge-Kutta scheme of "
              "step 0.25; the engine uses its adaptive scheme. Two statements of the source are "
              "reproduced only in part. (1) Sec. 7.7 says the series of Eq. 7.7.6 gives the boundary "
              "of frequency locking for the uniform distribution 'correct to 1% for any K up to 0.7' "
              "compared with the authors' simulations. For 800 oscillators the stable locked state "
              "ends at 0.998, 0.995 and 0.991 of the series at K = 0.1, 0.2 and 0.3, but at 0.985, "
              "0.980, 0.974 and 0.969 of it at K = 0.4, 0.5, 0.6 and 0.7. (2) Sec. 3.7 says the motion "
              "of the centroid in the incoherent state 'falls by a factor of two' from 800 to 3200 "
              "oscillators. At K = 0.8, Δ = 0.76 (Fig. 5) the factor is 2.10 ± 0.18 over t = 20 to 100, "
              "the span of Fig. 5, but R goes on sinking slowly and for t = 300 to 1500 the factor is "
              "1.6. See docs/REGISTRY_ISSUES.md 21.C.3 and 21.C.4. The comparison with Satoh's random "
              "net in Sec. 8.2 (K = 0.573 predicted by Eq. 7.7.6 for Δ = 2/7) could not be followed: "
              "the series as printed gives Δ = 0.328 at K = 0.573; Satoh's paper was not read. Not "
              "checked: the period-doubling and quasiperiodic routes to chaos (Secs. 3.8-3.9), the "
              "hysteresis of Sec. 3.10 and the phase diagrams of Figs. 17-18 beyond the points listed "
              "in the tests.",
    ),
    analytic=("stuart_landau_frequencies", "stuart_landau_kernel_integral", "stuart_landau_death_width",
              "stuart_landau_incoherence_width", "stuart_landau_locking_width",
              "stuart_landau_locked_state"),
    verification=(
        _SL + "test_frequencies_are_the_quantiles_of_table_1[uniform]",
        _SL + "test_frequencies_are_the_quantiles_of_table_1[triangle]",
        _SL + "test_frequencies_are_the_quantiles_of_table_1[gaussian]",
        _SL + "test_frequencies_are_the_quantiles_of_table_1[lorentzian]",
        _SL + "test_against_an_independent_integration_of_eq_2_2[uniform-square]",
        _SL + "test_against_an_independent_integration_of_eq_2_2[lorentzian-aligned]",
        _SL + "test_against_an_independent_integration_of_eq_2_2[triangle-circle]",
        _SL + "test_against_an_independent_integration_of_eq_2_2[gaussian-square]",
        _SL + "test_two_oscillators_exact_locked_state[0.8-0.2-True]",
        _SL + "test_two_oscillators_exact_locked_state[0.8-0.25-True]",
        _SL + "test_two_oscillators_exact_locked_state[1.6-0.3-True]",
        _SL + "test_two_oscillators_exact_locked_state[0.8-0.6-False]",
        _SL + "test_every_oscillator_ends_inside_the_unit_circle[0.8-0.4-uniform]",
        _SL + "test_every_oscillator_ends_inside_the_unit_circle[0.3-1.5-lorentzian]",
        _SL + "test_every_oscillator_ends_inside_the_unit_circle[1.2-0.8-gaussian]",
        _SL + "test_every_oscillator_ends_inside_the_unit_circle[0.0-0.5-triangle]",
        _SL + "test_death_and_incoherence_boundaries_against_quadrature[uniform]",
        _SL + "test_death_and_incoherence_boundaries_against_quadrature[triangle]",
        _SL + "test_death_and_incoherence_boundaries_against_quadrature[gaussian]",
        _SL + "test_death_and_incoherence_boundaries_against_quadrature[lorentzian]",
        _SL + "test_amplitude_death_sets_in_at_the_width_of_eq_5_1[uniform-1.5]",
        _SL + "test_amplitude_death_sets_in_at_the_width_of_eq_5_1[lorentzian-1.5]",
        _SL + "test_amplitude_death_sets_in_at_the_width_of_eq_5_1[gaussian-1.2]",
        _SL + "test_amplitude_death_sets_in_at_the_width_of_eq_5_1[triangle-2.0]",
        _SL + "test_locked_state_satisfies_the_equations_of_sec_7_1[0.8-0.4-uniform]",
        _SL + "test_locked_state_satisfies_the_equations_of_sec_7_1[0.8-0.38-uniform]",
        _SL + "test_locked_state_satisfies_the_equations_of_sec_7_1[1.5-1.0-uniform]",
        _SL + "test_locked_state_satisfies_the_equations_of_sec_7_1[1.3-0.6-lorentzian]",
        _SL + "test_locked_state_satisfies_the_equations_of_sec_7_1[0.6-0.2-triangle]",
        _SL + "test_locked_order_parameter_for_infinitely_many_oscillators",
        _SL + "test_locking_boundary_of_eq_7_7_6_at_small_coupling",
        _SL + "test_no_stable_locking_below_k_1_for_a_distribution_with_tails",
        _SL + "test_incoherent_state_of_fig_5_and_chaotic_state_of_fig_12",
        _SL + "test_largest_lyapunov_exponent_in_the_chaotic_state_of_fig_13",
        _SL + "test_symmetrical_large_oscillations_of_fig_8",
        _SL + "test_oscillations_about_the_locked_state_of_fig_10",
    ),
    notes="A run needs an end time. The frequencies are fixed by the distribution, the width and the "
          "number of oscillators; only the starting points are random (not even those for the start "
          "'aligned'), so realisations differ in the starting points alone. R is the distance of the "
          "centroid of all oscillators from the origin (the order parameter), X and Y are its "
          "coordinates; max_speed is the speed of the fastest oscillator, zero when the population is "
          "locked or dead. Everything is seen in the frame that turns at the mean frequency: a locked "
          "population stands still. A single run also returns, for every oscillator, its natural "
          "frequency, position, amplitude, phase and speed at the end. Initial values, if given, are "
          "the N real parts followed by the N imaginary parts. Parameter pairs of the source's "
          "figures, all for the uniform distribution: locking (K, Δ) = (0.8, 0.4); incoherence "
          "(0.8, 0.76); large oscillations (1.0, 0.75) and (0.7, 0.42); small oscillations about the "
          "locked state (1.1, 0.8); chaos (0.8, 0.64); partial locking for the Gaussian (0.8, 0.42). "
          "The unsteady states need a few hundred time units. The integration takes steps that "
          "shorten with the fastest natural frequency, and the outermost frequencies of the Lorentzian "
          "grow with the number of oscillators (255 Δ for 800 of them), so such runs are slow; a run "
          "ends with the reason size-limit after 5e9 oscillator updates (the scalar "
          "oscillator_updates counts them; the default run of 100 time units needs about 5e6).",
)

OSCILLATORS3_SPECS = (STUART_LANDAU,)

BLOCKED_OSCILLATORS3: dict[str, str] = {
    "PM-059": "Winfree: the registry's source (Winfree, 'Biological rhythms and the behavior of "
              "populations of coupled oscillators', J. Theor. Biol. 16, 15-42 (1967)) could not be "
              "read. The publisher's page refused automated access (HTTP 403 at sciencedirect.com), "
              "its text-mining address needs a key (HTTP 400), and OpenAlex, Unpaywall, Semantic "
              "Scholar and Europe PMC list no open copy; searches found none on an author's or "
              "institution's page. The texts that are open (Ariaratnam and Strogatz 2001, "
              "arXiv:nlin/0012017, and later papers) are different papers that restate the model in "
              "their own form; no substitute approved.",
    "PM-183": "Coupled chaotic oscillators: the registry's source (Pecora and Carroll, "
              "'Synchronization in chaotic systems', Phys. Rev. Lett. 64, 821-824 (1990)) could not "
              "be read. The publisher's pages refused automated access (HTTP 403 at journals.aps.org "
              "and link.aps.org), and OpenAlex, Unpaywall, Semantic Scholar and Europe PMC list no "
              "open copy; searches found none on an author's or institution's page. The open texts "
              "by the same authors (the 1997 review in Chaos, the 2015 retrospective) are different "
              "papers; no substitute approved.",
}
