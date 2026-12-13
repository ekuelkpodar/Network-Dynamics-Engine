"""Specs of two biological models without a network: the Epileptor (PM-221,
engine E4), five variables that produce seizure-like events, and the
integrodifference model of an invading population (PM-323, engine E4); and
the reason why a third model of the same work package, nucleated protein
aggregation (PM-310), is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import IntegrodifferenceRule, ModelSpec, OdeRule, ParamSpec, SourceRef

_EP = "tests/verification/test_e4_epileptor.py::"
_ID = "tests/verification/test_e4_integrodifference.py::"
_VALUES = ("section 'The Epileptor', the line of values under the equations: 'x0 = −1.6; y0 = 1; "
           "τ0 = 2857; τ1 = 1; τ2 = 10; Irest1 = 3.1; Irest2 = 0.45; γ = 0.01'")
_NOISE = ("section 'The Epileptor': 'Noise is introduced into each equation as linear additive "
          "Gaussian white noise with zero mean and a variance of 0.025 for the first subsystem "
          "and 0.25 for the second subsystem'")
_FIG2 = ("caption of Fig. 2: 'growth governed by the Beverton-Holt curve with R0 = 10.0 ... "
         "iterated for 12 generations starting with an initial point source of strength "
         "N0 = 50/32 767 centered at the origin ... on a domain of length 50 with 32 768 grid "
         "points'")

EPILEPTOR = ModelSpec(
    id="PM-221", name="Epileptor", engine="E4",
    summary="Five variables on three time scales that imitate the electrical activity of a piece "
            "of brain tissue which has seizures. A fast pair produces rapid discharges, a slower "
            "pair produces spike-and-wave events, and one very slow variable, the permittivity, "
            "drifts until the tissue tips into a seizure and then drifts back until the seizure "
            "stops. With the source's values, seizures begin and end by themselves, again and "
            "again; a parameter for the excitability of the tissue decides whether they occur at "
            "all.",
    rule=OdeRule(system="epileptor", variables=("x1", "y1", "z", "x2", "y2")),
    params=(
        ParamSpec(name="x0", symbol="x0", meaning="excitability of the tissue: the value of x1 "
                  "towards which the slow variable z pulls. Above about −2.06 (with the other "
                  "values at their defaults) the resting state is unstable and seizures recur; "
                  "below it the tissue stays at rest", default=-1.6, default_origin="source",
                  default_reason=_VALUES),
        ParamSpec(name="y0", symbol="y0", meaning="constant in the equation of y1",
                  default=1.0, default_origin="source", default_reason=_VALUES),
        ParamSpec(name="tau0", symbol="τ0", meaning="time scale of the slow permittivity "
                  "variable z, in units of the time scale of the first subsystem (τ1 = 1)",
                  unit="time", lower=0.0, default=2857.0, default_origin="source",
                  default_reason=_VALUES),
        ParamSpec(name="tau2", symbol="τ2", meaning="time scale of y2, the slow variable of the "
                  "second subsystem", unit="time", lower=0.0, default=10.0,
                  default_origin="source", default_reason=_VALUES),
        ParamSpec(name="i_rest1", symbol="I_rest1", meaning="constant input to the first subsystem",
                  default=3.1, default_origin="source", default_reason=_VALUES),
        ParamSpec(name="i_rest2", symbol="I_rest2", meaning="constant input to the second "
                  "subsystem", default=0.45, default_origin="source", default_reason=_VALUES),
        ParamSpec(name="gamma", symbol="γ", meaning="rate at which the coupling from the first to "
                  "the second subsystem forgets: the second subsystem receives x1 averaged over "
                  "about 1/γ time units", unit="1/time", lower=0.0, default=0.01,
                  default_origin="source", default_reason=_VALUES),
        ParamSpec(name="noise1", symbol="", meaning="variance per unit of time of the white noise "
                  "added to the equations of x1 and y1 (0: none)", unit="1/time", lower=0.0,
                  default=0.025, default_origin="source", default_reason=_NOISE),
        ParamSpec(name="noise2", symbol="", meaning="variance per unit of time of the white noise "
                  "added to the equations of x2 and y2 (0: none)", unit="1/time", lower=0.0,
                  default=0.25, default_origin="source", default_reason=_NOISE),
        ParamSpec(name="dt", symbol="Δt", meaning="step of the fixed-step integration that is "
                  "used when there is noise (without noise the step is chosen automatically and "
                  "this value is not used)", unit="time", lower=0.0, default=0.05,
                  default_origin="chosen",
                  default_reason="the source does not state its step. 0.05 is a twentieth of the "
                                 "fastest time scale (τ1 = 1); with a noise too weak to matter "
                                 "the scheme with this step stays within 0.004 of the adaptive "
                                 "integration in z over 4000 time units and counts the same "
                                 "seizures (measured)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1093/brain/awu133",
        implemented_from="Jirsa, Stacey, Quilichini, Ivanov, Bernard, 'On the nature of seizure "
                         "dynamics', Brain 137, 2210-2230 (2014); read as the copy the authors "
                         "deposited in the HAL repository (hal-03626097, 35 pages: the article in "
                         "the journal's layout followed by the supplementary material)",
        url="https://amu.hal.science/hal-03626097", read="sections",
        locations="Section 'The Epileptor': the five equations, the functions g, f1 and f2, the "
                  "line of parameter values, the initial conditions, the noise and the "
                  "integration method; 'Dynamics of the Epileptor' with Figs. 3 to 5 (the "
                  "bifurcations at onset and offset, the time course); supplementary material, "
                  "'Alternative formulation of Epileptor equations' (the integral as a sixth "
                  "variable u) and the caption of supplementary Fig. 5 (other noise levels)",
        notes="Read: the abstract, the introduction, the theory sections (taxonomy of seizures, "
              "saddle-node onset, homoclinic offset, 'The Epileptor', 'Dynamics of the "
              "Epileptor'), the passages of the results and discussion on noise and on the "
              "logarithmic scaling, and the supplementary text on the alternative formulation "
              "and the figure captions on simulations. Not read closely: the experimental "
              "methods and the experimental results (recordings in mouse hippocampus, zebrafish "
              "and patients), which define nothing of the model. The equations and parameter "
              "values are printed in the PDF as an image and were read from that image. The "
              "PubMed Central copy named in the registry's access list answered a plain request "
              "with an automated-access check; the HAL copy is the same article. "
              "The source defines one Epileptor, without a network; the registry's 'coupled "
              "units spread seizures across a brain network' belongs to later papers and is "
              "not implemented. Stated in full in the source: the equations, all constants and "
              "the initial values (x1 = 0, y1 = 5, z = 3, x2 = 0, y2 = 0). Not stated, and what "
              "is done here: (1) the integration step (see dt); (2) what 'variance' of a white "
              "noise means once time is discretised: here the noise term of each equation is "
              "sqrt(variance) times a white noise of unit strength, so the increment over a "
              "step Δt has variance 0.025 Δt or 0.25 Δt; a program that adds a normal number of "
              "that variance at every step, or multiplies it by the step, gives a different "
              "noise strength for the same numbers; (3) whether z has noise: 'each equation' is "
              "followed by values for the two subsystems only, so z has none here. The source "
              "integrates with the Euler-Maruyama method; here the stochastic Heun scheme is "
              "used, which converges to the same solution for additive noise. Nothing of this "
              "affects the model without noise (noise1 = noise2 = 0), on which the "
              "verification rests. The source publishes no number for a simulated quantity "
              "(no seizure length, period or threshold), only figures without readable scales, "
              "so there is no published value to reproduce; what the source states in words "
              "(seizures recur by themselves; the baseline of x1 + x2 shifts at onset and back "
              "at offset; the discharges slow down towards the offset) is checked. Measured "
              "without noise at the default values: seizures of about 900 time units starting "
              "every 1900 time units. The "
              "value x0 ≈ −2.06 below which the tissue stays at rest is this library's "
              "calculation from the source's equations (the fold of the fast subsystem at "
              "x1 = −4/3), not a number of the source.",
    ),
    analytic=("epileptor_resting_state", "epileptor_critical_excitability"),
    verification=(
        _EP + "test_matches_independent_integration_of_the_integral_form",
        _EP + "test_settles_on_the_resting_state_below_the_critical_excitability",
        _EP + "test_seizures_recur_above_the_critical_excitability_and_not_below",
        _EP + "test_baseline_shift_and_slowing_of_discharges",
        _EP + "test_noise_strength_of_the_fixed_step_scheme",
        _EP + "test_fixed_step_scheme_agrees_with_adaptive_integration",
    ),
    notes="Runs without a network. A run needs a time limit (max_time); time is in units of the "
          "fastest time scale of the model, and with the default values one seizure and the "
          "quiet stretch after it take about 1900 units, so a limit of 4000 to 10000 shows "
          "several. 201 values of each variable are recorded, evenly spaced: enough to see the "
          "seizures, not the single discharges inside them. A seizure is counted from the "
          "recorded time at which the running mean of x1 over about 1/γ time units rises above "
          "−0.5 until it falls below −1 (this library's measure; the source gives none), "
          "leaving out the first 3/γ time units. Initial values, if given, are the five numbers "
          "x1, y1, z, x2, y2; otherwise the source's. With noise, runs with different seeds "
          "differ; without it every run is the same. A run with noise takes at most 20 million "
          "steps of length dt.",
)

INTEGRODIFFERENCE = ModelSpec(
    id="PM-323", name="Integrodifference invasion", engine="E4",
    summary="A population on a line that lives in separate generations. In every generation it "
            "first grows where it is, then every offspring moves a random distance drawn from a "
            "dispersal kernel. Starting from one spot the population spreads outwards. With a "
            "kernel whose tail falls off exponentially or faster the front settles to a constant "
            "speed; with a fat-tailed kernel it keeps accelerating. With an Allee effect (no "
            "growth below a threshold density) a population that starts on too small a range "
            "collapses.",
    rule=IntegrodifferenceRule(growth="growth", kernel="kernel", start="start"),
    params=(
        ParamSpec(name="growth", symbol="f", kind="choice",
                  choices=("beverton-holt", "ricker", "linear", "allee-step"),
                  meaning="growth in one generation at density N. 'beverton-holt': "
                          "R0 N / (1 + (R0 − 1) N / K). 'ricker': N exp(r (1 − N/K)) with "
                          "r = ln R0. 'linear': R0 N, without any limit. 'allee-step': K where "
                          "N is at least the Allee threshold, otherwise 0",
                  default="beverton-holt", default_origin="source",
                  default_reason="section 'Empirical example': 'We use the Beverton-Holt curve "
                                 "throughout this section'"),
        ParamSpec(name="r0", symbol="R0", meaning="net reproductive rate: offspring per "
                  "individual at low density (not used by 'allee-step')", lower=0.0,
                  default=10.0, default_origin="source", default_reason=_FIG2),
        ParamSpec(name="capacity", symbol="K", meaning="carrying capacity: the density at which "
                  "growth just replaces the population (not used by 'linear')",
                  unit="individuals per km", lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no number for K; the densities of its Fig. 2 "
                                 "level off at 1.0, and K = 1 makes the threshold of Fig. 3 "
                                 "(0.05) a twentieth of the capacity"),
        ParamSpec(name="allee_threshold", symbol="N_c", meaning="density below which nothing "
                  "grows, for 'allee-step' (not used otherwise). The range of the population is "
                  "then measured at this density", unit="individuals per km", lower=0.0,
                  default=0.2, default_origin="source",
                  default_reason="caption of Fig. 7: 'the threshold Nc/K has been set to 0.2' "
                                 "(with K = 1)"),
        ParamSpec(name="kernel", symbol="k", kind="choice",
                  choices=("normal", "laplace", "root-exponential", "cauchy"),
                  meaning="probability density of the distance x an offspring moves. 'normal': "
                          "sqrt(b/π) exp(−b x²). 'laplace': (b/2) exp(−b |x|). "
                          "'root-exponential': (α²/4) exp(−α sqrt|x|), fat-tailed. 'cauchy': "
                          "β / (π (β² + x²)), with tails so fat that it has no mean distance",
                  default="root-exponential", default_origin="chosen",
                  default_reason="the source fits five kernels to the same data; this one "
                                 "(its density function 4) 'provides the best fit to the data' "
                                 "and is the one that gives an accelerating invasion"),
        ParamSpec(name="normal_b", symbol="b", meaning="constant of the 'normal' kernel; its "
                  "variance is 1/(2b)", unit="1/km²", lower=0.0, default=608.1,
                  default_origin="source",
                  default_reason="Fig. 1, curve 1: 'N = e^(a − b x²) ... b = 608.1'"),
        ParamSpec(name="laplace_b", symbol="b", meaning="constant of the 'laplace' kernel; the "
                  "mean distance moved is 1/b", unit="1/km", lower=0.0, default=27.8,
                  default_origin="source",
                  default_reason="Fig. 1, curve 7: 'b = 27.8'; caption of Fig. 7: 'the Laplace "
                                 "redistribution kernel in Fig. 1 (density function 7) with "
                                 "b = 27.8'"),
        ParamSpec(name="root_alpha", symbol="α", meaning="constant of the 'root-exponential' "
                  "kernel", unit="1/sqrt(km)", lower=0.0, default=6.730678,
                  default_origin="source",
                  default_reason="section 'Empirical example': 'it is just Eq. 20 with "
                                 "α = 6.730678'"),
        ParamSpec(name="cauchy_beta", symbol="β", meaning="constant of the 'cauchy' kernel: half "
                  "of the offspring move less than β", unit="km", lower=0.0, default=0.036,
                  default_origin="chosen",
                  default_reason="the source treats the Cauchy kernel in formulas only (Eqs. "
                                 "22-24) and gives no number; 0.036 km = 1/27.8 is the mean "
                                 "distance of the source's Laplace kernel"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("point", "interval"),
                  meaning="the population of generation 0. 'point': all of it at the origin (a "
                          "point source of strength source_strength). 'interval': density K "
                          "within initial_half_range of the origin, none outside",
                  default="point", default_origin="source", default_reason=_FIG2),
        ParamSpec(name="source_strength", symbol="N0", meaning="number of individuals of the "
                  "point source (start 'point'); they are put in the grid cell at the origin",
                  unit="individuals", lower=0.0, default=50.0 / 32767.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="initial_half_range", symbol="x_0", meaning="half the length of the "
                  "occupied interval at the start (start 'interval')", unit="km", lower=0.0,
                  default=0.0688, default_origin="source",
                  default_reason="caption of Fig. 9: 'The spatial extent x_t was chosen to be "
                                 "0.0688 km'"),
        ParamSpec(name="extent_threshold", symbol="N̄", meaning="density that marks the edge of "
                  "the population: its extent is the distance from the origin at which the "
                  "density first falls below this value (with 'allee-step' the Allee threshold "
                  "is used instead)", unit="individuals per km", lower=0.0, default=0.05,
                  default_origin="source",
                  default_reason="caption of Fig. 3: 'the distance from the source where the "
                                 "population first reached the threshold N̄ = 0.05'"),
        ParamSpec(name="domain_length", symbol="L", meaning="length of the stretch of line that "
                  "is simulated", unit="km", lower=0.0, default=50.0, default_origin="source",
                  default_reason=_FIG2),
        ParamSpec(name="grid_points", symbol="", meaning="number of evenly spaced grid points "
                  "on the domain (5 to 70 000); the work per generation grows with its square",
                  lower=5.0, upper=70000.0, default=32768.0, default_origin="source",
                  default_reason=_FIG2),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.2307/2265698",
        implemented_from="Kot, Lewis, van den Driessche, 'Dispersal data and the spread of "
                         "invading organisms', Ecology 77(7), 2027-2042 (1996); read as the scan "
                         "of the journal article held at zenodo.org (record 10753172)",
        url="https://zenodo.org/records/10753172", read="sections",
        locations="'Model': Eqs. 1-6 (growth functions, the integrodifference equation); "
                  "'Analytic results': Eqs. 7-24 (speed from the moment-generating function, "
                  "the three classes of kernels, the extent for the root-exponential and Cauchy "
                  "kernels); 'Empirical example' with Figs. 1-5 and their captions (kernels and "
                  "constants, the numerical method, the threshold); 'Spread with Allee effect': "
                  "Eqs. 25-28, Figs. 6-10; Appendix B: Eqs. B.1-B.10",
        notes="Read: the abstract, 'Model', 'Analytic results', 'Empirical example', 'Spread "
              "with Allee effect', 'Discussion', all figure captions, Appendix B, and of "
              "Appendix A the part on fat-tailed kernels (Eqs. A.14-A.39). Skimmed only: the "
              "introduction and the first part of Appendix A (derivation of Eqs. 9a-b). The scan "
              "has a text layer; equations that it garbles were read from the page images. "
              "The source's model has no network: space is a continuous line. The registry "
              "lists a static network as substrate; none is implemented. "
              "Of the five kernels fitted in the source's Fig. 1, three are implemented "
              "(1 normal, 4 root-exponential, 7 Laplace). Kernels 2 and 3 are logarithmic "
              "curves, N = a − b ln x and one with a further term, which end at a largest "
              "distance and whose normalised form the source shows only as a drawing; they are "
              "not implemented. The Cauchy kernel of "
              "Eq. 22 is implemented in addition. "
              "The integral is the extended trapezoidal rule on the source's grid, as in the "
              "source, but added up term by term and not with fast Fourier transforms as "
              "there; see the notes of the model for the reason. The source does not say how "
              "the point source is put on the grid, nor where on a grid of 32 768 points the "
              "origin lies; here the whole strength N0 is put in one grid cell (density "
              "N0/Δx there; with the source's numbers, N0 = Δx = 50/32 767, that density is "
              "1), and that cell is the origin. The extent is read off by linear "
              "interpolation between grid points. "
              "Reproduced from the source: the speeds of Eq. 13 (normal kernel) and Eqs. 9a-b "
              "(Laplace kernel); the extent of Eq. 21 for the root-exponential kernel, which "
              "the source's Fig. 5 compares with its simulation; Eq. 23 for the Cauchy kernel; "
              "and the Allee numbers of the captions of Figs. 7 and 9 (0.0330 km per "
              "generation, critical range 0.0184 km, range 0.0688 km → 0.101 km). See the "
              "verification tests and REGISTRY_ISSUES 15.C for the measured values.",
    ),
    analytic=("invasion_speed", "invasion_extent_root_exponential", "invasion_extent_cauchy",
              "allee_spread_per_generation", "allee_critical_range", "allee_laplace_next_range"),
    verification=(
        _ID + "test_linear_growth_with_normal_kernel_is_a_widening_normal_curve",
        _ID + "test_linear_growth_with_cauchy_kernel_follows_equation_23",
        _ID + "test_constant_speeds_of_equations_13_and_9[normal]",
        _ID + "test_constant_speeds_of_equations_13_and_9[laplace]",
        _ID + "test_root_exponential_kernel_accelerates_as_equation_21",
        _ID + "test_allee_step_follows_appendix_b",
        _ID + "test_allee_numbers_of_figures_7_and_9",
        _ID + "test_allee_critical_range_decides_success",
        _ID + "test_kernels_are_probability_densities[normal]",
        _ID + "test_kernels_are_probability_densities[laplace]",
        _ID + "test_kernels_are_probability_densities[root-exponential]",
        _ID + "test_kernels_are_probability_densities[cauchy]",
        _ID + "test_dispersal_is_the_trapezoidal_sum",
    ),
    notes="Runs without a network. Time is in generations and a run ends at the step limit (12 "
          "generations unless another is given, as in the source's figures). It ends earlier, "
          "with 'size-limit', when the population reaches an end of the domain, and with "
          "'absorbed' when nothing is left (possible with 'allee-step'). Distances are in "
          "kilometres with the default values, which are fitted to fruit flies. The extent, its "
          "advance per generation, the total population and the highest density are recorded "
          "per generation; the density at every grid point at the end is stored with a single "
          "run. The model has no randomness: every run with the same values is the same. With "
          "the default grid a generation takes about 0.2 seconds. The dispersal "
          "integral is summed term by term: a fast Fourier transform, as the source used, "
          "leaves rounding errors of about 1e-16 of the highest density everywhere, and after "
          "some fifteen generations of tenfold growth these would have grown into a population "
          "of their own ahead of the front.",
)

BIOLOGY2_SPECS = (EPILEPTOR, INTEGRODIFFERENCE)

BLOCKED_BIOLOGY2: dict[str, str] = {
    "PM-310": "Nucleated protein aggregation: the registry's source (Knowles, Waudby, Devlin, "
              "Cohen, Aguzzi, Vendruscolo, Terentjev, Welland, Dobson, 'An analytical solution "
              "to the kinetics of breakable filament assembly', Science 326, 1533 (2009)) could "
              "not be read. The one open copy on record (University of Zurich repository, "
              "doi 10.5167/uzh-31902) answers a plain request with an automated-access check, "
              "and the file itself is not public: the repository's own programming interface "
              "lists it and answers a request for it with 'unauthorized' (401). A title search "
              "on arXiv finds no preprint, and the other repository copy listed by open-access indexes "
              "(UCL Discovery) also answers with an automated-access check. Only the abstract "
              "was seen. The paper's supporting online material was not available either. A "
              "paper by another author found on arXiv (1006.3022, 'An accurate numerical "
              "solution to the kinetics of breakable filament assembly') is a different paper, "
              "hence a substitute, and was not read. Nothing was implemented; see "
              "REGISTRY_ISSUES 15.C.1.",
}
