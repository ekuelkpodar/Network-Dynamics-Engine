"""Spec of the fire-diffuse-fire model of calcium waves (PM-241, engine E4, no
network), and the reasons why two other models of the same work package are
not implemented (PM-205 and PM-190).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_FDF = "tests/verification/test_e4_fire_diffuse_fire.py::"
_FIG2A = "caption of Fig. 2a (immature Xenopus oocyte)"
_NO_START = "the source does not say how its waves are started. "

FIRE_DIFFUSE_FIRE = ModelSpec(
    id="PM-241", name="Fire-diffuse-fire", engine="E4",
    summary="Calcium release sites sit at regular intervals in a medium in which calcium diffuses. "
            "A site opens when the calcium concentration at it reaches a threshold, releases a "
            "fixed amount and stays shut afterwards; the calcium it released diffuses to the next "
            "site and opens it. The wave travels in jumps when a site releases faster than calcium "
            "diffuses from site to site, and smoothly when release is the slower process.",
    rule=OdeRule(system="fire-diffuse-fire", variables=("fired_at",)),
    params=(
        ParamSpec(name="spacing", symbol="d", meaning="distance between neighbouring release sites",
                  unit="µm", lower=0.0, default=3.9, default_origin="source", default_reason=_FIG2A),
        ParamSpec(name="open_time", symbol="τ", meaning="time a site stays open once it has fired; it "
                  "releases at a constant rate during that time (0: all at once)", unit="s", lower=0.0,
                  default=0.05, default_origin="source", default_reason=_FIG2A),
        ParamSpec(name="diffusion", symbol="D", meaning="diffusion coefficient of calcium, buffering "
                  "included", unit="µm²/s", lower=0.0, default=25.0, default_origin="source",
                  default_reason=_FIG2A),
        ParamSpec(name="threshold", symbol="[Ca]T", meaning="calcium concentration at which a site "
                  "fires", unit="µM", lower=0.0, default=0.25, default_origin="source",
                  default_reason=_FIG2A),
        ParamSpec(name="basal", symbol="[Ca]b", meaning="calcium concentration before any release",
                  unit="µM", lower=0.0, default=0.05, default_origin="source", default_reason=_FIG2A),
        ParamSpec(name="release", symbol="σ", meaning="amount of calcium one site releases, after "
                  "buffering", unit="µmol", lower=0.0, default=3.5e-14, default_origin="source",
                  default_reason=_FIG2A + ". With the other values of that caption it gives "
                                 "Γ = 2.95 and a wave of 19.3 µm/s; the text quotes Γ = 3.05 and "
                                 "20 µm/s (see the notes)"),
        ParamSpec(name="sites", symbol="n", meaning="number of release sites in the array", lower=2.0,
                  upper=2000.0, default=40.0, default_origin="chosen",
                  default_reason="the source's array is unbounded. 40 sites are enough for the wave "
                                 "to settle to its steady speed (to seven digits after about 20 "
                                 "sites) and a run takes about half a second"),
        ParamSpec(name="initial_sites", symbol="", meaning="number of sites at the start of the array "
                  "that set the wave off", lower=1.0, default=5.0, default_origin="chosen",
                  default_reason=_NO_START + "With the default values a block of 3 sites firing "
                                 "together is the smallest that starts a wave; 5 leaves a margin"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("block", "steady-wave"),
                  default="block", default_origin="chosen",
                  default_reason=_NO_START + "A block of sites firing together is the plainest way",
                  meaning="how the initial sites fire: 'block', all at time 0; 'steady-wave', one "
                          "after the other at the pace of the steady wave computed for the "
                          "parameters, the last of them at time 0. A block cannot start a wave "
                          "when Γ is 2 or less; 'steady-wave' needs the steady wave to exist"),
        ParamSpec(name="scan_step", symbol="", meaning="step, in units of the diffusion time d²/D "
                  "between sites, with which the engine looks for the moment the next site reaches "
                  "the threshold; inside the step the moment is located exactly", lower=0.0,
                  default=0.002, default_origin="chosen",
                  default_reason="not part of the model: the solution between firings is exact. "
                                 "Nothing arrives from a source one spacing away in less than 0.01 "
                                 "d²/D (the kernel is below 1e-10 until then), so the level does "
                                 "not vary on the scale of the step; "
                                 "0.0005, 0.002 and 0.02 give the same firing times to 1e-9"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.96.11.6060",
        implemented_from="Ponce Dawson, Keizer, Pearson, 'Fire-diffuse-fire model of dynamics of "
                         "intracellular calcium waves', Proc. Natl. Acad. Sci. USA 96, 6060-6063 "
                         "(1999); the published article, as the copy in the digital library of the "
                         "Faculty of Exact and Natural Sciences of the University of Buenos Aires "
                         "(the first author's institution)",
        url="https://bibliotecadigital.exactas.uba.ar/download/paper/paper_00278424_v96_n11_p6060_Dawson.pdf",
        read="full",
        locations="Eqs. 1-2 (Γ and β); Eq. 9 with the paragraph after it (the model: point sources, "
                  "a site fires at the first time its concentration takes the threshold value, "
                  "releases σ during τ); Eqs. 3-8 (steady waves, the saltatory and continuous "
                  "limits, Luther's equation); captions of Fig. 2a and 2b (parameter values and "
                  "wave speeds); the paragraphs on myocytes and on the sensitivity of the speed",
        notes="All four pages were read (text, captions of the three figures, the appendix with "
              "Eq. 9); the figures themselves were not measured. The explicit form of the function F "
              "of Eq. 3 is in the source's ref. 25, a different paper, and was not consulted: the "
              "steady-wave condition used here is derived from Eq. 9. The registry lists a static "
              "network; the source's model is a regular array of sites on a line in a continuous "
              "medium, so the model runs without a network and the array is a parameter. Not "
              "implemented: release sites in two or three dimensions, irregular spacing, pumps "
              "(the source leaves them out as well). The source does not say how a wave is "
              "started nor how long its array is; both are parameters here, marked as ours. "
              "The caption of Fig. 2a and the text disagree in the second digit: the caption's "
              "values give Γ = 2.95, β = 0.082 and 19.3 µm/s, the text says Γ = 3.05, β = 0.08 "
              "and 20 µm/s, which the engine gives for those two numbers (20.1 µm/s). The "
              "sentence that a 50 times shorter open time changes the speed of Fig. 2a 'by only "
              "a few percent' is not confirmed: the engine and the steady-wave condition both "
              "give 8% (20.1 to 21.7 µm/s). See REGISTRY_ISSUES 13.B.1.",
    ),
    analytic=("fdf_release_ratio", "fdf_time_ratio", "fdf_wave_condition", "fdf_wave_speed",
              "fdf_luther_speed"),
    verification=(
        _FDF + "test_firing_times_solve_the_integral_form_of_eq_9",
        _FDF + "test_released_calcium_is_conserved",
        _FDF + "test_agrees_with_a_finite_difference_solution_of_eq_9",
        _FDF + "test_wave_settles_on_the_steady_wave_condition",
        _FDF + "test_wave_speeds_of_figure_2",
        _FDF + "test_saltatory_and_continuous_waves",
        _FDF + "test_no_wave_below_the_release_needed",
    ),
    notes="Runs without a network. Lengths are in micrometres, times in seconds, concentrations in "
          "micromolar. Each site fires at most once. There is no randomness. The wave speed "
          "reported is measured over the last five firings.",
)

TRANSIENTS_SPECS = (FIRE_DIFFUSE_FIRE,)

#: PM-205 and PM-190, attempted and not implemented
BLOCKED_TRANSIENTS: dict[str, str] = {
    "PM-205": "Dragon-king coupled chaos: the registry's source (Cavalcante, Oria, Sornette, Ott, "
              "Gauthier, Phys. Rev. Lett. 111, 198701 (2013); read in full as arXiv:1301.0244 with "
              "its Supplementary Material) gives the equations of two coupled circuits in full "
              "(Eqs. 3-6) but one parameter value that cannot be right: the diode current "
              "I_r = 22.5 µA, to be divided by I_d = 0.25 mA. With that value (0.091) the "
              "solutions grow without bound (a single circuit passes |x| = 5e7 by time 240) and "
              "the fixed point at the origin has the exponents 0.042 ± 0.542i and -4.31, not the "
              "0.517 and -0.261 ± 0.970i the supplement prints. The printed exponents are "
              "reproduced to within 0.002 by any much smaller I_r (22.5e-6 taken as the scaled "
              "value: 0.516, -0.261 ± 0.970i), so they do not fix it. Three readings were simulated with the "
              "supplement's two parameter sets and c = 4.6 for 20000 time units: scaled I_r = "
              "22.5e-6, 9.1e-5 (22.5 nA) and 9.1e-8 (22.5 pA). All show bubbling with a power-law "
              "range of exponent about -2 (1.85, 1.92, 1.96 by maximum likelihood on 0.04-1.8) and "
              "a pile-up at the largest size, but the size of the system max |x_M| is 2.52, 2.09 "
              "and 4.18 and the largest events are 1.02, 0.86 and 1.64, against the paper's about "
              "4 and dragon-kings above 2.4 (peak near 2.7). No reading gives both numbers; "
              "choosing I_r by fit would be guessing. The paper refers to an earlier paper "
              "(Gauthier and Bienfang 1996) for the parameter values; it is a different paper and "
              "was not consulted. Nothing was implemented; see REGISTRY_ISSUES 13.B.2.",
    "PM-190": "Flow-transient cascade: the registry's source (Simonsen, Buzna, Peters, Bornholdt, "
              "Helbing, Phys. Rev. Lett. 100, 218701 (2008); read in full as arXiv:0704.1952) "
              "states the flow map c(t+1) = T c(t) + j and the failure rule, but leaves open what "
              "its results depend on: how the source strength of the captions (n_i/N) enters the "
              "equation's j, the size of the uniform part of c (given only as 'proportional to "
              "1/sqrt(N)') against which every load change is measured, what happens to the flow "
              "when a link is removed or the network splits, and when a cascade counts as over. "
              "The literal reading was tried on the Western US power grid (4941 nodes, 6594 links) "
              "with the settings of the caption of Fig. 3. With j_i = ±1e-8 N at the 200 source "
              "and sink nodes the map has no stationary state (c grows by 1.1e-5 of its level per "
              "step, for ever). With the inflow balanced (j_i = n_i / w_i) and a uniform level of "
              "1/sqrt(N), the largest overload of any link after one link removal was 0.69% in "
              "both the static and the dynamic model (214 removals; 86 more split the network and "
              "leave a part without a stationary state), so no cascade can start for a tolerance "
              "of 1% or more and G = 1, against the paper's G of about 0.75 (static, α = 0.03) and "
              "0.35 (dynamic, α = 0.2). The paper's central result does not appear, and the "
              "quantities it depends on would have to be chosen by fit. Nothing was implemented; "
              "see REGISTRY_ISSUES 13.B.3.",
}
