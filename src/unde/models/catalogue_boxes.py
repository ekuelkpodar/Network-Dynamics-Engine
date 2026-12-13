"""Specs of two small deterministic models of the atmosphere and the ocean, both
run by engine E4 without a network: the Lorenz-96 model (PM-275) and Stommel's
two-box model (PM-292); and the reason why a third model of the same work
package, multicommodity dynamic flow (PM-037), is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, SourceRef

_L = "tests/verification/test_e4_lorenz96.py::"
_S = "tests/verification/test_e4_stommel.py::"
_CASE = ("text above Fig. 7 and Table I: 'In the case R = 2, δ = 1/6, λ = 1/5 there are three "
         "intersections'")

LORENZ96 = ModelSpec(
    id="PM-275", name="Lorenz-96", engine="E4",
    summary="Some weather quantity is followed at equally spaced sites around a circle of "
            "latitude. At every site it is carried along by its neighbours, decays, and is pushed "
            "by a constant forcing. With weak forcing the values settle into a regular wave that "
            "travels westward; with strong forcing they change irregularly for ever, and two "
            "starts that differ by a tiny amount soon have nothing in common: the model is a "
            "standard small example of chaos and of the limit it puts on forecasts.",
    rule=OdeRule(system="lorenz96", variables=("X",)),
    params=(
        ParamSpec(name="sites", symbol="J", meaning="number of sites around the circle, one "
                  "variable each; a whole number, at least 4", unit="sites", lower=4.0,
                  default=40.0, default_origin="source",
                  default_reason="Sec. 2: 'in most of our experiments we have let J = 40'"),
        ParamSpec(name="forcing", symbol="F", meaning="constant forcing, the same at every site. "
                  "The state with X = F everywhere is steady; it is unstable above about 0.89, "
                  "and on 40 sites the motion is chaotic above about 4",
                  default=8.0, default_origin="source",
                  default_reason="Sec. 3: Figs. 1 to 4 and the quoted statistics are 'produced "
                                 "with the strongly supercritical value F = 8.0'"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("random", "steady-perturbed"),
                  meaning="the start when no initial values are given. 'random': every variable "
                          "drawn independently from a Gaussian distribution with mean F/4 and "
                          "standard deviation F/2. 'steady-perturbed': X = F at every site, "
                          "except that the variable of site J/2 is multiplied by 1.001",
                  default="random", default_origin="source",
                  default_reason="Sec. 4: 'we first choose the J values X_j randomly from an "
                                 "approximately Gaussian distribution with mean F/4 and standard "
                                 "deviation F/2'; the other choice is the start of Fig. 1"),
        ParamSpec(name="twin_offset", symbol="", meaning="amount added to the variable of site 10 "
                  "at the start to make a second solution, the twin, that is integrated "
                  "alongside; the distance between the two is reported. 0: no twin",
                  default=0.0001, default_origin="source",
                  default_reason="caption of Fig. 4: a second time series 'produced by adding "
                                 "0.0001 units to the single variable X10'. The source adds it to "
                                 "a solution that has already run for three years; here it is "
                                 "added at the start of the run"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1175/1520-0469(1998)055<0399:osfswo>2.0.co;2",
        implemented_from="Lorenz, Emanuel, 'Optimal sites for supplementary weather observations: "
                         "simulation with a small model', Journal of the Atmospheric Sciences "
                         "55(3), 399-414 (1998); the journal's pages as kept on the second "
                         "author's file server at MIT",
        url="https://texmex.mit.edu/ftp/ftp/pub/emanuel/PAPERS/lorenz98.pdf", read="full",
        locations="Sec. 2: Eq. (1) with the cyclic indices, the three properties of its terms, "
                  "the time unit, Eqs. (2)-(3) and the bounds on mean and standard deviation, "
                  "Eqs. (4)-(6), the critical forcing 8/9 and 0.894, phase and group velocity; "
                  "Sec. 3: the integration scheme and step, the regimes below and above F = 4, "
                  "mean 2.3 and standard deviation 3.6, the doubling time, the number of positive "
                  "Lyapunov exponents and the dimension for F = 8 and F = 10, Figs. 1-4 with "
                  "captions; Sec. 4: the random start; Sec. 6: Eq. (7)",
        notes="Read in full: all 16 journal pages (text, figures, tables, references). The model "
              "is Eq. (1), integrated with an adaptive Runge-Kutta method of order 8 to tight "
              "tolerances; the source uses fourth-order Runge-Kutta with a step of 0.05. The "
              "source has no network: its sites form a closed chain, and the equation of a site "
              "treats its eastern and its two western neighbours differently, which an arbitrary "
              "undirected network cannot express. The registry claims a static network (with "
              "medium confidence); the model is implemented as the source defines it, without "
              "one. The source says the model was 'used previously in another context (Lorenz "
              "1996)'; that report is where the usual name comes from and was not read. "
              "Sections 4 to 7, the experiment on where to place one extra weather observation "
              "(observations with errors, analyses, forecasts with a weakened forcing, the "
              "targeting strategies), are not implemented: they are an experiment run on top of "
              "the model. Chosen here, not in the source: the twin starts at the beginning of the "
              "run (the source adds its 0.0001 to a solution already on the attractor) and its "
              "distance is the root-mean-square difference over the sites; the doubling time "
              "reported for a run is a straight-line fit to the logarithm of that distance while "
              "it is below 1; long-term averages are taken over the second half of the run. "
              "Measured, F = 8 on 40 sites: mean 2.340 and standard deviation 3.640 over six runs "
              "(source: 2.3 and 3.6); largest Lyapunov exponent 1.686 (three starts, 1000 time "
              "units each, with the source's scheme), a doubling time of 0.411 units or 2.06 "
              "days (source: 0.42 units, 2.1 days); 13 positive exponents (source: 13); "
              "Kaplan-Yorke dimension 27.05 (source: 'about 27.1'); the twin's distance doubles "
              "every 0.43 units on average over 24 runs and levels off at 5.16 (source: 5.1). "
              "F = 10: doubling time 1.50 to 1.54 days (source: 1.5), 14 positive exponents of "
              "which the 14th is only 0.02 (source: 14), dimension 29.42 (source: 'about "
              "29.4'). The steady state loses stability between F = 0.89 and 0.90 (source: "
              "0.894 by Eq. 6, 0.895 numerically). Not reproduced in full: the source says that "
              "for F below 4 'the perturbations ultimately develop into a perfect wavenumber 8, "
              "progressing westward'. From the start of Fig. 1 this happens here at F = 1, 1.5, "
              "2, 2.5, 3 and 3.5. At F = 3.2 the wave that remains has 7 crests (97 per cent of "
              "the variance, unchanged at time 3000), and at F = 3.7, 3.9 and 3.99 a mixture "
              "that keeps changing, with 7 crests the largest part (70 to 80 per cent); the "
              "source's own scheme and step give the same. From a random start at F = 3 the "
              "wave has 7 crests. The largest Lyapunov exponent is zero within 0.002 at F = 3.5, "
              "3.7, 3.9 and 4.1, 0.09 at F = 4.5 and 0.46 at F = 5 (600 time units each), so "
              "chaos sets in between 4.1 and 4.5 here, where the source says 'when F exceeds "
              "4.0'. One misprint: the caption of Fig. 1 writes 'N = 40' for the number of "
              "variables, which the text calls J (N is the number of time steps).",
    ),
    analytic=("lorenz96_critical_forcing", "lorenz96_growth_rate", "lorenz96_unstable_wavenumbers",
              "lorenz96_wave_velocities", "lorenz96_lyapunov_exponents",
              "lorenz96_kaplan_yorke_dimension"),
    verification=(
        _L + "test_right_hand_side_is_equation_1_on_five_sites",
        _L + "test_quadratic_terms_conserve_the_energy",
        _L + "test_steady_state_stays_and_a_small_wave_follows_equation_6",
        _L + "test_critical_forcing_and_velocities_of_section_2",
        _L + "test_below_4_a_regular_wave_with_8_crests_travels_westward[1.5]",
        _L + "test_below_4_a_regular_wave_with_8_crests_travels_westward[3.0]",
        _L + "test_long_term_mean_and_spread_for_forcing_8",
        _L + "test_small_errors_double_in_about_two_days_and_saturate",
        _L + "test_lyapunov_exponents_published_in_section_3[8.0-2.1-13-27.1]",
        _L + "test_lyapunov_exponents_published_in_section_3[10.0-1.5-14-29.4]",
        _L + "test_kaplan_yorke_formula_on_a_spectrum_done_by_hand",
    ),
    notes="Needs an end time. One time unit is 5 days in the source's reading (the decay time "
          "of the dissipation). The equations are deterministic: realisations differ only in "
          "the random start. Explicit initial values are one number per site. The values of "
          "all sites at the end, and those of the twin, are stored with a single run. At most "
          "100 000 sites.",
)

STOMMEL = ModelSpec(
    id="PM-292", name="Stommel two-box model", engine="E4",
    summary="Two stirred vessels of sea water, one kept warm and salty by its surroundings, the "
            "other cold and fresh, are joined by a pipe at the bottom and an overflow at the top. "
            "Water flows through the pipe from the denser vessel to the lighter one. Warmth makes "
            "water lighter and salt makes it heavier, and heat passes through the walls faster "
            "than salt. The same vessels can therefore settle in two different ways: a fast flow "
            "driven by the temperature difference, or a slow flow in the opposite direction "
            "driven by the salinity difference. A push can move the system from one to the other "
            "for good. It is the earliest model of a tipping point of the ocean circulation.",
    rule=OdeRule(system="stommel", variables=("salinity", "temperature")),
    params=(
        ParamSpec(name="density_ratio", symbol="R", source_symbol="R = βS/αT",
                  meaning="effect of the salinity difference on density divided by the effect of "
                          "the temperature difference, both taken at the values the surroundings "
                          "impose. Above 1 salt wins when both are fully imposed", lower=0.0,
                  default=2.0, default_origin="source", default_reason=_CASE),
        ParamSpec(name="transfer_ratio", symbol="δ", source_symbol="δ = d/c",
                  meaning="rate at which salt passes through the walls divided by the rate at "
                          "which heat does. Two stable flows need R δ < 1 when R > 1",
                  lower=0.0, default=1.0 / 6.0, default_origin="source", default_reason=_CASE),
        ParamSpec(name="resistance", symbol="λ", source_symbol="λ = c k / (4 ρ0 α T)",
                  meaning="resistance of the pipe in dimensionless form: the flow is the density "
                          "difference divided by λ. Positive", lower=0.0, default=0.2,
                  default_origin="source", default_reason=_CASE),
        ParamSpec(name="start", symbol="", kind="choice", choices=("given", "random"),
                  meaning="the start when no initial values are given. 'given': the two "
                          "parameters below, the same in every realisation. 'random': salinity "
                          "and temperature each drawn uniformly between 0 and 1, afresh in every "
                          "realisation; an ensemble then shows how much of that square leads to "
                          "each of the two flows",
                  default="given", default_origin="chosen",
                  default_reason="the source sketches paths from many starts (Fig. 7) and names "
                                 "none; a fixed start makes the default run repeatable"),
        ParamSpec(name="salinity_start", symbol="x(0)", meaning="dimensionless salinity x of "
                  "vessel 1 at the start (1 is the salinity of its surroundings)", default=0.0,
                  default_origin="chosen",
                  default_reason="the source names no start for the two vessels; x = y = 0 is the "
                                 "start of its single-vessel experiment ('the special case "
                                 "x0 = y0 = 0', Fig. 2): both vessels alike"),
        ParamSpec(name="temperature_start", symbol="y(0)", meaning="dimensionless temperature y "
                  "of vessel 1 at the start (1 is the temperature of its surroundings)",
                  default=0.0, default_origin="chosen",
                  default_reason="as for salinity_start: the start x0 = y0 = 0 of the source's "
                                 "Fig. 2"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/j.2153-3490.1961.tb00079.x",
        implemented_from="Stommel, 'Thermohaline convection with two stable regimes of flow', "
                         "Tellus 13(2), 224-230 (1961); the journal's pages from the journal's "
                         "open archive",
        url="https://tellusjournal.org/articles/10.3402/tellusa.v13i2.9491", read="full",
        locations="the single vessel: the transfer laws, the dimensionless variables, the "
                  "solutions and the equation of state with R; the two vessels (Fig. 5): the law "
                  "k q = ρ1 − ρ2, the symmetric form, the definitions of f and λ, the two "
                  "equations with |f| and λ f = −y + R x, the steady values of x and y, the "
                  "function φ(f; R, δ) and Fig. 6, the three roots and Fig. 7, the condition "
                  "R δ < 1, Fig. 8; Appendix and Table I: the linearised coefficients, the "
                  "numerical values and the kinds of the steady states",
        notes="Read in full: all seven journal pages, appendix and Table I included (the "
              "equations from the page images, because the text layer of the scan garbles "
              "them). The model is the pair of equations of the two-vessel experiment with the "
              "flow eliminated, integrated with an adaptive Runge-Kutta method of order 8. The "
              "source has no network: two vessels, of which one is followed. The registry's key "
              "parameters 'freshwater forcing, relaxation times' are not the source's: it has "
              "no freshwater flux (salinity is restored through the walls just as temperature "
              "is), and its parameters are R, δ (the ratio of the two relaxation rates) and "
              "λ. Chosen here, not in the source: the default start x = y = 0, and the choice "
              "of a random start in the unit square. Exact steady states for R = 2, δ = 1/6, "
              "λ = 1/5: f = −1.068, −0.307, +0.219 with (x, y) = (0.135, 0.484), (0.352, "
              "0.765), (0.432, 0.820); the source reads −1.1, −0.30, +0.23 and (0.13, 0.48), "
              "(0.36, 0.77), (0.42, 0.81) off its Fig. 6 and calls them approximate. Their kinds "
              "agree with Table I: stable node, saddle, stable spiral. For R = 2, δ = 1, "
              "λ = 1/5 the single state is f = (√21 − 1)/2 = 1.791, x = y = 0.358; Table I "
              "prints f = 1.76 and 0.36. Misprint in Table I, last column: 'ad − bc' is printed "
              "as −.08, but with the table's own ad = −6.48 and bc = 6.40 it is −12.88 (−.08 is "
              "their sum); the conclusion, a node, is unaffected. Not reproduced as stated: 'if "
              "λ were to become slightly greater than 1/4 the two intersections a and b would "
              "vanish'. They vanish above λ = 0.334 (computed here from the source's own "
              "construction; at λ = 0.26 and 0.30 all three steady states still exist). The "
              "jump to the salinity-driven flow when λ passes that value, and its persistence "
              "when λ is restored, are reproduced. With random starts in the unit square 28 per "
              "cent (2000 starts, standard error 1) end in the salinity-driven flow; the default "
              "start ends in the temperature-driven one.",
    ),
    analytic=("stommel_equilibria", "stommel_equilibrium_type", "stommel_resistance_limit"),
    verification=(
        _S + "test_right_hand_side_is_the_two_vessel_equations_by_hand",
        _S + "test_without_exchange_each_vessel_relaxes_as_the_single_vessel",
        _S + "test_three_steady_states_of_figure_6_and_table_1",
        _S + "test_kinds_of_the_steady_states_as_in_table_1",
        _S + "test_approach_to_the_spiral_point_turns_at_the_linearised_frequency",
        _S + "test_single_steady_state_of_figure_8_in_closed_form",
        _S + "test_condition_for_three_steady_states",
        _S + "test_a_larger_resistance_tips_the_flow_and_it_does_not_come_back",
        _S + "test_random_starts_reach_one_of_the_two_stable_states",
    ),
    notes="Needs an end time; time is counted in units of the time heat needs to pass through "
          "the walls (τ = c t), and with the default values the vessels have settled by about "
          "τ = 20. Deterministic: with start = 'given' every realisation is the same. Explicit "
          "initial values are the salinity x, then the temperature y. Only vessel 1 is "
          "followed; vessel 2 has the opposite values.",
)

BOXES_SPECS = (LORENZ96, STOMMEL)

#: PM-037, source not obtained
BLOCKED_BOXES: dict[str, str] = {
    "PM-037": "Multicommodity dynamic flow: the registry's source (Hall, Hippler, Skutella, "
              "'Multicommodity flows over time: Efficient algorithms and complexity', Theoretical "
              "Computer Science 379(3), 387-404 (2007)) could not be read. The DOI leads to the "
              "publisher's site, which answered plain requests for the article page and for its "
              "PDF with 'forbidden' (HTTP 403), although the registry's access list calls the "
              "paper free to read there. Two web searches found no copy kept by the authors or "
              "their institutions: only the publisher's pages for this article and for the "
              "earlier conference version (ICALP 2003), which is a different text and was not "
              "obtained either. A further attempt to ask an open repository index and a "
              "university report list was refused by the permission system of the build "
              "session, and was not repeated by other means. Nothing was implemented and no "
              "other text was used; see REGISTRY_ISSUES 17.D.3.",
}
