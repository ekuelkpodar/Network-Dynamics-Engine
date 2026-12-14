"""Specifications of two point-process models of engine E5, the epidemic-type
aftershock model (PM-098) and the log Gaussian Cox process (PM-293), and the
reason why the branching random walk (PM-085) is not implemented.  They are
added to :data:`unde.models.catalogue.SPECS` and
:data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import LogGaussianCoxRule, MarkedHawkesRule, ModelSpec, ParamSpec, SourceRef

_TE = "tests/verification/test_e5_etas_ogata.py::"
_TC = "tests/verification/test_e5_log_gaussian_cox.py::"

ETAS = ModelSpec(
    id="PM-098", name="ETAS (epidemic-type aftershock model)", engine="E5",
    summary="Earthquakes in time, each with a magnitude: some occur spontaneously at a constant "
            "rate, and every earthquake raises the rate of further ones, the more so the larger "
            "it is, by an amount that fades slowly with time.",
    rule=MarkedHawkesRule(background="mu", productivity="K", offset="c", exponent="p",
                          magnitude_effect="beta", magnitude_slope="b", reference="M_r"),
    params=(
        ParamSpec(name="mu", symbol="μ", source_symbol="μ", unit="shocks/day",
                  meaning="background rate: shocks per unit time that are not set off by earlier shocks",
                  lower=0.0, default=0.00536, default_origin="source",
                  default_reason="Table 3 ('Estimated Parameters of the Best Model'): μ = .00536 "
                                 "shocks/day, fitted to 483 shocks of magnitude 6 or more off Tohoku, "
                                 "1885-1980"),
        ParamSpec(name="K", symbol="K", source_symbol="K", unit="shocks/day",
                  meaning="productivity: size of the rise in the rate that a shock of the reference "
                          "magnitude causes (the rise just after the shock is K / c^p)",
                  lower=0.0, default=0.017284, default_origin="source",
                  default_reason="Table 3: K = .017284 shocks/day"),
        ParamSpec(name="c", symbol="c", source_symbol="c", unit="days",
                  meaning="time offset of the decay: the rise in the rate caused by a shock stays "
                          "near its first value for about this long and then falls as a power of time",
                  lower=0.0, default=0.01959, default_origin="source",
                  default_reason="Table 3: c = .01959 days"),
        ParamSpec(name="p", symbol="p", source_symbol="p",
                  meaning="exponent of the decay: the rise in the rate a time t after a shock is "
                          "proportional to 1 / (t + c)^p (modified Omori law)",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Table 3: p = 1.0 (the best model of Table 2 is the one with the "
                                 "restriction p = 1)"),
        ParamSpec(name="beta", symbol="β", source_symbol="β (Eq. 16)", unit="1/magnitude",
                  meaning="effect of magnitude: a shock of magnitude M raises the rate "
                          "exp(β (M - M_r)) times as much as a shock of the reference magnitude",
                  lower=0.0, default=1.61385, default_origin="source",
                  default_reason="Table 3: β = 1.61385"),
        ParamSpec(name="b", symbol="b", source_symbol="b (Eq. 3)",
                  meaning="slope of the magnitude-frequency law: the share of shocks with magnitude "
                          "above M is 10^(-b (M - M_r)), so magnitudes exceed M_r by 1 / (b ln 10) "
                          "on average",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source prints no value for its data. Sec. 2.1 after Eq. 3 says "
                                 "the constant b 'commonly takes a value near unity', and the counts "
                                 "of Sec. 4 (47 of the 483 shocks with M >= 7.0, 19 with M >= 7.4) "
                                 "are the shares 10^(-1.01) and 10^(-1.00 x 1.4), so 1 is used. The "
                                 "source's own simulations (Fig. 16) reuse the magnitudes of the "
                                 "catalogue of its Table 1 instead of drawing them"),
        ParamSpec(name="M_r", symbol="M_r", source_symbol="M_r",
                  meaning="reference magnitude, also the smallest magnitude of a shock (the cut-off "
                          "of the catalogue)",
                  default=6.0, default_origin="source",
                  default_reason="Table 3: 'the reference magnitude was taken to be M_r = 6.0'; the "
                                 "data are the shocks with M >= 6.0 (Sec. 3.1)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1080/01621459.1988.10478560",
        implemented_from="Ogata, 'Statistical models for earthquake occurrences and residual "
                         "analysis for point processes', Journal of the American Statistical "
                         "Association 83(401), 9-27 (1988); the published article, read as the scan "
                         "kept on a server of the author's institute, the Institute of Statistical "
                         "Mathematics, Tokyo (bemlar.ism.ac.jp/zhuang/Refs/Refs/ogata1988.pdf, 20 "
                         "pages, a JSTOR copy; page images without a text layer)",
        url="http://bemlar.ism.ac.jp/zhuang/Refs/Refs/ogata1988.pdf", read="full",
        locations="Sec. 2.1 (modified Omori formula Eq. 1, magnitude-frequency law Eqs. 2-3); "
                  "Sec. 2.3 (epidemic-type model: conditional intensity Eqs. 10 and 12, response "
                  "function Eq. 14, magnitude factor Eq. 16); Sec. 2.4 (the unified form Eq. 17); "
                  "Sec. 3.2 (log-likelihood Eq. 23, Tables 2 and 3); Sec. 3.3 (residual analysis: "
                  "the transformed times of Eq. 25 form a Poisson process of rate 1, Eq. 26); "
                  "Sec. 4 (independence of magnitudes and past, simulation with the magnitudes of "
                  "the data); Sec. 5 (the three assumptions (a)-(c) of the model)",
        notes="The publisher's page answered a plain request with an automated-access check; the "
              "copy read is the journal's own pages. All 19 pages of the article were read as "
              "page images. Implemented: the epidemic-type model of Eq. 17 with the modified Omori "
              "response of Eq. 14, which the source selects as its best model, with magnitudes "
              "drawn independently from the exponential law of Eqs. 2-3 (the source assumes "
              "independence of magnitudes and occurrence times for its likelihood, Eq. 22, and "
              "argues in Sec. 4 that it does not hold exactly for the data). Not implemented: the "
              "restricted trigger models of Eq. 21 and the response functions of Eqs. 13 and 15, "
              "which the source rejects, and the estimation and residual analysis themselves. The "
              "registry describes a spatiotemporal model with a spatial kernel; the cited paper "
              "has occurrence times and magnitudes only, and that is what is implemented "
              "(REGISTRY_ISSUES 23.D.1). The registry writes α for the magnitude effect; the "
              "source writes β, and uses the same letter for the magnitude-frequency law in Eq. 2. "
              "The simulation is by thinning with the conditional intensity, the method of the "
              "paper the source cites for it (Ogata 1981), written here from its principle; that "
              "paper was not read.",
    ),
    analytic=("etas_intensity", "etas_compensator", "omori_integral", "etas_mean_productivity",
              "etas_branching_ratio", "etas_expected_events"),
    verification=(
        _TE + "test_defaults_are_the_estimates_of_table_3",
        _TE + "test_intensity_and_its_integral",
        _TE + "test_reported_intensity_is_that_of_eq_17",
        _TE + "test_transformed_times_form_a_poisson_process_of_rate_one",
        _TE + "test_expected_number_of_shocks",
        _TE + "test_renewal_equation_against_closed_forms",
        _TE + "test_magnitudes_follow_the_frequency_law",
        _TE + "test_larger_shocks_have_more_aftershocks",
        _TE + "test_limits_end_a_run",
    ),
    notes="Time is continuous and in the unit of the rates (days with the defaults). The process "
          "never stops by itself: a run needs a time limit (max_time); the source's data span "
          "35,064 days. It starts with no shocks at time 0. One step is one candidate shock, "
          "which is accepted or not, so the number of steps exceeds the number of shocks. With "
          "p <= 1 the expected number of aftershocks of a shock grows without bound as the run "
          "gets longer. Magnitudes have no upper bound, so a long run has shocks larger than any "
          "in the source's catalogue (largest 8.2), and these set off very many aftershocks: with "
          "the defaults the number of shocks in 35,064 days varies widely between runs "
          "(REGISTRY_ISSUES 23.D.2). A run ends with 'size-limit' at 50,000 shocks. The record of a run lists "
          "every shock: time, magnitude and the shock that set it off (-1 for a background shock).",
)

LOG_GAUSSIAN_COX = ModelSpec(
    id="PM-293", name="Log-Gaussian Cox process", engine="E5",
    summary="A pattern of points scattered at random with a density that itself varies at random "
            "from place to place: the logarithm of the density is a smooth Gaussian random "
            "surface, so the points gather in clusters where the surface is high.",
    rule=LogGaussianCoxRule(mean="mu", variance="sigma2", scale="beta", correlation="correlation",
                            grid="grid"),
    params=(
        ParamSpec(name="mu", symbol="μ", source_symbol="μ",
                  meaning="mean of the Gaussian field, the logarithm of the intensity",
                  default=4.0, default_origin="source",
                  default_reason="Sec. 8, the simulation study at the end: 'exponential correlation "
                                 "function and parameters μ = 4, σ² = 2, β = .1', which gives the "
                                 "intensity ρ = 148.41"),
        ParamSpec(name="sigma2", symbol="σ²", source_symbol="σ²",
                  meaning="variance of the Gaussian field; 0 gives points scattered with a uniform "
                          "density (a homogeneous Poisson process)",
                  lower=0.0, default=2.0, default_origin="source",
                  default_reason="Sec. 8, simulation study: σ² = 2"),
        ParamSpec(name="beta", symbol="β", source_symbol="β",
                  meaning="scale of the correlation function: the distance over which the field "
                          "stays alike, in units of the side of the square",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="Sec. 8, simulation study: β = .1"),
        ParamSpec(name="correlation", symbol="r", source_symbol="r(·)", kind="choice",
                  choices=("exponential", "gaussian", "stable", "hyperbolic", "spherical"),
                  meaning="correlation of the field at two places a distance a apart (Table 1): "
                          "exponential exp(-a/β), gaussian exp(-(a/β)²), stable exp(-√(a/β)), "
                          "hyperbolic 1/(1 + a/β), spherical 1 - 3a/(2β) + (a/β)³/2 up to a = β",
                  default="exponential", default_origin="source",
                  default_reason="Sec. 8, simulation study: 'exponential correlation function'; it "
                                 "is also the one fitted to the pine data of Example 1"),
        ParamSpec(name="grid", symbol="M", source_symbol="M",
                  meaning="number of cells per side of the grid on which the field is drawn; the "
                          "intensity is constant in a cell",
                  lower=2.0, upper=257.0, default=65.0, default_origin="source",
                  default_reason="Sec. 6: 'For the simulations presented in this paper we found it "
                                 "sufficient to use either 65 x 65 or 129 x 129 grids'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1467-9469.00115",
        implemented_from="Moller, Syversveen, Waagepetersen, 'Log Gaussian Cox processes', "
                         "Scandinavian Journal of Statistics 25(3), 451-482 (1998); read as the "
                         "authors' manuscript of the same paper on the third author's university "
                         "page (people.math.aau.dk/~rw/Papers/cox.paper.ps, PostScript dated 21 "
                         "September 1997, 50 pages with the figures)",
        url="https://people.math.aau.dk/~rw/Papers/cox.paper.ps", read="sections",
        locations="Sec. 2 (the model: Eq. 1, parameters μ, σ², β, mean and variance of the number "
                  "of points in the unit square); Table 1 (correlation functions); Sec. 3 (Theorem "
                  "1: product densities Eq. 2, intensity Eq. 3, pair correlation Eq. 4); Sec. 6 "
                  "(simulation on a grid, Sec. 6.1 the discrete Fourier transform on the extended "
                  "grid, Eq. 15); Figs. 2 and 3 (captions: the scales β used); Sec. 7 (estimates "
                  "for Example 1); Sec. 8 (simulation study: μ = 4, σ² = 2, β = .1)",
        notes="The publisher's page answered a plain request with an automated-access check; the "
              "authors' manuscript is the same paper (same title, authors, sections and "
              "examples), and its differences from the journal text are unknown. Read in full: "
              "Sections 1 to 7, Tables 1 and 2 and the figure captions; of Sec. 8 (Bayesian "
              "prediction of the intensity surface) only the last part with the simulation study. "
              "Implemented: the univariate process on the unit square, simulated as in Sec. 6 "
              "with the field drawn by the method of Sec. 6.1. Not implemented: the multivariate "
              "process of Sec. 5, simulation conditional on the number of points (Sec. 6.2; "
              "Figs. 2 and 3 use it), parameter estimation (Sec. 7) and prediction (Sec. 8). Of "
              "the seven correlation functions of Table 1, five can be chosen: the 'cardinal "
              "sine' gives a covariance matrix with negative eigenvalues on the extended grid at "
              "every extension tried, so the method of Sec. 6.1 does not apply to it (the source "
              "names the turning bands method as its alternative without describing it), and the "
              "formula of the 'Bessel' function is not legible in the copy read (REGISTRY_ISSUES "
              "23.D.3). The registry claims a static network as substrate with low confidence; "
              "the source has no network and none is used.",
    ),
    analytic=("lgcp_intensity", "lgcp_pair_correlation", "lgcp_correlation", "lgcp_count_variance",
              "lgcp_grid_count_variance"),
    verification=(
        _TC + "test_published_intensity_of_the_simulation_study",
        _TC + "test_correlation_functions_of_table_1",
        _TC + "test_scales_of_fig_3_equalise_the_variance_of_the_number_of_points",
        _TC + "test_grid_version_of_the_variance_tends_to_the_formula_of_sec_2",
        _TC + "test_extended_grid_reproduces_the_correlations_exactly",
        _TC + "test_mean_and_variance_of_the_number_of_points",
        _TC + "test_pair_correlation_between_cells",
        _TC + "test_points_are_uniform_within_a_cell_and_follow_the_surface",
        _TC + "test_zero_variance_is_a_homogeneous_poisson_process",
        _TC + "test_limits_of_the_method",
    ),
    notes="The pattern has no time. A run sweeps the unit square from left to right, one column of "
          "grid cells per step, and ends when the right edge is reached; 'Position' is the "
          "position of the sweep. No time limit is needed; a max_time below 1 stops the sweep at "
          "that position. Within a grid cell the intensity is constant, as in the source's "
          "simulations. The record of a run lists the place of every point. A run ends with "
          "'size-limit', without points, if the field drawn would give more than 2,000,000 points "
          "on average (large σ²).",
)

POINTS2_SPECS = (ETAS, LOG_GAUSSIAN_COX)

BLOCKED_POINTS2: dict[str, str] = {
    "PM-085": "Branching random walk: the registry's source (Biggins, 'Martingale convergence in "
              "the branching random walk', Journal of Applied Probability 14(1), 25-37 (1977), "
              "doi:10.2307/3213258) could not be read. The publisher's page (Cambridge) shows the "
              "abstract and offers the article against a login or purchase, JSTOR answers with an "
              "automated-access check, and "
              "three indexes of open copies (OpenAlex, Unpaywall, Semantic Scholar) list none; no "
              "copy on a page of the author was found. Later papers that restate its theorem "
              "(Lyons 1997, Kyprianou 2000) are different papers and are not approved substitutes "
              "(REGISTRY_ISSUES 23.D.5).",
}
