"""Specifications of three models run by engine E5 without a network: the
renewal-equation epidemic (PM-164), the SEISMIC reshare model (PM-144) and
the long-term citation model (PM-196).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import AgeingAttachmentRule, DelayedOffspringRule, ModelSpec, ParamSpec, SourceRef

_TR = "tests/verification/test_e5_renewal_epidemic.py::"
_TS = "tests/verification/test_e5_seismic.py::"
_TC = "tests/verification/test_e5_citation_impact.py::"

RENEWAL_EPIDEMIC = ModelSpec(
    id="PM-164", name="Renewal-equation epidemic", engine="E5",
    summary="Every infected person infects others at a rate that depends on the time since their "
            "own infection; the number of new infections follows from all the earlier ones.",
    rule=DelayedOffspringRule(rate="R", kernel="gamma", kernel_a="generation_mean",
                              kernel_b="generation_sd", seeds="seeds", change_time="change_time",
                              change_factor="change_factor"),
    params=(
        ParamSpec(name="R", symbol="R", source_symbol="R(t)",
                  meaning="reproduction number: mean number of people one infected person infects "
                          "while conditions stay as they are",
                  lower=0.0, default=1.74, default_origin="source",
                  default_reason="Results, 'Application to influenza transmission': for the growth "
                                 "rate r = 0.20 per day of the 1918 pandemic 'the estimated individual "
                                 "reproduction number is R = 1.74'"),
        ParamSpec(name="generation_mean", symbol="Tg", source_symbol="T_g", unit="days",
                  meaning="mean of the generation-time distribution w (time from a person's "
                          "infection to the infections that person causes)",
                  lower=0.0, default=2.85, default_origin="source",
                  default_reason="Results, 'Application to influenza transmission': 'a Gamma "
                                 "distribution with mean Tg = 2.85 days and standard deviation 0.93 days'"),
        ParamSpec(name="generation_sd", symbol="sd", source_symbol="standard deviation of w", unit="days",
                  meaning="standard deviation of the generation-time distribution (a gamma distribution)",
                  lower=0.0, default=0.93, default_origin="source",
                  default_reason="Results, 'Application to influenza transmission': 'a Gamma "
                                 "distribution with mean Tg = 2.85 days and standard deviation 0.93 days'"),
        ParamSpec(name="seeds", symbol="I₀", source_symbol="",
                  meaning="number of people infected at time 0",
                  lower=1.0, default=1.0, default_origin="chosen",
                  default_reason="the source's renewal equation has no starting condition; one index "
                                 "case is the smallest start"),
        ParamSpec(name="change_factor", symbol="f", source_symbol="",
                  meaning="factor by which the reproduction number is multiplied from the change "
                          "time on (1: no change; below 1: transmission is reduced)",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source discusses a transmission rate 'abruptly reduced at a time "
                                 "t = t_I' without numbers; 1 leaves the reproduction number constant"),
        ParamSpec(name="change_time", symbol="t_I", source_symbol="t_I", unit="days",
                  meaning="time from which the reproduction number is R times the factor",
                  lower=0.0, default=30.0, default_origin="chosen",
                  default_reason="the source gives no value; it has no effect while the factor is 1"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0000758",
        implemented_from="Fraser, 'Estimating individual and household reproduction numbers in an "
                         "emerging epidemic', PLoS ONE 2(8), e758 (2007); the published open-access "
                         "article (printable PDF and article XML from the publisher)",
        url="https://doi.org/10.1371/journal.pone.0000758", read="full",
        locations="Methods, 'Estimating reproduction numbers using a Kermack-McKendrick transmission "
                  "model': the Poisson infection process ('the probability that, between time t and "
                  "t+δ, someone infected a time τ ago successfully infects someone else is β(t, τ)δ'), "
                  "the renewal equation Eq. (1), the decomposition β(t, τ) = R(t) w(τ) Eq. (6), the "
                  "case reproduction number Eqs. (2), (8), the estimators Eqs. (7), (9), (10), and "
                  "R(r) = 1 / ∫ w(s) exp(-r s) ds Eq. (12); Results: gamma generation time for "
                  "influenza and R = 1.74 at r = 0.20 per day",
        notes="The whole article was read; Appendix S1 (the household simulations) was not fetched. "
              "Implemented: the source's first model, the time-since-infection (Kermack-McKendrick) "
              "process in the infinite-population limit, with β(t, τ) = R(t) w(τ), w a gamma density and "
              "R(t) constant or with one step change. Not implemented: the second half of the article, "
              "the household model (Eqs. 13-39) and its reproduction number R*. The registry files the "
              "model as discrete in time; the source's model is in continuous time and only its "
              "estimators (Eqs. 9-11) are written for incidence counted per interval, so the events "
              "here have continuous times (REGISTRY_ISSUES 14.C.1). The source defines no network and "
              "none is used. Depletion of susceptibles is not described, as in the source ('working in "
              "the infinite population limit').",
    ),
    analytic=("renewal_reproduction_number", "renewal_growth_rate", "renewal_case_reproduction_number",
              "instantaneous_reproduction_numbers", "case_reproduction_numbers"),
    verification=(
        _TR + "test_published_reproduction_number_for_the_1918_growth_rate",
        _TR + "test_mean_cumulative_incidence_solves_the_renewal_equation",
        _TR + "test_growth_rate_of_simulated_incidence_matches_eq_12",
        _TR + "test_outbreak_sizes_below_threshold_follow_the_exact_distribution",
        _TR + "test_case_reproduction_number_across_a_step_change",
        _TR + "test_estimators_of_eqs_9_and_10_on_exponential_incidence",
        _TR + "test_eq_9_recovers_the_step_change_from_simulated_incidence",
        _TR + "test_stops_and_limits",
    ),
    notes="The unit of time is the day with the default generation time. One step is one infection. "
          "With R below 1 an outbreak ends by itself. With R at or above 1 it can grow without end: "
          "the run then stops at the time limit if one is set, and otherwise after 100,000 infections "
          "(or the step limit given). The series 'waiting' counts infections already caused but not "
          "yet happened.",
)

SEISMIC = ModelSpec(
    id="PM-144", name="SEISMIC", engine="E5",
    summary="Every share of a post shows it to the sharer's followers, each of whom may reshare it "
            "after a reaction time; from the first shares the model estimates how infectious the "
            "post is and how many reshares it will end with.",
    rule=DelayedOffspringRule(rate="p", kernel="plateau-power", kernel_a="s0", kernel_b="theta",
                              first_weight="n_first", weight="n_mean", forecast_at="observe_at",
                              forecast_alpha="alpha", forecast_gamma="gamma"),
    params=(
        ParamSpec(name="p", symbol="p", source_symbol="p_t",
                  meaning="infectiousness: probability that a follower who sees the post reshares it "
                          "(held constant during a run)",
                  lower=0.0, default=0.005, default_origin="chosen",
                  default_reason="the source estimates p_t from data and prints no value. With the "
                                 "other defaults, 0.005 is half the critical value 1 / n* and gives 200 "
                                 "reshares on average, the scale of the source's training set (mean "
                                 "209.8, Sec. 5.1); not a published parameter"),
        ParamSpec(name="n_first", symbol="n₀", source_symbol="n_0",
                  meaning="number of followers of the original poster",
                  lower=0.0, default=20000.0, default_origin="chosen",
                  default_reason="the source prints no follower counts; it notes that the posters of "
                                 "its 15 reference tweets 'have an overwhelming number of followers' "
                                 "(Sec. 5.2). 20,000 gives 100 direct reshares on average with the "
                                 "default p"),
        ParamSpec(name="n_mean", symbol="n*", source_symbol="n_*",
                  meaning="number of followers of every resharer (the source's mean degree; here all "
                          "resharers have exactly this many)",
                  lower=0.0, default=100.0, default_origin="chosen",
                  default_reason="the source estimates n* from its data and does not print it (only "
                                 "γ n* = 20 with γ < 1, Sec. 5.2); 100 is an assumption"),
        ParamSpec(name="s0", symbol="s₀", source_symbol="s_0", unit="seconds",
                  meaning="length of the flat start of the reaction-time density (memory kernel)",
                  lower=0.0, default=300.0, default_origin="source",
                  default_reason="Sec. 5.2: 'setting the constant period s0 to 5 minutes'"),
        ParamSpec(name="theta", symbol="θ", source_symbol="θ",
                  meaning="the reaction-time density falls as (s / s0)^-(1 + θ) beyond s0",
                  lower=0.0, default=0.242, default_origin="source",
                  default_reason="Sec. 5.2: 'we estimate power law decay parameter θ = 0.242'"),
        ParamSpec(name="observe_at", symbol="t", source_symbol="t", unit="seconds",
                  meaning="time after the original post at which the infectiousness is estimated and "
                          "the final number of reshares predicted, from the reshares up to then",
                  lower=0.0, default=3600.0, default_origin="chosen",
                  default_reason="one hour, the observation time of the source's validation (Sec. "
                                 "5.4.1) and headline result; any time can be chosen"),
        ParamSpec(name="alpha", symbol="α", source_symbol="α_t",
                  meaning="correction factor on the predicted further reshares (Eq. 8)",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="1 gives the unbiased predictor of Proposition 4.1 (Eq. 7), which is "
                                 "exact for the simulated process. The source's values (Table 2: 0.562 "
                                 "at 60 minutes) are fitted to Twitter data to shrink the prediction"),
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ_t",
                  meaning="correction factor on the mean degree in the predictor (Eq. 8)",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="1 gives the unbiased predictor of Proposition 4.1 (Eq. 7). The source "
                                 "uses γ n* = 20 for Twitter without giving γ or n* separately"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/2783258.2783401",
        implemented_from="Zhao, Erdogdu, He, Rajaraman, Leskovec, 'SEISMIC: a self-exciting point "
                         "process model for predicting tweet popularity', Proc. 21st ACM SIGKDD (2015); "
                         "read as the authors' arXiv version arXiv:1506.02594v1 (8 June 2015, same "
                         "paper), PDF and TeX source",
        url="https://arxiv.org/abs/1506.02594", read="full",
        locations="Sec. 3: memory kernel, infectiousness, the intensity λ_t = p_t Σ n_i φ(t - t_i) "
                  "Eq. (1), i.i.d. degrees with mean n*, critical value 1 / n*; Sec. 4: estimators "
                  "Eqs. (3), (5), triangular kernel Eq. (6), Proposition 4.1 and Eq. (7), predictor "
                  "Eq. (8), Algorithms 1 and 2, memory kernel Eq. (9); Sec. 5.2: s0 = 5 minutes, "
                  "θ = 0.242, c = 6.27e-4, γ n* = 20, Table 2 (α_t); Sec. 5.4: results on Twitter",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the ACM text, which was "
              "not fetched; differences are unknown. The source is a method for predicting observed "
              "cascades, and its process is defined up to two things it leaves to the data: the "
              "infectiousness p_t ('a stochastic process', estimated, no law given) and the "
              "distribution of the follower counts ('i.i.d. with mean n*'). Here p is constant, the "
              "case of Proposition 4.1, and every resharer has exactly n* followers; both are "
              "assumptions of this implementation, and with constant p the process cannot show the "
              "changing infectiousness the source reports for real tweets (REGISTRY_ISSUES 14.C.2). "
              "The printed kernel constant c = 6.27e-4 does not normalise the kernel for s0 = 300 s "
              "and θ = 0.242 (it gives 0.965; 6.495e-4 gives 1); the kernel here is normalised, as "
              "the source says it should be (14.C.3). The source's accuracy on its Twitter data was "
              "checked separately with the authors' published data set and the estimator functions "
              "of this implementation; see REGISTRY_ISSUES 14.C.4 for what was and was not "
              "reproduced. The registry lists a static network; the source uses follower counts "
              "only ('the data set lacks Twitter network information') and no network is used.",
    ),
    analytic=("seismic_infectiousness", "seismic_final_size", "seismic_effective_degree",
              "delayed_offspring_final_mean", "plateau_power_density", "plateau_power_cdf"),
    verification=(
        _TS + "test_memory_kernel_is_normalised_and_matches_eq_9",
        _TS + "test_closed_form_integrals_match_numerical_integration",
        _TS + "test_reaction_times_follow_the_memory_kernel",
        _TS + "test_mean_final_size_matches_proposition_4_1",
        _TS + "test_predictor_of_eq_7_is_unbiased_given_the_history",
        _TS + "test_maximum_likelihood_estimate_recovers_the_infectiousness",
        _TS + "test_run_reports_the_forecast_of_its_own_history",
    ),
    notes="Time is in seconds with the default kernel. One step is one reshare; the series 'events' "
          "counts the original post too. A run ends by itself when p n* is below 1; at or above 1 it "
          "can grow without end and stops at the time limit if one is set, otherwise after 100,000 "
          "events (or the step limit given). The estimate and the prediction are reported once the "
          "run has passed the observation time or has ended; before that they are empty.",
)

CITATION_IMPACT = ModelSpec(
    id="PM-196", name="Long-term citation impact model", engine="E5",
    summary="A paper gains citations one at a time, at a rate that grows with the citations it "
            "already has and fades with its age.",
    rule=AgeingAttachmentRule(fitness="fitness", immediacy="immediacy", longevity="longevity",
                              attractiveness="m"),
    params=(
        ParamSpec(name="fitness", symbol="λ", source_symbol="λ_i",
                  meaning="relative fitness of the paper: how strongly the community responds to it",
                  lower=0.0, default=2.87, default_origin="source",
                  default_reason="text below Eq. (5): the fit of Eq. (3) to the paper of Fig. 1D-E "
                                 "gives 'λ = 2.87, μ = 7.38 and σ = 1.2'"),
        ParamSpec(name="immediacy", symbol="μ", source_symbol="μ_i",
                  meaning="immediacy: mean of the logarithm of the age at which citations arrive "
                          "(exp(μ) is the impact time)",
                  default=7.38, default_origin="source",
                  default_reason="text below Eq. (5): fit to the paper of Fig. 1D-E; the value "
                                 "implies time in days (exp(7.38) is about 1600 days; Fig. 1E, in "
                                 "years, reaches about 420 citations at 30 years, which Eq. (3) gives "
                                 "for 10,957 days)"),
        ParamSpec(name="longevity", symbol="σ", source_symbol="σ_i",
                  meaning="longevity: standard deviation of the logarithm of that age (a larger "
                          "value means a slower decay)",
                  lower=0.0, default=1.2, default_origin="source",
                  default_reason="text below Eq. (5): fit to the paper of Fig. 1D-E"),
        ParamSpec(name="m", symbol="m", source_symbol="m",
                  meaning="the constant added to the citation count in the rate (in the source, the "
                          "average number of references a new paper contains)",
                  lower=0.0, default=30.0, default_origin="source",
                  default_reason="text below Eq. (4): 'We have chosen m = 30 throughout the paper'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.1237825",
        implemented_from="Wang, Song, Barabási, 'Quantifying long-term scientific impact', Science "
                         "342, 127 (2013); read as the authors' arXiv version arXiv:1306.3293v2 "
                         "(same paper, main text and figures; 17 pages)",
        url="https://arxiv.org/abs/1306.3293", read="sections",
        locations="main text: mechanisms A-C, log-normal ageing Eq. (1), citation probability "
                  "Eq. (2), cumulative citations Eq. (3), m = 30, the fit λ = 2.87, μ = 7.38, σ = 1.2 "
                  "(Fig. 1D-E), ultimate impact Eq. (6) and its values (51.5 for λ = 1; 300 and 812 "
                  "for Λ = 2.4 and 3.33), impact time Eq. (7), the bound λ < 0.25 or c∞ < 8.5 for "
                  "Eq. (9)",
        notes="Read: the whole main text and the figures of the arXiv version. Not read: the "
              "supplementary materials (the publisher refused the request, HTTP 403, and the arXiv "
              "version does not include them), which hold the master equation behind Eq. (3) "
              "(S2.2). The rule here is the one Eq. (3) itself fixes: differentiating Eq. (3) gives "
              "dc/dt = λ (c + m) P(t) with P the log-normal density of Eq. (1), and the model is the "
              "counting process with that rate, whose mean is Eq. (3) exactly. Eq. (2) of the main "
              "text prints the rate as proportional to c, without m; with c alone a paper with no "
              "citations could never get one, and Eq. (3) does not follow (REGISTRY_ISSUES 14.C.5). "
              "Whether the supplement states the random process in this form was not checked. The "
              "source follows one paper at a time; there is no network. Time is in days for the "
              "default values (the main text does not name the unit; see the default of μ).",
    ),
    analytic=("citation_curve", "citation_ultimate_impact", "citation_impact_time",
              "ageing_attachment_count_pmf"),
    verification=(
        _TC + "test_published_ultimate_impacts_follow_from_eq_6",
        _TC + "test_curve_of_fig_1e_reaches_about_420_citations_in_30_years",
        _TC + "test_mean_citations_follow_eq_3",
        _TC + "test_counts_follow_the_exact_distribution",
        _TC + "test_rescaled_histories_collapse_onto_the_normal_curve",
        _TC + "test_run_can_stop_at_a_time_limit_and_continue",
    ),
    notes="One step is one citation. A run ends by itself when no further citation will ever come; "
          "the expected number is m (exp(λ) - 1), so a large fitness gives a long run, which stops at "
          "the step limit (1,000,000 citations unless set). The series 'expected citations' is "
          "Eq. (3) of the source at the current time.",
)

POPULARITY_SPECS = (RENEWAL_EPIDEMIC, SEISMIC, CITATION_IMPACT)
