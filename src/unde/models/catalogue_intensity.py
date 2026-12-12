"""Specifications of two models run by engine E5 without a network: the
reinforced Poisson process (PM-143) and the Hawkes intensity process
(PM-145); and the reason why continuous-time branching (PM-084) is blocked.
They are added to :data:`unde.models.catalogue.SPECS` and ``BLOCKED``.
"""

from __future__ import annotations

from ..spec import AgeingAttachmentRule, IntensityRecursionRule, ModelSpec, ParamSpec, SourceRef

_TP = "tests/verification/test_e5_reinforced_poisson.py::"
_TH = "tests/verification/test_e5_hawkes_intensity.py::"

REINFORCED_POISSON = ModelSpec(
    id="PM-143", name="Reinforced Poisson process", engine="E5",
    summary="An item gains attention one event at a time, at a rate that grows with the attention it "
            "already has and fades with its age; from the events up to an observation time the model "
            "estimates the item's fitness and predicts its later popularity.",
    rule=AgeingAttachmentRule(fitness="fitness", immediacy="immediacy", longevity="longevity",
                              attractiveness="m", observe_at="observe_at", predict_at="predict_at",
                              prior_shape="prior_shape", prior_rate="prior_rate"),
    params=(
        ParamSpec(name="fitness", symbol="λ", source_symbol="λ_d",
                  meaning="fitness of the item: its intrinsic attractiveness",
                  lower=0.0, default=1.072, default_origin="source",
                  default_reason="Table 3, row 1960s: 'α/β = 1.072', the mean of the prior distribution "
                                 "of the fitness fitted to papers of Reviews of Modern Physics with "
                                 "m = 30. The source prints no fitness of a single item"),
        ParamSpec(name="immediacy", symbol="μ", source_symbol="μ_d", unit="ln(years)",
                  meaning="mean of the logarithm of the age in the log-normal relaxation function "
                          "(Eq. 16): exp(μ) is the age by which half of the ageing has happened",
                  default=1.479, default_origin="chosen",
                  default_reason="the source fits μ_d to every paper and prints no value. 1.479 is "
                                 "7.38 - ln(365.25): the fit printed in Wang, Song, Barabási 2013 "
                                 "(μ = 7.38 for time in days), the paper the source takes the "
                                 "log-normal function from, converted to years. Not a value of this "
                                 "source"),
        ParamSpec(name="longevity", symbol="σ", source_symbol="σ_d",
                  meaning="standard deviation of the logarithm of the age in the relaxation function "
                          "(a larger value means a slower decay)",
                  lower=0.0, default=1.2, default_origin="chosen",
                  default_reason="the source prints no value; 1.2 is the fit printed in Wang, Song, "
                                 "Barabási 2013 (see μ). Not a value of this source"),
        ParamSpec(name="m", symbol="m", source_symbol="m",
                  meaning="effective number of attentions every item starts with (the prior belief "
                          "added to the real count in the rate)",
                  lower=0.0, default=30.0, default_origin="source",
                  default_reason="Experiment results, 'Popularity prediction': 'We set the parameter "
                                 "m = 30 for now, corresponding to the typical number of references "
                                 "for a paper'"),
        ParamSpec(name="observe_at", symbol="T", source_symbol="T", unit="years",
                  meaning="end of the training period: the fitness is estimated from the events up "
                          "to this age",
                  lower=0.0, default=10.0, default_origin="source",
                  default_reason="Experiment results: 'The training period is 10 years'"),
        ParamSpec(name="predict_at", symbol="t", source_symbol="t", unit="years",
                  meaning="age for which the popularity is predicted (later than T)",
                  lower=0.0, default=30.0, default_origin="source",
                  default_reason="Experiment results: 'we predict the citation counts for each paper "
                                 "from the 1st to 20th year after the training period'; 30 years is "
                                 "the last of these with the 10-year training period"),
        ParamSpec(name="prior_shape", symbol="α", source_symbol="α",
                  meaning="shape of the gamma prior of the fitness used by the Bayesian prediction "
                          "(Eq. 9); it does not change the simulated process",
                  lower=0.0, default=4.759, default_origin="source",
                  default_reason="Table 3, row 1960s: α = 4.759 (Reviews of Modern Physics, m = 30)"),
        ParamSpec(name="prior_rate", symbol="β", source_symbol="β",
                  meaning="rate of the gamma prior of the fitness (Eq. 9); the prior mean is α / β",
                  lower=0.0, default=4.440, default_origin="source",
                  default_reason="Table 3, row 1960s: β = 4.440 (Reviews of Modern Physics, m = 30)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1609/aaai.v28i1.8739",
        implemented_from="Shen, Wang, Song, Barabási, 'Modeling and predicting popularity dynamics via "
                         "reinforced Poisson processes', Proc. 28th AAAI Conference on Artificial "
                         "Intelligence, 291-297 (2014); the published open-access PDF from the AAAI "
                         "proceedings, with the TeX source of the authors' arXiv version "
                         "arXiv:1401.0778v1 read next to it for the exact formulas",
        url="https://doi.org/10.1609/aaai.v28i1.8739", read="full",
        locations="'Reinforced Poisson process': rate x_d(t) = λ_d f_d(t; θ_d) i_d(t) Eq. (1), "
                  "i_d(t) = m + i - 1 Eq. (2), likelihood Eq. (5), fitness estimate Eq. (6), "
                  "prediction Eqs. (7), (8); 'Reinforced Poisson process with prior': gamma prior "
                  "Eq. (9), posterior Eq. (10), Bayesian prediction Eq. (11), prior likelihood and "
                  "gradients Eqs. (12)-(15); 'Experiment setup': log-normal relaxation function "
                  "Eq. (16), gradients Eqs. (17), (18); 'Experiment results': m = 30, 10-year "
                  "training period, Tables 2 and 3",
        notes="Read: the whole published paper (7 pages). The equation numbers used here are the "
              "published ones; the arXiv preprint has one more equation, the variance of the "
              "Bayesian prediction (its Eq. 12), which the published text omits and which is "
              "reported here as a standard deviation. With the log-normal relaxation function, the "
              "only one the source uses, the process is the one of PM-196 (the source says so: the "
              "model of Wang et al. 2013 'is equivalent to the proposed RPP model without prior when "
              "the log-normal relaxation function is adopted'), so the same rule and engine run it; "
              "what this model adds is the source's estimation and prediction. The source also fits "
              "μ_d and σ_d of every item by maximising the likelihood; a run here takes them as "
              "known and estimates the fitness only (the likelihood and its gradients are functions "
              "in unde.analytic). Other relaxation functions, which the source allows in general, "
              "are not implemented. The source's accuracy figures (Figs. 4, 5, Tables 2, 3) are "
              "measured on the American Physical Society citation data, which is not public and was "
              "not used; they are not checked (REGISTRY_ISSUES 15.D.1). There is no network in the "
              "source and none is used. The source does not name the unit of time; the defaults "
              "assume years.",
    ),
    analytic=("rpp_relaxation_cdf", "rpp_exposure", "rpp_log_likelihood", "rpp_log_likelihood_gradient",
              "rpp_fitness_estimate", "rpp_prediction", "rpp_posterior", "rpp_bayes_prediction",
              "rpp_bayes_prediction_variance", "rpp_forecast", "rpp_prior_log_likelihood",
              "rpp_prior_gradient", "rpp_fit_prior", "ageing_attachment_count_pmf"),
    verification=(
        _TP + "test_printed_prior_means_are_shape_over_rate",
        _TP + "test_gradients_of_eqs_17_18_13_14_match_numerical_derivatives",
        _TP + "test_counts_at_the_observation_time_follow_the_exact_distribution",
        _TP + "test_fitness_estimate_of_eq_6_recovers_the_fitness",
        _TP + "test_prediction_of_eq_8_is_the_conditional_mean",
        _TP + "test_bayesian_prediction_of_eq_11_is_unbiased_under_the_prior",
        _TP + "test_prior_fit_recovers_the_prior",
        _TP + "test_run_reports_the_forecast_of_its_own_history",
    ),
    notes="One step is one event. A run ends by itself when no further event will ever come; the "
          "expected number is m (exp(λ) - 1), so a large fitness gives a long run, which stops at the "
          "step limit (1,000,000 events unless set). The estimate and the two predictions are "
          "reported once the run has passed the observation time or has ended, and the count at the "
          "prediction time once it has passed that; before that they are empty. The series are named "
          "after the source's application, citations of a paper.",
)

HAWKES_INTENSITY = ModelSpec(
    id="PM-145", name="Hawkes intensity process", engine="E5",
    summary="The expected number of views of an item per day: the views caused by outside promotion "
            "on that day plus those set off by the views of all earlier days, which fade with a "
            "power law.",
    rule=IntensityRecursionRule(sensitivity="mu", kernel_scale="C", kernel_cutoff="c", kernel_exponent="theta",
                                shock="gamma", background="eta", promotion="promotion"),
    params=(
        ParamSpec(name="mu", symbol="μ", source_symbol="μ",
                  meaning="exogenous sensitivity: views caused directly by one unit of outside promotion",
                  lower=0.0, default=42.85, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc: 'μ = 42.85, θ = 0.41, c = 3.26, "
                                 "C = 0.95, γ = 13.16, η = 4.35 10^-10'"),
        ParamSpec(name="C", symbol="C", source_symbol="C",
                  meaning="scale of the memory kernel (in the source: κ (α - 1) / (α - β - 1), the "
                          "content quality times the mean influence of a viewer)",
                  lower=0.0, default=0.95, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc"),
        ParamSpec(name="c", symbol="c", source_symbol="c", unit="days",
                  meaning="cutoff of the memory kernel (lag + c)^-(1 + θ), which keeps it bounded at "
                          "short lags",
                  lower=0.0, default=3.26, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc"),
        ParamSpec(name="theta", symbol="θ", source_symbol="θ",
                  meaning="exponent of the memory kernel: the larger, the sooner the reaction to a "
                          "view stops",
                  lower=0.0, default=0.41, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc"),
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ",
                  meaning="unobserved outside influence at step 0 (an initial shock), in views",
                  lower=0.0, default=13.16, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc"),
        ParamSpec(name="eta", symbol="η", source_symbol="η",
                  meaning="unobserved outside influence at every later step (a constant background), "
                          "in views per step",
                  lower=0.0, default=4.35e-10, default_origin="source",
                  default_reason="Fig. 2(a), video WKJoBeeSWhc"),
        ParamSpec(name="promotion", symbol="s̄", source_symbol="s̄[t]", kind="vector", lower=0.0,
                  meaning="observed outside promotion (shares or tweets) at steps 0, 1, 2, ...; "
                          "0 beyond the end of the list",
                  default=(1.0,), default_origin="chosen",
                  default_reason="the source's promotion series are data (daily shares and tweets of "
                                 "each video) and are not printed. One unit at step 0 and nothing "
                                 "after makes a run show μ times the impulse response of Eq. (7), "
                                 "next to the two unobserved terms; not a series of the source"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1145/3038912.3052650",
        implemented_from="Rizoiu, Xie, Sanner, Cebrian, Yu, Van Hentenryck, 'Expecting to be HIP: Hawkes "
                         "intensity processes for social media popularity', Proc. 26th International "
                         "Conference on World Wide Web, 735-744 (2017); read as the authors' arXiv "
                         "version arXiv:1602.06033v8 (8 September 2017, same paper in the publisher's "
                         "format, with the online appendix attached)",
        url="https://arxiv.org/abs/1602.06033", read="sections",
        locations="main text, all sections: marked Hawkes process Eqs. (1), (2), Theorem 2.1 and "
                  "Eq. (3), discrete form Eq. (4), unobserved influence Eq. (5), loss Eq. (6), "
                  "linear time-invariance (Corollary 2.2), impulse response Eq. (7), Lemma 2.3 and "
                  "Eq. (8), endogenous response A summed over 10,000 steps (Sec. 2.5), the fitted "
                  "values of Fig. 2(a) and Fig. 5; appendix Sec. 1 (proof of Theorem 2.1, branching "
                  "factor n = C / (θ c^θ) Eq. (31), proofs of Corollary 2.2 and Lemma 2.3) and "
                  "Sec. 2.1-2.3 (the recursion written out in Eq. (34), gradients, regulariser)",
        notes="Read as the arXiv v8 preprint; the publisher's page refused the request (HTTP 403), "
              "so differences from the ACM text are unknown. Read: the main text in full and "
              "appendix Sections 1 and 2.1-2.3; not read: appendix Sections 2.4-5 (properties of "
              "the estimates, data, further results). Implemented: the Hawkes intensity process "
              "itself, the deterministic recursion of Eqs. (4) and (5), with the endogenous response "
              "and the branching factor. Not implemented: the marked Hawkes point process of "
              "Eqs. (1), (2) that the recursion is the expectation of, and the fitting of the "
              "parameters to observed views (Eq. 6, L-BFGS with random restarts and a regulariser). "
              "The source's forecasting results (Fig. 5c) are measured on its data set of tweeted "
              "videos and were not checked. Eq. (7) of the source prints the sum of the impulse "
              "response with a wrong index (over t from 0 to T instead of over lags); it is read as "
              "Eq. (4) with a unit impulse as the drive. The endogenous response printed for the "
              "default video (1.72e19) is reproduced; the one printed for the other video of "
              "Fig. 2(a) (1.88) is not: its printed parameters give 1.0007 (REGISTRY_ISSUES 15.D.2). "
              "The registry files the model under the point-process engine E5 and Section 4.3 of "
              "REGISTRY_ISSUES questions that: the model is a deterministic linear recursion in "
              "discrete time. It is kept under E5 with a rule kind of its own. There is no network "
              "in the source and none is used.",
    ),
    analytic=("hip_intensity", "hip_impulse_response", "hip_endogenous_response", "hip_branching_factor",
              "hip_kernel_sum"),
    verification=(
        _TH + "test_published_endogenous_response_of_the_default_video",
        _TH + "test_run_solves_the_linear_system_of_eq_4",
        _TH + "test_response_is_linear_and_time_invariant",
        _TH + "test_sliced_responses_of_lemma_2_3",
        _TH + "test_endogenous_response_below_the_critical_point",
        _TH + "test_branching_factor_is_the_integral_of_the_kernel",
        _TH + "test_limits_end_a_run",
    ),
    notes="One step is one time unit (a day in the source). Nothing is random: runs with different "
          "seeds are identical. A run has no end of its own and stops at the step limit (120 steps, "
          "the span of the source's data, unless set). Every step sums over the whole history, so a "
          "run holds at most 100,000 steps and ends with 'size-limit' beyond that, or when the "
          "intensity no longer fits a floating-point number. With the default values the process is "
          "above its critical point: after the first shock has faded the intensity grows without "
          "end, by less than half a per cent per step.",
)

INTENSITY_SPECS = (REINFORCED_POISSON, HAWKES_INTENSITY)

BLOCKED_INTENSITY: dict[str, str] = {
    "PM-084": "Continuous-time branching: the registry's source (Bellman, Harris, 'On the theory of "
              "age-dependent stochastic branching processes', Proc. Natl. Acad. Sci. 34, 601-604 (1948)) "
              "could not be fetched. The open copy at PubMed Central (PMC1079176) answers plain requests "
              "with an automated-access check, and so do Europe PMC and the publisher; PubMed Central "
              "gives out no text for this scanned article through its interfaces. The one text that "
              "could be read is a different, later paper by the same authors with the same title (RAND "
              "paper P-38, revised 14 July 1950, 47 pages, 'expansion of results announced' in the "
              "1948 note), which is a substitute and is not approved. Nothing was implemented; see "
              "REGISTRY_ISSUES 15.D.3.",
}
