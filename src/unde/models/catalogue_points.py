"""Specifications of three models: the household epidemic with two levels of
mixing (PM-264, engine E1), the spatio-temporal self-exciting point process
(PM-096, engine E5) and the topic-aware cascade (PM-103, engine E2).  They are
added to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ActivationRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
    SpatialHawkesRule,
    TwoLevelMixingRule,
)

_TH = "tests/verification/test_e1_household_epidemic.py::"
_TS = "tests/verification/test_e5_spatial_hawkes.py::"
_TT = "tests/verification/test_e2_topic_aware_cascade.py::"

HOUSEHOLD_EPIDEMIC = ModelSpec(
    id="PM-264", name="Household epidemic (two levels of mixing)", engine="E1",
    summary="An infection that is passed on at a high rate between members of the same household "
            "and at a low rate between any two people of the whole population; everyone who "
            "catches it is infective for a while and then immune.",
    rule=TwoLevelMixingRule(local_rate="lambda_L", global_rate="lambda_G", period="period",
                            period_mean="period_mean", period_shape="period_shape"),
    params=(
        ParamSpec(name="lambda_L", symbol="λ_L", source_symbol="λ_L",
                  meaning="local infection rate: rate at which an infective contacts each member of "
                          "its own household (each of its neighbours on an ordinary network)",
                  lower=0.0, default=0.5, default_origin="source",
                  default_reason="Fig. 2, third row: λ_L = 0.5 (households of 5, exponential "
                                 "infectious period with mean 1); with it the household epidemic is "
                                 "above its own threshold, R_L = (n - 1) λ_L = 2"),
        ParamSpec(name="lambda_G", symbol="λ_G", source_symbol="λ_G",
                  meaning="global infection rate: rate at which an infective contacts people of the "
                          "whole population; each other person is contacted at the rate λ_G / N",
                  lower=0.0, default=0.5, default_origin="source",
                  default_reason="Fig. 2, third row, third panel: λ_L = 0.5, λ_G = 0.5; the caption "
                                 "gives the critical value 0.3296 for this row, so a global epidemic "
                                 "is possible"),
        ParamSpec(name="period", symbol="", kind="choice", choices=("exponential", "constant", "gamma"),
                  meaning="distribution of the infectious period T_I: exponential, the same constant "
                          "for everyone, or gamma with the shape below",
                  default="exponential", default_origin="source",
                  default_reason="Fig. 2: 'the infectious period T_I follows an exponential "
                                 "distribution with mean 1'. Sec. 3.1 allows any distribution; "
                                 "constant is the Reed-Frost case and gamma is used in Sec. 5.1"),
        ParamSpec(name="period_mean", symbol="E[T_I]", source_symbol="E[T_I]",
                  meaning="mean length of the infectious period",
                  lower=0.0, default=1.0, default_origin="source",
                  default_reason="Fig. 2: exponential distribution 'with mean 1'"),
        ParamSpec(name="period_shape", symbol="k", source_symbol="",
                  meaning="shape of the gamma distribution of the infectious period (used with "
                          "period = gamma only; 1 is the exponential distribution)",
                  lower=0.0, default=2.0, default_origin="source",
                  default_reason="Sec. 5.1: the gamma density f(t) = c² t exp(-ct), which has shape 2"),
    ),
    substrates=("higher-order", "static"),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/aoap/1034625252",
        implemented_from="Ball, Mollison, Scalia-Tomba, 'Epidemics with two levels of mixing', Annals "
                         "of Applied Probability 7(1), 46-89 (1997); the published article as the PDF "
                         "on the second author's university page "
                         "(www.macs.hw.ac.uk/~denis/epi/mixing.pdf, the journal's own typesetting, "
                         "44 pages)",
        url="https://www.macs.hw.ac.uk/~denis/epi/mixing.pdf", read="sections",
        locations="Sec. 1.1 (the two kinds of infection, neighbours N(i)); Sec. 2.2-2.3 (clumped "
                  "Reed-Frost model, the great circle model, R_* = N p_G (1 + p_L) / (1 - p_L), "
                  "outbreak probability from 1 - ζ = G_π(exp(-N p_G ζ))); Sec. 3.1 (the model: "
                  "contact rates λ_L and λ_G / N, infectious period T_I); Sec. 3.2 (Gontcharoff "
                  "polynomials Eq. 3.1, mean final size Eqs. 3.6 and 3.10, final size distribution "
                  "Eq. 3.12, severity Eq. 3.5); Sec. 3.3.1 (R_* Eq. 3.14, probability of a global "
                  "epidemic Eq. 3.15); Sec. 3.4 (final size Eq. 3.24, Fig. 2 and its caption); "
                  "Sec. 3.5 (unequal sizes: Eqs. 3.31, 3.35); Sec. 5.1 (Tecumseh example, Table 1)",
        notes="Read: Sections 1 to 3.5 and 5.1 in full, and the start of 5.2; not read: Sec. 3.6 "
              "(threshold for the proliferation of individuals), Sec. 4 (embedding proof of the "
              "final-size limit) and the rest of Sec. 5.2 (vaccination). The publisher's own copy "
              "(Project Euclid) answered a plain request with an automated-access check, so the "
              "copy on the second author's page was read; it is the journal's typeset article. "
              "Implemented: the model of Sec. 3.1 with any household sizes (a hypergraph in which "
              "every node is in one group), and, because Sec. 1.1 and 2.2 define local infection "
              "for any set of neighbours N(i), the same process with the neighbours of an ordinary "
              "undirected network as local contacts (the 'great circle' model is a ring; the "
              "source analyses it for a constant infectious period). Not implemented: a latent "
              "period (the source says the final outcome does not depend on it), several types of "
              "individual, vaccination strategies and the estimation of Sec. 5.1 (its numbers are "
              "reproduced from the printed estimates, see REGISTRY_ISSUES 17.F.1). Fig. 2 prints "
              "its rates as λ_L; they are per pair, as in Sec. 3.1 (the caption's critical values "
              "are reproduced with that reading), not the rescaled rate of Sec. 3.3.2. The registry "
              "claims static, multilayer and higher-order substrates; the model runs on "
              "higher-order (households) and static (neighbourhoods) and there is no multilayer "
              "form in the source.",
    ),
    analytic=("infectious_period_transform", "gontcharoff", "household_mean_final_size",
              "household_final_size_pmf", "household_severity_transform", "two_level_mean_clump",
              "two_level_threshold", "two_level_critical_global_rate", "two_level_final_fraction",
              "two_level_outbreak_probability", "great_circle_threshold",
              "great_circle_outbreak_fraction"),
    verification=(
        _TH + "test_published_critical_global_rates_of_fig_2",
        _TH + "test_final_size_distributions_have_the_shapes_of_fig_2",
        _TH + "test_published_estimates_of_the_tecumseh_example",
        _TH + "test_final_size_formulas_match_exact_enumeration",
        _TH + "test_one_household_follows_the_exact_final_size_distribution",
        _TH + "test_global_epidemics_have_the_size_and_probability_of_sec_3",
        _TH + "test_no_global_epidemic_below_the_critical_global_rate",
        _TH + "test_great_circle_model_on_a_ring",
        _TH + "test_limits_end_a_run",
    ),
    notes="Time is continuous; a run is cut into steps of a quarter of the mean infectious period "
          "and ends by itself when nobody is infective. The initial nodes are infected at time 0. "
          "On households of at most 30 people a run also reports the threshold R_*, the expected "
          "fraction infected by a global epidemic and the probability that one random case starts "
          "one, all for a population of infinitely many households; for larger households the "
          "formulas lose numerical accuracy (the source says so) and are not evaluated. A run that "
          "would hold more than 5,000,000 pending contacts ends with 'size-limit'.",
)

SPATIAL_HAWKES = ModelSpec(
    id="PM-096", name="Spatiotemporal Hawkes", engine="E5",
    summary="Events with a place and a time: some arise spontaneously anywhere in a region, and "
            "every event sets off further events that are near it and soon after it.",
    rule=SpatialHawkesRule(background="mu", offspring="m", decay="omega", bandwidth="sigma",
                           width="width", height="height"),
    params=(
        ParamSpec(name="mu", symbol="μ", source_symbol="μ(s)",
                  meaning="background rate: spontaneous events per unit area and unit time, the "
                          "same everywhere inside the region and 0 outside",
                  lower=0.0, default=50.0, default_origin="chosen",
                  default_reason="the source prints no background rate (its Fig. 2 uses a rate that "
                                 "is 'higher inside a central square', without numbers). 50 gives "
                                 "some hundreds of events in a run of a few time units on the unit "
                                 "square, enough to see the clusters"),
        ParamSpec(name="m", symbol="m", source_symbol="m (θ in Sec. 4.2)",
                  meaning="mean number of events that one event sets off directly",
                  lower=0.0, default=0.75, default_origin="source",
                  default_reason="Fig. 2: 'a self-exciting process with average total cluster size "
                                 "of 4'; the expected cluster size is 1 / (1 - m) (Sec. 2.1), so "
                                 "m = 0.75"),
        ParamSpec(name="omega", symbol="ω", source_symbol="ω",
                  meaning="mean delay between an event and an event it sets off (the triggering "
                          "decays as exp(-t / ω))",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source prints no value; 1 makes ω the unit of time"),
        ParamSpec(name="sigma", symbol="σ", source_symbol="σ",
                  meaning="spatial reach of the triggering: standard deviation, in each coordinate, "
                          "of the displacement from an event to an event it sets off",
                  lower=0.0, default=0.02, default_origin="chosen",
                  default_reason="the source prints no value; its Fig. 2 uses 'a Gaussian triggering "
                                 "function with a short bandwidth'. 0.02 is short against the unit "
                                 "square, so clusters are visible and few offspring leave the region"),
        ParamSpec(name="width", symbol="W", source_symbol="X",
                  meaning="width of the rectangular region in which background events arise",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source leaves the region X general; the unit square sets the "
                                 "unit of length"),
        ParamSpec(name="height", symbol="H", source_symbol="X",
                  meaning="height of the rectangular region",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="see width"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1214/17-sts629",
        implemented_from="Reinhart, 'A review of self-exciting spatio-temporal point processes and "
                         "their applications', Statistical Science 33(3), 299-318 (2018); read as "
                         "the author's arXiv version arXiv:1708.02647v2 (20 February 2018, 'Submitted "
                         "to Statistical Science', 30 pages)",
        url="https://arxiv.org/abs/1708.02647", read="sections",
        locations="Sec. 2.1 (Hawkes process, cluster representation, mean offspring m, expected "
                  "cluster size 1 / (1 - m)); Sec. 2.2 (conditional intensity Eq. 2, mean offspring "
                  "Eq. 3, Fig. 2 and its caption); Sec. 2.4 (log-likelihood Eq. 8); Sec. 3.3 "
                  "(simulation: Algorithm 4 by thinning, Algorithm 5 by clusters, edge effects); "
                  "Sec. 4.1 (ETAS); Sec. 4.2 (the triggering function g(s, t, M) = θ_M / (2πωσ²) "
                  "exp(-t/ω) exp(-|s|²/(2σ²)))",
        notes="The registry's source is a review. Read as the arXiv v2 preprint; the differences "
              "from the journal text are unknown. Read in full: Sections 1, 2, 3.3, 4.1 and 4.2 and "
              "the start of 3.1; not read: Sections 3.2 and 3.4-3.6 (declustering, inference, "
              "Bayesian methods, diagnostics), 4.3, 4.4 and 5. Implemented: only what the review "
              "itself states in full: the conditional intensity of Eq. (2), the cluster simulation "
              "of Algorithm 5, and the one triggering function the review writes out, the Gaussian "
              "in space and exponential in time of Sec. 4.2, for a single type of event (M = 1, "
              "θ = m). The background is constant inside a rectangle; the review's μ(s) is "
              "general and its examples take it from data. Not implemented: marks and several "
              "event types, the earthquake (ETAS) kernels of Sec. 4.1, whose spatial forms the "
              "review only cites, backgrounds that vary in space or time, and all estimation. "
              "Algorithms 4 and 5 of the review treat the spatial edge differently: Algorithm 4 "
              "discards an offspring that falls outside the region X (step 9) while Algorithm 5 "
              "keeps every offspring. The engine follows Algorithm 5 on the whole plane and counts "
              "the events inside the region separately (REGISTRY_ISSUES 17.F.2). Eq. (2) of the "
              "review lists the event times as {t_1, ..., s_n}, a misprint for t_n. The registry "
              "claims no substrate; there is no network in the source and none is used.",
    ),
    analytic=("spatial_hawkes_kernel", "spatial_hawkes_intensity", "hawkes_cluster_size",
              "spatial_hawkes_expected_events", "spatial_hawkes_rescaled_times"),
    verification=(
        _TS + "test_cluster_size_of_fig_2",
        _TS + "test_triggering_function_integrates_to_the_mean_offspring",
        _TS + "test_expected_number_of_events",
        _TS + "test_event_times_have_the_stated_intensity",
        _TS + "test_offspring_follow_the_triggering_function",
        _TS + "test_agrees_with_simulation_by_thinning",
        _TS + "test_limits_end_a_run",
    ),
    notes="One step is one event. The process never stops by itself, so a run needs a time limit; "
          "it starts with no events at time 0, so the rate of events rises towards its long-run "
          "value during the first few multiples of ω. With m at or above 1 every event sets off "
          "one or more others on average and the number of events grows without bound: such a run "
          "ends at the step limit (1,000,000 events unless set) or, when more than 2,000,000 "
          "offspring are pending, with 'size-limit'. Events may lie outside the region; the series "
          "'inside the region' counts those within it.",
)

_TOPIC_NOTE = ("the source prints no topic-wise probabilities (it learns them from the Digg and "
               "Flixster propagation logs, which are not printed)")

TOPIC_AWARE_CASCADE = ModelSpec(
    id="PM-103", name="Topic-aware cascade", engine="E2",
    summary="An item spreads from node to node as in the independent cascade, but how easily a "
            "link passes it on depends on what the item is about: every link has one probability "
            "per topic, and the item is a mix of topics.",
    rule=ActivationRule(mechanism="edge-probability", probability="strength", topic_mix="topic_mix",
                        topic_strength="strength"),
    variants={"linear-threshold": ActivationRule(mechanism="threshold", influence="edge-weight",
                                                 thresholds="uniform01", topic_mix="topic_mix",
                                                 topic_strength="strength")},
    params=(
        ParamSpec(name="topic_mix", symbol="γ", source_symbol="γ_i^z", kind="vector",
                  meaning="the item's distribution over the topics: one share per topic, summing to 1",
                  lower=0.0, upper=1.0, default=(0.5, 0.3, 0.2), default_origin="chosen",
                  default_reason="the source prints no topic distribution of an item. Three topics "
                                 "as in its Sec. 5.6 ('Items are described by their relevance over "
                                 "3 topics'); the shares are an example of an item mostly about the "
                                 "first topic"),
        ParamSpec(name="strength", symbol="q", source_symbol="p^z_{v,u}", kind="vector",
                  meaning="strength of each topic: on an ordinary network, the probability that a "
                          "link passes on an item of that topic (times the link's weight, if it has "
                          "one); on a network with one layer per topic, the factor applied to the "
                          "link weights of that layer",
                  lower=0.0, default=(0.2, 0.1, 0.05), default_origin="chosen",
                  default_reason=_TOPIC_NOTE + ". The values are examples: a link passes the first "
                                 "topic on four times as readily as the third. With the default mix "
                                 "the item's probability on every link is 0.14"),
    ),
    substrates=("static", "multilayer"),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s10115-013-0646-6",
        implemented_from="Barbieri, Bonchi, Manco, 'Topic-aware social influence propagation models', "
                         "Knowledge and Information Systems 37(3), 555-584 (2013); read as the "
                         "authors' accepted manuscript on the third author's page (34 pages, "
                         "'Received: Jan 04, 2013 / Revised: Mar 20, 2013 / Accepted: Mar 29, 2013')",
        url="https://gmanco.github.io/publication/barbieri-2013-c/barbieri-2013-c.pdf", read="sections",
        locations="Sec. 2.1 (the independent cascade and linear threshold models); Sec. 3 "
                  "(Topic-aware Independent Cascade: p^i_(v,u) = Σ_z γ_i^z p^z_(v,u), Eq. 1; "
                  "Topic-aware Linear Threshold: W_i^t(u), Eq. 2; Observation 1 and Proposition 1); "
                  "Sec. 3.2-3.3; Sec. 4 (the AIR model, Eq. 10); Sec. 4.3; Sec. 5.2 and 5.6",
        notes="Read as the authors' accepted manuscript: the open copy the registry's access list "
              "names (a Zenodo record) has been withdrawn (HTTP 410), and the publisher's PDF is "
              "not open. Differences from the journal's typeset text are unknown. Read in full: "
              "Sections 1, 2.1, 2.3, 3 (opening), 3.2, 3.3, 4 (opening), 4.3, 5.2, 5.3 and 5.6; not "
              "read: the parameter learning of Sec. 3.1, 4.1 and 4.2 and the data analysis of "
              "Sec. 5.1, 5.4 and 5.5. Implemented: the Topic-aware Independent Cascade model (the "
              "main rule) and the Topic-aware Linear Threshold model (variant 'linear-threshold'). "
              "As the source's Observation 1 says, each is the topic-blind model run with the link "
              "values of Eq. (1), so the existing rule and engine are reused. Not implemented: the "
              "AIR model of Sec. 4, whose time-scaling factors f_v(i, u, t) and f(i, u, t) the "
              "source leaves open ('e.g. ...'), the learning of the parameters from propagation "
              "logs, and influence maximisation. The source's results are accuracy figures on its "
              "two data sets and were not checked (REGISTRY_ISSUES 17.F.3). On an ordinary network "
              "all topics share the links and differ by one strength each, a special case of the "
              "source's per-link values; the general case is a network with one layer per topic, "
              "which the web service cannot build with link weights. In the linear-threshold "
              "variant the topic-wise weights into every node must sum to at most 1 for every "
              "topic, which an ordinary network without link weights rarely satisfies.",
    ),
    analytic=("topic_link_strength",),
    verification=(
        _TT + "test_matches_exact_enumeration_with_the_link_values_of_eq_1",
        _TT + "test_item_of_one_topic_spreads_on_that_topics_links_only",
        _TT + "test_same_runs_as_the_topic_blind_cascade_with_mixed_probabilities",
        _TT + "test_linear_threshold_variant_matches_the_exact_distribution",
        _TT + "test_conditions_of_the_source_are_enforced",
    ),
    notes="One step is one round: the nodes that became active in the last round each get one "
          "chance at every inactive out-neighbour. A run ends when a round activates nobody. The "
          "topics are numbered in the order of the lists; on a network with layers, layer k is "
          "topic k.",
)

POINTS_SPECS = (HOUSEHOLD_EPIDEMIC, SPATIAL_HAWKES, TOPIC_AWARE_CASCADE)
