"""Specifications of three models of activity over time, all run by engine
E5: novelty-decay attention (PM-195), the cascading Poisson activity model
(PM-228) and the Galves–Löcherbach neuron network (PM-242).  They are added
to :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    CascadingPoissonRule,
    DiscountedGrowthRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
    SpikeChainRule,
)

_TN = "tests/verification/test_e5_novelty_decay.py::"
_TC = "tests/verification/test_e5_cascading_poisson.py::"
_TG = "tests/verification/test_e5_spike_chain.py::"

NOVELTY_DECAY = ModelSpec(
    id="PM-195", name="Novelty-decay attention model", engine="E5",
    summary="The attention an item has received grows by a random percentage at every step, and "
            "the percentage shrinks as the item's novelty fades, so the count levels off.",
    rule=DiscountedGrowthRule(initial="initial_count", mean="mu", mean_to_variance="mean_to_variance",
                              noise="noise", decay_rate="decay_rate", decay_exponent="decay_exponent"),
    params=(
        ParamSpec(name="mu", symbol="μ", source_symbol="μ",
                  meaning="mean of the random growth factor X of one step (one minute in the source)",
                  lower=0.0, default=0.06, default_origin="chosen",
                  default_reason="the source gives no value of μ, only the ratio μ/σ². With the "
                                 "source's decay law, 0.06 gives a mean log growth of about 2.9 over "
                                 "1440 steps, the range of the vertical axis of its Fig. 2 (0 to 3); "
                                 "an estimate from that axis, not a published number"),
        ParamSpec(name="mean_to_variance", symbol="μ/σ²", source_symbol="μ/σ²",
                  meaning="mean of X divided by its variance",
                  lower=0.0, default=6.947, default_origin="source",
                  default_reason="text below Eq. (3) and Fig. 2 caption: the points 'lie on a line "
                                 "with slope 6.947', which the source equates with μ/σ² through its "
                                 "Eq. (3) (see the notes on that equation)"),
        ParamSpec(name="decay_rate", symbol="a", source_symbol="0.4 (factor)",
                  meaning="rate a of the novelty decay r_t = exp(-a (t^b - 1)); 0 means no decay",
                  lower=0.0, default=0.4, default_origin="source",
                  default_reason="text above Eq. (5) and Fig. 3(d): r_t ~ exp(-0.4 t^0.4), time in minutes"),
        ParamSpec(name="decay_exponent", symbol="b", source_symbol="0.4 (exponent)",
                  meaning="exponent b of the novelty decay; 1 is an exponential decay, below 1 a "
                          "stretched exponential",
                  lower=0.0, default=0.4, default_origin="source",
                  default_reason="text above Eq. (5) and Fig. 3(d): r_t ~ exp(-0.4 t^0.4)"),
        ParamSpec(name="noise", symbol="noise", kind="choice", choices=("gamma", "lognormal"),
                  meaning="distribution of X: gamma or log-normal, each with the mean and variance "
                          "given by μ and μ/σ²",
                  default="gamma", default_origin="chosen",
                  default_reason="the source asks only for 'positive i.i.d. random variables with "
                                 "mean μ and variance σ²'; the gamma distribution is positive and "
                                 "takes any mean and variance"),
        ParamSpec(name="initial_count", symbol="N₀", source_symbol="N_0",
                  meaning="count at step 0 (in the source, the number of diggs when the story "
                          "reaches the front page)",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no value; with 1 the count shown is the growth "
                                 "factor N_t / N_0, the only quantity the model determines"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0704916104",
        implemented_from="Wu, Huberman, 'Novelty and collective attention', Proc. Natl. Acad. Sci. USA "
                         "104, 17599 (2007); read as the authors' arXiv version arXiv:0704.1158v1 "
                         "(9 April 2007, same paper)",
        url="https://arxiv.org/abs/0704.1158", read="full",
        locations="model: N_t = (1 + r_t X_t) N_(t-1) with positive i.i.d. X_t of mean μ and variance "
                  "σ², r_1 = 1 and r_t decreasing to 0 (text above Eq. 1); Eqs. (1)-(2) log growth as "
                  "a discounted sum; Eq. (3) and Fig. 2 (slope 6.947); Eq. (4) estimate of r_t; "
                  "stretched-exponential fit r_t ~ exp(-0.4 t^0.4) and Fig. 3; Eq. (5) half-life "
                  "of 69 minutes",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text; the "
              "publisher's text could not be fetched, so differences are unknown. The source defines "
              "the model for a single item with no network, and that is what is implemented. "
              "The fitted decay is printed as r_t ~ exp(-0.4 t^0.4) 'up to a constant scale' with "
              "r_1 normalised to 1; it is implemented as exp(-a (t^b - 1)), which has r_1 = 1. "
              "Eq. (3) of the preprint prints the variance of the log growth as σ² Σ r_s; for "
              "independent X_s it is σ² Σ r_s². With that, mean / variance equals μ/σ² only while "
              "r_t is near 1 and grows afterwards (by a factor 3.9 after 1440 steps of the fitted "
              "decay), so the straight line of the source's Fig. 2 does not follow from the model "
              "as stated, and whether its slope 6.947 is μ/σ² is uncertain; see REGISTRY_ISSUES "
              "13.C.1. The distribution of X is not given by the source and is a setting here. "
              "The source's data (digg.com) are not available and nothing is fitted.",
    ),
    analytic=("novelty_half_life", "discounted_growth_count_moments", "discounted_growth_log_moments"),
    verification=(
        _TN + "test_step_multiplies_by_one_plus_discounted_draw",
        _TN + "test_mean_and_variance_of_count_match_exact_products",
        _TN + "test_log_growth_lies_between_exact_bounds",
        _TN + "test_log_growth_variance_is_sum_of_squared_discounts",
        _TN + "test_half_life_of_eq_5_is_69_minutes",
        _TN + "test_without_decay_log_growth_is_a_random_walk",
    ),
    notes="One step is one time unit (a minute in the source). A run has no end of its own and "
          "stops at the step limit (1440 steps, one day of minutes, unless set). The count is a "
          "real number, as in the source's equation; it is not rounded.",
)

CASCADING_POISSON = ModelSpec(
    id="PM-228", name="Cascading Poisson activity model", engine="E5",
    summary="A person starts sessions of activity at a rate that follows the daily and weekly "
            "routine; within a session further events follow in quick succession.",
    rule=CascadingPoissonRule(per_week="per_week", weekly="weekly", daily="daily",
                              burst_rate="burst_rate", burst_sizes="burst_sizes"),
    params=(
        ParamSpec(name="per_week", symbol="N_w", source_symbol="N_w",
                  meaning="average number of active intervals started per week",
                  unit="per week", lower=0.0, default=15.0, default_origin="source",
                  default_reason="Fig. 3, User 2650: 'N_w = 15.0 active intervals/week'"),
        ParamSpec(name="burst_rate", symbol="ρ_a", source_symbol="ρ_a",
                  meaning="rate of the further events inside an active interval",
                  unit="per hour", lower=0.0, default=3.8, default_origin="source",
                  default_reason="Fig. 3, User 2650: 'ρ_a = 3.8 events/hour'"),
        ParamSpec(name="weekly", symbol="p_w", source_symbol="p_w(t)", kind="vector", lower=0.0,
                  meaning="seven weights, Sunday to Saturday: the share of active intervals "
                          "started on each day of the week (normalised to sum to 1)",
                  default=(0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.0), default_origin="chosen",
                  default_reason="the source shows p_w(t) only as histograms fitted to each user "
                                 "(Fig. 3A) and says that 'active intervals are much more likely "
                                 "during weekdays rather than weekends'; equal weekdays and an empty "
                                 "weekend are the simplest profile of that shape, not the source's values"),
        ParamSpec(name="daily", symbol="p_d", source_symbol="p_d(t)", kind="vector", lower=0.0,
                  meaning="weights of equal divisions of the day, from midnight on (24 numbers "
                          "for hours, 48 for half hours, ...): the share of active intervals "
                          "started in each (normalised to sum to 1)",
                  default=(0.0,) * 9 + (1.0,) * 8 + (0.0,) * 7, default_origin="chosen",
                  default_reason="the source shows p_d(t) only as histograms fitted to each user "
                                 "(Fig. 3B) and expects 'that e-mail users typically send e-mails "
                                 "during the same 8-hour periods of the day'; a flat profile from "
                                 "9:00 to 17:00 is the simplest of that shape, not the source's values"),
        ParamSpec(name="burst_sizes", symbol="p(N_a)", source_symbol="p(N_a)", kind="vector", lower=0.0,
                  meaning="probabilities of 0, 1, 2, ... further events in an active interval "
                          "(normalised to sum to 1)",
                  default=(0.4, 0.4, 0.2), default_origin="chosen",
                  default_reason="the source shows p(N_a) only as histograms fitted to each user "
                                 "(Fig. 3C); the default is the make-up of the five active intervals "
                                 "drawn in its schematic Fig. 1E (N_a = 1, 2, 1, 0, 0), not a fitted value"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0800332105",
        implemented_from="Malmgren, Stouffer, Motter, Amaral, 'A Poissonian explanation for heavy tails "
                         "in e-mail communication', Proc. Natl. Acad. Sci. USA 105, 18153 (2008); read "
                         "as the authors' arXiv version arXiv:0901.0585v1 (6 January 2009, same paper)",
        url="https://arxiv.org/abs/0901.0585", read="full",
        locations="section 'Model': primary non-homogeneous Poisson process with weekly period and rate "
                  "ρ(t) = N_w p_d(t) p_w(t), Eq. [1]; each primary event starts an active interval, a "
                  "homogeneous Poisson process of rate ρ_a with N_a additional events drawn from "
                  "p(N_a), after which the primary process governs again; footnotes to that section "
                  "(N_w assumes little time is spent in active intervals; active intervals do not "
                  "overlap); Fig. 1 (schematic) and Fig. 3 (parameters of four users)",
        notes="Read as the arXiv v1 preprint (the only arXiv version; main text, methods and figure "
              "captions), not the journal text; the Supporting Information was not available and was "
              "not read. The source defines the model for one person with no network, and that is "
              "what is implemented. The source fits p_w, p_d and p(N_a) to each of 394 users' e-mail "
              "records without a functional form and shows them only as figures; the data are not "
              "available, so the defaults for these three are simple profiles of the shape the "
              "source describes and its results for the data (the agreement of the inter-event time "
              "distributions, the p-values of Figs. 4-5) are not reproduced; see REGISTRY_ISSUES "
              "13.C.2. The fitting procedure (simulated annealing over active-interval "
              "configurations) is not part of the model and is not implemented. The rate is taken "
              "as constant within each division of the day, as in the source's binned p_d(t).",
    ),
    analytic=("cascading_poisson_event_rate", "cascading_poisson_interval_cdf"),
    verification=(
        _TC + "test_primary_events_alone_are_a_poisson_process_with_the_weekly_profile",
        _TC + "test_next_event_sampler_inverts_the_integrated_rate",
        _TC + "test_burst_sizes_and_gaps_follow_their_distributions",
        _TC + "test_event_rate_matches_renewal_formula",
        _TC + "test_interval_distribution_matches_exact_mixture",
        _TC + "test_no_primary_event_starts_inside_an_active_interval_or_outside_the_profile",
        _TC + "test_run_continued_past_a_time_limit_has_the_same_law",
    ),
    notes="Time is in hours and starts at midnight at the start of a Sunday. One step is one "
          "event. The process never stops by itself, so a run needs a time limit (168 hours is "
          "one week). The events of a run are returned with their times and whether each started "
          "an active interval. N_w is the number of active intervals per week only when little "
          "time is spent inside them (the source's footnote to Eq. 1): no interval can start while "
          "another lasts, and with the defaults a run has about 14.0 per week, not 15.",
)

SPIKE_CHAIN = ModelSpec(
    id="PM-242", name="Galves–Löcherbach neuron network", engine="E5",
    summary="Each neuron spikes at random with a chance set by the input it has received from "
            "other neurons since its own last spike; a spike wipes that memory.",
    rule=SpikeChainRule(states=("quiet", "spike"), floor="spontaneous", gain="gain", leak="leak"),
    params=(
        ParamSpec(name="spontaneous", symbol="δ", source_symbol="δ",
                  meaning="smallest chance of a spike at a step, whatever the input (the chance of "
                          "a spontaneous spike)",
                  lower=0.0, upper=1.0, default=0.1, default_origin="chosen",
                  default_reason="the source is a mathematical paper and gives no numbers; its "
                                 "condition (2.6) asks for a lower bound δ > 0 on the spiking "
                                 "probability, and 0.1 is an arbitrary value of that kind"),
        ParamSpec(name="gain", symbol="γ", source_symbol="γ",
                  meaning="increase of the chance of a spike per unit of accumulated input "
                          "(the slope of the spiking function, its Lipschitz constant)",
                  lower=0.0, default=0.2, default_origin="chosen",
                  default_reason="the source asks only that the spiking function be Lipschitz with "
                                 "some constant γ (condition 2.5) and gives no function or number; "
                                 "the function used here, linear between δ and 1, and the value 0.2 "
                                 "are the implementers' choice"),
        ParamSpec(name="leak", symbol="g", source_symbol="g_j",
                  meaning="memory kernel g(s) = leak^(s-1): the weight of a spike received s steps "
                          "ago; 1 means no forgetting until the neuron's own next spike",
                  lower=0.0, upper=1.0, default=1.0, default_origin="source",
                  default_reason="Remark 1 and Example 1: 'the choice g_j(t) ≡ 1 is possible' and is "
                                 "the one used in the source's example; the geometric form for "
                                 "values below 1 is the implementers' choice"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s10955-013-0733-9",
        implemented_from="Galves, Löcherbach, 'Infinite systems of interacting chains with memory of "
                         "variable length - a stochastic model for biological neural nets', "
                         "J. Stat. Phys. 151, 896-921 (2013); read as the authors' arXiv version "
                         "arXiv:1212.5505v3 (19 February 2013, same paper)",
        url="https://arxiv.org/abs/1212.5505", read="sections",
        locations="Sections 1-3 in full: definition of the chain, Eqs. (2.1)-(2.5) (last spike time, "
                  "synaptic weights, independent updates given the past, spiking probability "
                  "φ_i(Σ_j W_(j→i) Σ_(s=L..t-1) g_j(t-s) X_s(j), t - L)); conditions (2.6)-(2.9), "
                  "Theorems 1-2, Remark 1, Example 1; Section 3: critical directed Erdős–Rényi "
                  "weights, Eq. (3.13), and Theorem 3 (bound on the covariance of successive "
                  "inter-spike intervals). The proofs (Sections 4-6) were read in part only",
        notes="Read as the arXiv v3 preprint, not the journal text. The source defines a class of "
              "models: the spiking functions φ_i and the kernels g_j are left free, subject to "
              "conditions, and no numerical example is given. Implemented: one member of the class, "
              "with the same φ and g for every neuron, φ depending on the accumulated input only "
              "(as in the source's Section 3 and Theorem 2) and of the form min(1, max(δ, δ + γ u)), "
              "which satisfies (2.5) and, for δ > 0, (2.6); g(s) = leak^(s-1), which is the source's "
              "g ≡ 1 for leak = 1. These forms are the implementers' choice. Not implemented: a "
              "spiking function that also depends on the time since the last spike, neuron-specific "
              "φ_i and g_j, infinitely many neurons, and the perfect simulation of the stationary "
              "chain (Remark 2). The source's chain is stationary over all times; a run here starts "
              "at step 0 with every neuron's memory empty, as if all had just spiked, and "
              "approaches the stationary chain (the source's Corollary 1 gives the loss of memory).",
    ),
    analytic=("spike_chain_driven_rate", "spike_interval_covariance_bound"),
    verification=(
        _TG + "test_spike_probabilities_match_the_definition_evaluated_from_the_history",
        _TG + "test_isolated_neuron_spikes_independently_at_the_floor_rate",
        _TG + "test_driven_neuron_rate_matches_exact_markov_chain",
        _TG + "test_inhibition_never_pushes_the_chance_below_the_floor",
        _TG + "test_interval_covariance_within_bound_of_theorem_3",
    ),
    notes="The network gives the synaptic weights: a link from j to i with weight w adds w to the "
          "input of i when j spikes (1 without weights; negative weights inhibit; an undirected "
          "link acts in both directions). One step updates every neuron once. A run has no end of "
          "its own and stops at the step limit (1000 steps unless set). Inter-spike intervals are "
          "counted between a neuron's own spikes; the start of the run is not counted as a spike.",
)

ACTIVITY_SPECS = (NOVELTY_DECAY, CASCADING_POISSON, SPIKE_CHAIN)
