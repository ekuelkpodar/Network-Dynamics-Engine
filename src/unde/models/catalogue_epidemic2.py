"""Specifications of non-Markovian contagion (PM-010, engine E1) and
multi-strain cross-immunity (PM-266, engine E4), and the reason why the
traffic-driven epidemic (PM-101) is not implemented.  They are listed in
:data:`unde.models.catalogue.SPECS` and :data:`unde.models.catalogue.BLOCKED`.
"""

from __future__ import annotations

from ..spec import ModelSpec, OdeRule, ParamSpec, RenewalContagionRule, SourceRef

_T = "tests/verification/test_batch10_epidemic2.py::"

NON_MARKOVIAN_SIS = ModelSpec(
    id="PM-010", name="Non-Markovian contagion", engine="E1",
    summary="An infection that returns to susceptible after recovery, in which an infected node "
            "does not try to infect its neighbours at a steady rate but in bursts or at regular "
            "intervals. With the same average rate, bursts let the infection persist at much "
            "lower infection rates.",
    rule=RenewalContagionRule(infection_rate="beta", shape="alpha", recovery_rate="delta"),
    params=(
        ParamSpec(name="beta", symbol="β", source_symbol="β (τ = β/δ)",
                  meaning="infection rate per link: one over the mean time between two infection "
                          "attempts of an infected node on one link. With δ = 1 it is the effective "
                          "infection rate τ", unit="1/time", lower=0.0),
        ParamSpec(name="alpha", symbol="α", meaning="shape of the Weibull distribution of the time "
                  "between infection attempts: 1 is the exponential distribution (the usual model), "
                  "below 1 attempts come in bursts separated by long pauses, above 1 they are more "
                  "regular", lower=0.0, default=0.5, default_origin="source",
                  default_reason="Figs. 1-3 and 5 use α from 0.5 to 1.5; 0.5 is the smallest, where "
                                 "the effect is largest (the choice among them is ours)"),
        ParamSpec(name="delta", symbol="δ", meaning="curing rate: an infected node is cured after an "
                  "exponential time with mean 1/δ", unit="1/time", lower=0.0, default=1.0,
                  default_origin="source",
                  default_reason="p. 3: 'In all simulations the curing time is exponentially "
                                 "distributed with a mean of 1 (i.e., δ = 1 and τ = β)'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.110.108701",
        implemented_from="Van Mieghem, van de Bovenkamp, 'Non-Markovian Infection Spread Dramatically "
                         "Alters the Susceptible-Infected-Susceptible Epidemic Threshold in Networks', "
                         "Phys. Rev. Lett. 110, 108701 (2013); the published five pages as deposited in "
                         "the repository of Delft University of Technology",
        url="https://repository.tudelft.nl/file/File_be848575-71e8-4acb-a80c-0a43d8307afe", read="full",
        locations="p. 1: the Markovian SIS process (curing rate δ per node, infection rate β per link) "
                  "and Eq. (1); p. 2: the Weibull density Eq. (3), its mean b Γ(1 + 1/α) and the "
                  "condition b = 1/(β Γ(1 + 1/α)) that fixes the mean infection time to 1/β; the "
                  "simulation procedure (the last infected node is re-infected; runs from 10% and "
                  "from 100% infected); Figs. 1-3 with captions (random graph with N = 500, "
                  "scale-free graph with N = 500, grid with N = 484 and L = 924); p. 3: the "
                  "description of attempts and Fig. 4; p. 4: Figs. 5-6, Eq. (4) and the thresholds "
                  "of the grid, τ_c(0.5) ≈ 0.11, τ_c(1) ≈ 0.41, τ_c(1.5) ≈ 0.56",
        notes="Read in full (the publisher's pages from the university repository). The source "
              "describes its process in words and refers to two earlier papers for the simulator, "
              "which were not read. Points it leaves open and what is done here: (1) it says a node "
              "'infects direct neighbors in a time T that is Weibullean' and that 'many short "
              "infection attempts are fired to neighboring nodes'; this is read as a renewal process "
              "per link that starts when the node becomes infected, each waiting time an independent "
              "Weibull draw, and stops at the cure. For α = 1 this is exactly the Markovian process "
              "of the source's first page. (2) 'When only one node is infected, the process "
              "restarts. At the precise moment that the last infected node is cured, that same node "
              "is reinfected': the node starts a new infectious period with a new curing time and "
              "new sequences of attempts. With these readings the published thresholds of the grid "
              "are reproduced (see the tests). The source decides that a run has reached its steady "
              "state by comparing two runs (from 10% and from all nodes infected) after 100 000 "
              "events until their time averages differ by less than 10^-4 in relative terms; here a "
              "run reports the time average over its second half, and the comparison of two starts "
              "is left to the user. Only the Weibull distribution of the source is offered, and "
              "curing is exponential as in the source. The thresholds of Figs. 5 and 6 for the "
              "random and scale-free graphs, and Eq. (4), were not checked. The registry also lists "
              "a temporal network; the source has static networks only. The registry's key "
              "parameters name a recovery waiting-time distribution; in the source recovery is "
              "exponential.",
    ),
    analytic=("renewal_attempt_probability", "renewal_attempts_per_infection",
              "renewal_mean_time_before_attempt", "sis_restart_complete_graph_prevalence"),
    verification=(
        _T + "test_weibull_waiting_times_have_the_mean_and_variance_of_the_source",
        _T + "test_attempts_per_infectious_period_match_renewal_theory[0.5]",
        _T + "test_attempts_per_infectious_period_match_renewal_theory[1.0]",
        _T + "test_attempts_per_infectious_period_match_renewal_theory[1.5]",
        _T + "test_shape_one_is_the_markov_process_on_a_complete_graph",
        _T + "test_grid_thresholds_published_in_the_source",
        _T + "test_grid_prevalence_read_from_figure_3",
    ),
    notes="Time is in units of 1/δ when δ = 1. A run needs a time limit and at least one infected "
          "node at the start. The infection cannot die out: when the last infected node is cured "
          "it is infected again at once, as in the source. The steady infected share is the "
          "scalar late_mean_infected_fraction (time average over the second half of the run).",
)

MULTI_STRAIN = ModelSpec(
    id="PM-266", name="Multi-strain cross-immunity", engine="E4",
    summary="Many strains of one pathogen circulate in a well-mixed population. Strains stand in a "
            "line; an infection gives immunity to nearby strains too, and mutation moves infection "
            "to the neighbouring strain. Strains then appear in clusters that replace one another.",
    rule=OdeRule(system="multi-strain", variables=("S", "I")),
    params=(
        ParamSpec(name="strains", symbol="n", meaning="number of strains, arranged in a line",
                  lower=1.0, default=100.0, default_origin="source",
                  default_reason="'Our formulation allows us to consider 100 strains, arranged in a "
                                 "line' (Figs. 1 and 2)"),
        ParamSpec(name="beta", symbol="β", meaning="transmission rate, the same for every strain",
                  unit="1/year", lower=0.0, default=156.0, default_origin="source",
                  default_reason="Fig. 2 caption: β = 3ν, with ν = 52 in panel b (short infection)"),
        ParamSpec(name="nu", symbol="ν", meaning="recovery rate: one over the mean time a host is "
                  "infectious", unit="1/year", lower=0.0, default=52.0, default_origin="source",
                  default_reason="Fig. 2 caption, panel b: ν = 52 (an infection of one week)"),
        ParamSpec(name="mu", symbol="μ", meaning="birth rate and death rate of hosts", unit="1/year",
                  lower=0.0, default=0.0125, default_origin="source",
                  default_reason="Fig. 2 caption, panel b: μ = 1/80"),
        ParamSpec(name="m", symbol="m", meaning="mutation rate: rate at which infections with one "
                  "strain turn into infections with each neighbouring strain", unit="1/year",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="Fig. 2 caption, panel b: m = 0.1"),
        ParamSpec(name="d", symbol="d", meaning="width of cross-immunity along the line of strains: "
                  "an infection with strain j gives immunity to strain i with probability "
                  "exp(-((i - j)/d)²). 0 means immunity to the infecting strain only",
                  unit="strains", lower=0.0, default=10.0, default_origin="source",
                  default_reason="Fig. 2 caption: d = 10"),
        ParamSpec(name="first_strain", symbol="", meaning="the strain that some hosts are infectious "
                  "with at the start (1 is one end of the line)", lower=1.0, default=1.0,
                  default_origin="chosen",
                  default_reason="the source does not give the start of the runs of Fig. 2; for its "
                                 "two-dimensional example it says 'the system is started with some "
                                 "hosts infectious with the strain in the front-left corner', and "
                                 "in Fig. 2 the first cluster is near the low end of the line"),
        ParamSpec(name="initial_infectious", symbol="", meaning="share of hosts infectious with the "
                  "first strain at the start; everybody is susceptible to every strain",
                  lower=0.0, upper=1.0, default=1e-6, default_origin="chosen",
                  default_reason="the source says only 'some hosts'; one host in a million. It "
                                 "shifts the time of the first cluster and not what follows"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.252512799",
        implemented_from="Gog, Grenfell, 'Dynamics and selection of many-strain pathogens', Proc. Natl. "
                         "Acad. Sci. USA 99, 17209-17214 (2002); the published article as held by "
                         "PubMed Central (PMC139294)",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC139294/", read="sections",
        locations="'Derivation of the Model': Eqs. 1-2 (dI_i/dt = β_i S_i I_i - ν_i I_i - μ I_i, "
                  "dS_i/dt = μ - Σ_j β_j S_i σ_ij I_j - μ S_i); Fig. 1 (σ_ij = exp(-((i - j)/d)²), "
                  "mutation to adjacent strains); Fig. 2 with caption (parameter values); Fig. 3 "
                  "with caption; appendix 'Wave Speeds': Eqs. 3-8 (the line of strains with "
                  "mutation term m (I_(i-1) - 2 I_i + I_(i+1)), linearisation about S_i = 1, "
                  "C_min); caption of Fig. 4",
        notes="How it was read: the eight displayed equations and the four figures were fetched as "
              "images from PubMed Central and read directly. The running text could not be "
              "downloaded (PubMed Central and the publisher answered a plain request with an "
              "automated-access check); it was read through a fetch tool that returns the page's "
              "content restated by a language model, with short quotations. The sections "
              "'Derivation of the Model' and 'Wave Speeds' and all captions were gone through "
              "sentence by sentence in that way; the introduction, the discussion of the results "
              "and the two-dimensional example were seen only in summary. The equations are the "
              "source's; what it leaves open for its Fig. 2 and what is done here: (1) the ends of "
              "the line: a strain at an end mutates only to its one neighbour, so mutation removes "
              "no infection; (2) the start: all hosts susceptible to every strain and a small "
              "share infectious with strain 1 (both are parameters). The variables are shares of "
              "the population: the source calls them numbers of people, and its appendix "
              "linearises about S_i = 1. With the defaults (panel b of Fig. 2) the run shows the "
              "figure's pattern: one cluster at a time, a new one about every 0.73 years and 17 "
              "strains further on. Not reproduced: panel a of Fig. 2. Its caption gives μ = 1, "
              "ν = 0.5 and β = 3ν = 1.5, for which β = ν + μ and no strain can grow from a "
              "susceptible population, while the panel shows infectious shares up to 0.6. With "
              "β = 3(ν + μ) = 4.5 (a guess; it changes panel b by 0.03%) clusters do appear one "
              "after another and persist side by side, as the panel shows; see REGISTRY_ISSUES "
              "13.A. Not implemented: the two-dimensional strain space of Fig. 4 (its distance "
              "between strains and its details were not read in the original wording), strains "
              "with different β_i and ν_i, and other cross-immunity matrices. The registry lists "
              "a static network as substrate; the source has a well-mixed host population and a "
              "line of strains, so the model runs without a network. The registry's 'mutation "
              "rate' and 'cross-immunity kernel' are m and σ.",
    ),
    analytic=("strain_wave_speed", "strain_endemic_state"),
    verification=(
        _T + "test_strain_equations_match_an_independent_integration",
        _T + "test_single_strain_settles_on_its_endemic_state",
        _T + "test_mutation_and_cross_immunity_matrices",
        _T + "test_wave_speed_formula_and_figure_3a",
        _T + "test_drift_speed_without_cross_immunity_matches_the_linear_speed[0.1]",
        _T + "test_drift_speed_without_cross_immunity_matches_the_linear_speed[2.0]",
        _T + "test_short_infection_gives_one_cluster_at_a_time_as_in_figure_2b",
    ),
    notes="Runs without a network. Time is in years with the default values. The series are the "
          "total infectious share, the mean strain (weighted by infectious share), the strain with "
          "the most infections, its infectious share and the susceptible share averaged over "
          "strains. Initial values, if given, are the n susceptible shares followed by the n "
          "infectious shares. There is no randomness.",
)

EPIDEMIC2_SPECS: tuple[ModelSpec, ...] = (NON_MARKOVIAN_SIS, MULTI_STRAIN)

BLOCKED_EPIDEMIC2: dict[str, str] = {}
