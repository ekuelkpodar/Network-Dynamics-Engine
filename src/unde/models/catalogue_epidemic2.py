"""Specifications of non-Markovian contagion (PM-010, engine E1), the
traffic-driven epidemic (PM-101, engine E1) and multi-strain cross-immunity
(PM-266, engine E4).  They are listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ModelSpec,
    OdeRule,
    ParamSpec,
    RenewalContagionRule,
    SourceRef,
    TrafficEpidemicRule,
)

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

TRAFFIC_EPIDEMIC = ModelSpec(
    id="PM-101", name="Traffic-driven epidemic", engine="E1",
    summary="Packets travel through the network along shortest paths, and an infection can pass "
            "from node to node only where a packet passes. The more traffic, the lower the "
            "infection probability at which the infection persists.",
    rule=TrafficEpidemicRule(flow="flow", infection="beta", recovery="mu"),
    params=(
        ParamSpec(name="flow", symbol="λ", meaning="packets created per node and time step: λN "
                  "packets with random origins and destinations appear in every step (λN must be a "
                  "whole number)", unit="packets per node per step", lower=0.0, default=1.0,
                  default_origin="source",
                  default_reason="Figs. 2 and 6 show λ from 0.1 to 10 and Figs. 1 and 3 from 0 to 4; "
                                 "1 lies in the middle of these ranges (the choice is ours)"),
        ParamSpec(name="beta", symbol="β", meaning="probability that a packet sent by an infected "
                  "node infects the node that receives it", lower=0.0, upper=1.0, default=0.15,
                  default_origin="source",
                  default_reason="Fig. 5: 'at fixed β = 0.15'"),
        ParamSpec(name="mu", symbol="μ", meaning="probability per time step that an infected node "
                  "recovers", lower=0.0, upper=1.0, default=1.0, default_origin="source",
                  default_reason="'the recovery rate of infected individuals (we set henceforth "
                                 "µ = 1)'; Methods: 'which we fix to 1 for most of the simulations'"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.0907121106",
        implemented_from="Meloni, Arenas, Moreno, 'Traffic-driven epidemic spreading in finite-size "
                         "scale-free networks', Proc. Natl. Acad. Sci. USA 106, 16897 (2009); read as "
                         "the authors' arXiv version 0909.4279v1 (23 September 2009, same paper)",
        url="https://arxiv.org/abs/0909.4279", read="full",
        locations="Sec. II: creation of p = λN packets per step, shortest-path or greedy routing, "
                  "infection with probability β when a packet travels from an infected node; "
                  "Sec. II.A: Eqs. (1)-(8), the mean-field threshold β_c = <b>/(<b²> λN); Sec. II.B: "
                  "bounded delivery (not implemented); Methods B (routing: 'packets are considered "
                  "non-interacting so that no queues are used') and C (epidemic dynamics); Figs. 1-6 "
                  "with captions",
        notes="Read as the arXiv v1 preprint (the only arXiv version), not the journal text; all nine "
              "pages. Implemented: the case of unbounded delivery with shortest-path routing. The "
              "source states its simulation in a few sentences and leaves these points open; what is "
              "done here: (1) origin and destination of a packet are two different nodes, each "
              "uniform; (2) a packet moves one hop per time step, starting in the step in which it "
              "is created, and leaves when it arrives; (3) among several neighbours that are one hop "
              "closer to the destination one is drawn at random; (4) every packet sent by an "
              "infected node, the last hop to the destination included, infects the receiving node "
              "with probability β, each packet independently; (5) the order of recovery and "
              "infection within a step. The source says 'if at time t node i is infected and a "
              "packet is traveling from node i to one of its neighbors node j, then at the next "
              "time step, node j will be infected with probability β', and that infected nodes "
              "recover at rate µ = 1. With µ = 1 every infected node recovers in every step; here a "
              "node that receives an infecting packet is infected at the next step whatever its "
              "state was. The other order (only a node that was susceptible at the start of the "
              "step can be infected) cannot give more than half of the nodes infected when µ = 1, "
              "while the source's Figs. 1 and 3 show up to 0.9. (6) λN must be a whole number. With "
              "these readings a random scale-free network built for the purpose (1000 nodes, "
              "degree exponent 2.7, mean degree 3.4) gave a threshold between 0.050 and 0.055 at "
              "λ = 1 and between 0.0125 and 0.01375 at λ = 4, against 0.045 and 0.011 from Eq. (8) "
              "with the betweenness computed here, and about 0.045 and 0.011 read from the source's "
              "Fig. 6 for its networks of that kind: the threshold falls as 1/λ and lies 10 to 20% "
              "above the mean-field formula (REGISTRY_ISSUES 13.A). The source does not give a "
              "formula for its betweenness b; here it is the expected number of arrivals of a "
              "packet at a node. Not implemented: greedy routing in a hidden metric space (Figs. 1 "
              "and 2; the networks of that model are not available here), and bounded delivery "
              "(Sec. II.B, Figs. 4-6), whose queue rule the source does not state. The registry "
              "lists 'routing rule' as a key parameter; only shortest-path routing is offered. "
              "Possible slip in the source: its Eq. (8) is said to allow the study of congestion "
              "'substituting (9) in (6)', and the caption of Fig. 6 says congestion marks 'the "
              "value of β above which congestion starts', where λ is meant.",
    ),
    analytic=("traffic_epidemic_betweenness", "traffic_epidemic_threshold"),
    verification=(
        _T + "test_traffic_epidemic_on_two_nodes_is_an_exact_chain[1.0]",
        _T + "test_traffic_epidemic_on_two_nodes_is_an_exact_chain[0.6]",
        _T + "test_packets_received_match_the_expected_flow",
        _T + "test_traffic_epidemic_single_step_infection_probability",
        _T + "test_threshold_follows_eq_8_and_falls_with_the_flow",
    ),
    notes="The network must be connected and undirected. A run needs a time limit; it ends earlier "
          "if no node is infected any more. Time is counted in steps. The steady infected share is "
          "the scalar late_mean_infected_fraction (mean over the second half of the steps run).",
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
              "β = 3(ν + μ) = 4.5 (a guess; it changes panel b by 0.03%) infection does spread "
              "along the line, but the run tried showed the first strain persisting and a broad "
              "low level over the others, not the panel's separate clusters; see REGISTRY_ISSUES "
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

EPIDEMIC2_SPECS: tuple[ModelSpec, ...] = (NON_MARKOVIAN_SIS, TRAFFIC_EPIDEMIC, MULTI_STRAIN)

BLOCKED_EPIDEMIC2: dict[str, str] = {}
