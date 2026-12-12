"""Specifications of the Bouchaud trap model (PM-286, engine E1), the
Jain-Krishna autocatalytic network (PM-210, engine E12) and the Tangled
Nature model (PM-209, engine E12).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    CatalyticNetworkRule,
    ModelSpec,
    ParamSpec,
    SourceRef,
    TangledNatureRule,
    TrapHoppingRule,
)

_T = "tests/verification/test_batch11_evolution.py::"

TRAP_MODEL = ModelSpec(
    id="PM-286", name="Bouchaud trap model", engine="E1",
    summary="A system hops between metastable states (traps) whose lifetimes have a power-law "
            "distribution; when the mean lifetime is infinite the deepest trap met so far lasts about "
            "as long as the time waited, so the system ages.",
    rule=TrapHoppingRule(states="states", exponent="x", shortest="tau0", waiting_time="t_w"),
    params=(
        ParamSpec(name="states", symbol="S", lower=2.0,
                  meaning="number of metastable states (traps) of the subsystem",
                  default=1_000_000.0, default_origin="chosen",
                  default_reason="the source gives no number. Chosen large so that the longest "
                                 "lifetime available, about τ0 S^(1/x) (source, after Eq. 5), is far "
                                 "above the default waiting time: the 'short waiting times' regime "
                                 "(case A) in which aging is seen"),
        ParamSpec(name="x", symbol="x", lower=0.0,
                  meaning="exponent of the lifetime distribution, ψ(τ) = x τ0^x τ^-(1+x) for τ >= τ0; "
                          "in the source a temperature-dependent number, T/Tg in the Random Energy "
                          "Model. Below 1 the mean lifetime is infinite (aging); above 1 it is finite",
                  default=0.76, default_origin="source",
                  default_reason="Fig. 2 and the text above it: 'For T = 0.6 Tg, we find x = 0.76 and "
                                 "γ = 0.062' (fit to a spin-glass experiment; the figure's own label "
                                 "reads x = 0.7645)"),
        ParamSpec(name="tau0", symbol="τ0", lower=0.0, unit="time",
                  meaning="microscopic time: the shortest lifetime of a trap",
                  default=1.0, default_origin="chosen",
                  default_reason="sets the unit of time; the source gives no value"),
        ParamSpec(name="t_w", symbol="t_w", lower=0.0, unit="time",
                  meaning="waiting time: the moment at which the run notes the trap the system is "
                          "in, to report how long afterwards that trap is left. It does not change "
                          "the hopping",
                  default=1000.0, default_origin="chosen",
                  default_reason="the source's value is 31.3 minutes (Fig. 2) with a microscopic τ0 it "
                                 "does not state, so no ratio t_w/τ0 can be taken from it. Chosen so "
                                 "that τ0 << t_w << τ0 S^(1/x) with the other defaults"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1051/jp1:1992238",
        implemented_from="J. P. Bouchaud, 'Weak ergodicity breaking and aging in disordered systems', "
                         "J. Phys. I France 2, 1705-1713 (1992); the published article as deposited "
                         "on HAL (jpa-00246652, a scan of the journal pages), all nine pages",
        url="https://hal.science/jpa-00246652/document", read="full",
        locations="Eq. (1): density of free energies, exponential with the temperature-dependent "
                  "number x; Eq. (2): ψ(τ) = κ τ0^x τ^-(1+x) from τ = τ0 exp(ΔE/T); p. 1706: 'the "
                  "dynamics between the traps is very fast'; p. 1708: each subsystem has S states; "
                  "Eqs. (5)-(7): the longest lifetime available τ0 S^(1/x), and τ_max ≈ t_w for "
                  "x < 1; p. 1709: 'In the simple case where all states are equally accessible'; "
                  "Eq. (8): P(τ, t_w); Eq. (9): 'a simple exponential decay from single states'; "
                  "remark i) on p. 1710: 'the hopping rate from one state to another is determined "
                  "by the starting state'; Eqs. (13)-(15): long waiting times. Read but not "
                  "implemented: Eqs. (9)-(12), the magnetisation and its probability p, and the "
                  "fit of Fig. 2",
        notes="The source is a phenomenological argument, not a simulation: it states the ingredients "
              "of the model and derives scaling forms from them; it reports no simulation and no "
              "parameter values other than the fit of Fig. 2. What is implemented is the process "
              "those ingredients define in the 'simple case' it names: S traps with fixed lifetimes "
              "drawn from Eq. (2), exponential stays, every other trap equally likely as the next. "
              "There is no network: the registry's claim of a static network is not something the "
              "source defines (it says only that the 'geometry' of phase space would change a "
              "slowly varying function). The registry's key parameters, trap-depth distribution and "
              "temperature, enter through x alone, as in the source. Left open by the source, and "
              "what is done: (1) the starting state; a trap picked uniformly at random (a quench "
              "from high temperature). (2) Whether a hop can return to the trap it leaves; here it "
              "goes to one of the other S - 1 traps (for large S this makes no difference). (3) "
              "The normalisation κ of Eq. (2); taken as x, with ψ = 0 below τ0. One run is one "
              "subsystem. Reproduced: the aging results. τ_max is of the order of t_w (Eq. 7); the "
              "lifetime of the trap occupied at t_w has a law that depends on τ/t_w only and falls "
              "as τ^-x for τ << t_w (Eq. 8); the share of systems still in that trap a time t later "
              "depends on t/t_w only and starts as 1 - const (t/t_w)^(1-x), the stretched form of "
              "Eq. (11); with few traps the time shares are proportional to τ (the ergodic result). "
              "NOT implemented, because the literal reading does not reproduce it: the "
              "magnetisation of Eqs. (9)-(12). The source lets the magnetisation relax with "
              "probability p 'when leaving a τ-trap, rather than continue aging among magnetized "
              "states', and derives m(t) = m0 exp[-γ/(1-x) (t/t_w)^(1-x)] for t << t_w and "
              "(t/t_w)^-γ for t >> t_w with γ = p Γ(x)/A, fitted as γ = 0.062 at x = 0.76. Read "
              "literally (every hop out of a trap relaxes the magnetisation with probability p) "
              "this was simulated: once a system leaves the trap it occupied at t_w it makes many "
              "hops through short-lived traps and relaxes almost at once, so m(t) is close to the "
              "share still in that trap for any p that is not tiny. Measured with x = 0.76, "
              "p = 1/3, t_w = 10^4 τ0, 4000 systems: m/m0 = 0.79, 0.54, 0.24, 0.055 at "
              "t/t_w = 0.01, 0.1, 1, 10, against 0.87, 0.79, 0.68, 0.55 from the source's Eq. (10) "
              "with constant G and its γ. The long-time decay of this process is (t/t_w)^-x, not "
              "(t/t_w)^-γ. The source's derivation counts only departures from the trap held since "
              "the field was cut and then treats the system as aged again; which hops count as "
              "'leaving a τ-trap' it does not say at the level of single hops. Choosing a rule to "
              "fit Eq. (12) would be guessing (REGISTRY_ISSUES 14.D.1), so the model has no "
              "magnetisation and no parameter p. Misprint: Eq. (8) is printed with "
              "A = ∫ r(u) u^-x du as a factor, while normalising P(τ, t_w) needs 1/A (and "
              "γ = p Γ(x)/A below Eq. (11) uses it that way). With the 'simple step' r the source "
              "assumes, 1/A = 1 - x; the exact value for this process, in the limit "
              "τ0 << t_w << τ0 S^(1/x), is sin(πx)/(π Γ(x)) (from the renewal theorem for "
              "infinite-mean waiting times; not in the source), which is what the simulation "
              "gives. Corrections to the scaling forms fall only as (τ0/t_w)^(1-x), slowly when x "
              "is close to 1.",
    ),
    analytic=("trap_stay_probability", "trap_persistence", "trap_occupation_prefactor",
              "trap_lifetime_share", "trap_equilibrium_weights"),
    verification=(
        _T + "test_trap_lifetimes_follow_eq_2",
        _T + "test_trap_first_stay_matches_the_exact_integral",
        _T + "test_trap_time_shares_are_proportional_to_lifetimes",
        _T + "test_trap_persistence_depends_on_the_ratio_of_times_only",
        _T + "test_trap_occupied_lifetime_has_the_exponent_of_eq_8",
    ),
)

CATALYTIC_NETWORK = ModelSpec(
    id="PM-210", name="Jain–Krishna autocatalytic network", engine="E12",
    summary="Species catalyse each other along a directed graph; at every step one of the least "
            "populated species is replaced by a new one with random links. An autocatalytic set "
            "appears by chance, cannot be destroyed while it does not span the graph, and grows.",
    rule=CatalyticNetworkRule(species="s", links_per_node="m", selection="selection"),
    params=(
        ParamSpec(name="s", symbol="s", lower=2.0, upper=2000.0,
                  meaning="number of species (nodes of the graph); it stays fixed",
                  default=100.0, default_origin="source",
                  default_reason="Figs. 1-3: 'three runs with s = 100'; the source also uses 50 and 150"),
        ParamSpec(name="m", symbol="m", lower=0.0,
                  meaning="mean number of links into (and out of) a species in a random graph: each "
                          "possible link is present with the catalytic probability p = m / (s - 1)",
                  default=0.25, default_origin="source",
                  default_reason="Figs. 2 and 3: 's = 100, m = 0.25' (Fig. 1 also shows 0.12 and 0.6; "
                                 "the source studied m from 0.05 to 2.0)"),
        ParamSpec(name="selection", symbol="", kind="choice", choices=("least-fit", "random"),
                  meaning="which species is replaced: one of the least fit (the model), or any species "
                          "(the source's 'random run', its comparison case)",
                  default="least-fit", default_origin="source",
                  default_reason="'The mutating node at any n is taken to be the one with the least "
                                 "fitness'; the random run is the lower curve of Figs. 2 and 3"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.81.5684",
        implemented_from="S. Jain and S. Krishna, 'Autocatalytic Sets and the Growth of Complexity in "
                         "an Evolutionary Model', Phys. Rev. Lett. 81, 5684 (1998); read as the "
                         "authors' arXiv version adap-org/9809003v1 (same paper), all of it "
                         "(13 pages with the four figures)",
        url="https://arxiv.org/abs/adap-org/9809003", read="full",
        locations="pp. 2-3: the adjacency matrix C (c_ij = 1 for a link from j to i, no self-links), "
                  "the initial random graph with probability p, m = p(s - 1), the graph update "
                  "(all links of the mutating node replaced with the same probability p), Eqs. (1) "
                  "and (2) for the populations, the attractor X_i as fitness, the mutating node "
                  "'picked randomly from the set of least fit nodes'; p. 4: parameter ranges and the "
                  "'random run'; p. 5: the attractor is an eigenvector of C for the eigenvalue λ1 "
                  "of largest real part; statements (i)-(iv) on autocatalytic sets; p. 6: without "
                  "cycles y_i grows as t^r, r the length of the longest path ending at i; pp. 6-7: "
                  "n1, n2, λ1 non-decreasing while s1 < s, the time scales τ_g ~ s/m and "
                  "τ_a ~ s/m^2; p. 8: the probability that a random graph is an autocatalytic set; "
                  "Figs. 1-4",
        notes="The model builds and changes its own graph, so it takes no input network (the "
              "registry lists static and adaptive networks). One step is one graph update. The "
              "attractor of Eq. (2) is computed exactly from the strongly connected parts of the "
              "graph instead of by integrating the equations. Left open by the source, and what is "
              "done: the populations from which Eq. (2) is started before each update are not "
              "given. The source says that 'for the cases that have arisen in our simulations, the "
              "set of least fit nodes depends only on the graph'; that holds whenever some species "
              "has X = 0, and then nothing needs choosing. When every species has a positive share "
              "and λ1 is degenerate (a graph without links; several separate cycles that together "
              "reach every species), the smallest X does depend on the start; here Eq. (2) is "
              "always started from equal populations. With that reading the source's results are "
              "reproduced: λ1 = 0 until a cycle forms, then λ1 >= 1 and never decreases while the "
              "dominant set does not span the graph, the set grows until it spans the graph, and "
              "links rise several-fold; without selection the number of links stays at m s. "
              "Measured with s = 100, m = 0.25 over 30 runs of 7000 updates: first cycle after "
              "1026 ± 239 updates on average (the source's order of magnitude s/m^2 is 1600, its "
              "own run 1643); from there to spanning the graph 1620 updates on average in the 29 "
              "runs that got there (the source's run: 946; its rate Δs1 ~ p s1 Δn summed from a "
              "2-cycle to s gives 1654). After the set has spanned the graph it was destroyed "
              "completely (λ1 back to 0) at some later time in 3 of 6 runs; the source says this "
              "can happen 'for very small m' and its own m = 0.25 run comes down to λ1 = 1. Fig. 4 "
              "of the source is labelled ln(m) with points from about -6.2 to -1.4, that is m "
              "from 0.002 to 0.25, while the text gives the range studied as m from 0.05 to 2.0; "
              "the figure was not reproduced. Equal growth rates of two parts of the graph "
              "are recognised with a relative tolerance of 1e-9, and equal shares likewise.",
    ),
    analytic=("catalytic_random_graph_links", "catalytic_set_probability", "catalytic_time_scales"),
    verification=(
        _T + "test_attractor_matches_integration_of_eq_2",
        _T + "test_attractor_examples_stated_in_the_source",
        _T + "test_autocatalytic_set_statements_i_to_iv",
        _T + "test_three_species_chain_matches_exact_enumeration",
        _T + "test_random_run_keeps_a_random_graph",
        _T + "test_eigenvalue_never_falls_while_the_set_does_not_span",
        _T + "test_set_appears_grows_and_spans_the_graph",
    ),
)

TANGLED_NATURE = ModelSpec(
    id="PM-209", name="Tangled Nature", engine="E12",
    summary="Individuals with a genome of two-valued genes reproduce with a probability that depends "
            "on which other genomes are present, mutate and die. The population settles into long "
            "quiet periods with a few highly occupied genomes, broken by short hectic rearrangements.",
    rule=TangledNatureRule(genes="L", crowding="mu", kill="p_kill", mutation="p_mut",
                           coupling_range="c", coupled_share="theta", initial_population="N0"),
    params=(
        ParamSpec(name="L", symbol="L", lower=1.0, upper=60.0,
                  meaning="number of genes of a genome; each gene is +1 or -1, so there are 2^L "
                          "positions in genome space",
                  default=20.0, default_origin="source", default_reason="Fig. 3 caption: L = 20"),
        ParamSpec(name="mu", symbol="μ", lower=0.0,
                  meaning="cost of crowding: the term -μN in the weight function H; it sets the "
                          "population the environment can carry",
                  default=0.1375, default_origin="source", default_reason="Fig. 3 caption: μ = 0.1375"),
        ParamSpec(name="p_kill", symbol="p_kill", lower=0.0, upper=1.0,
                  meaning="probability that the individual picked in a time step is removed",
                  default=0.2, default_origin="source", default_reason="Fig. 3 caption: p_kill = 0.2"),
        ParamSpec(name="p_mut", symbol="p_mut", lower=0.0, upper=1.0,
                  meaning="probability that a gene changes sign when an individual is copied",
                  default=0.01, default_origin="source",
                  default_reason="Fig. 3 caption: p_mutate = 0.01"),
        ParamSpec(name="c", symbol="c", lower=0.0,
                  meaning="range of the coupling strengths: every component of a non-zero coupling "
                          "is uniform on [-c, c]",
                  default=100.0, default_origin="source", default_reason="Fig. 3 caption: c = 100"),
        ParamSpec(name="theta", symbol="Θ", lower=0.0, upper=1.0,
                  meaning="probability that two positions in genome space are coupled",
                  default=0.25, default_origin="source", default_reason="Fig. 3 caption: θ = 0.25"),
        ParamSpec(name="N0", symbol="N(0)", lower=1.0,
                  meaning="number of individuals at the start, all at one randomly chosen position",
                  default=500.0, default_origin="source",
                  default_reason="Fig. 2 caption: 'initialised at time t = 0 with 500 identical "
                                 "individuals'"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1006/jtbi.2002.2530",
        implemented_from="K. Christensen, S. A. di Collobiano, M. Hall and H. J. Jensen, 'Tangled "
                         "Nature: a model of evolutionary ecology', J. Theor. Biol. 216, 73 (2002); "
                         "read as the authors' arXiv version cond-mat/0104116v1 (headed 'Preprint "
                         "version of the J of Theo. bio. paper'), all of it (TeX source and the "
                         "figures of the PDF)",
        url="https://arxiv.org/abs/cond-mat/0104116", read="full",
        locations="Sec. 'Definition of the Model': genomes S = (S_1..S_L), S_i = ±1; Eqs. (1)-(2): "
                  "H = (1/N) Σ_S n(S) Σ_i J_i(S^α, S) S_i^α S_i - μN; couplings non-zero with "
                  "probability Θ, 'random and uniform on the interval [-c, c]', J^ab ≠ J^ba, "
                  "J(S, S) = 0; Eq. (3): p_off = exp(H)/(1 + exp(H)); 'Mutation', 'Annihilation' "
                  "and 'Time Step' (one annihilation attempt followed by one reproduction attempt; "
                  "a generation is N/p_kill time steps); Eq. (4) and the stationary condition "
                  "p_off = p_kill; 'Initiation': N* = ln((1 - p_kill)/p_kill)/μ; Figs. 2-5 and "
                  "their captions (parameter values)",
        notes="Asexual reproduction only. The source treats sexual reproduction and a mixed "
              "population 'briefly' and defers their details to a later paper; they are not "
              "implemented. There is no network: the registry's 'adaptive' substrate is the "
              "occupied part of genome space, which the model produces. One step of the engine is "
              "one generation. Left open by the source, and the reading used (the most literal "
              "one): (1) J(S^a, S^b) has one component per gene; each component is taken as an "
              "independent uniform number on [-c, c]. (2) 'This coupling is non-zero with "
              "probability Θ' is one draw per pair of positions; the two directions of a coupled "
              "pair are drawn separately. (3) Reproduction 'with a probability per time unit "
              "proportional to' p_off is taken as probability p_off in the reproduction attempt of "
              "a time step. (4) Each gene of each of the two copies mutates with probability "
              "p_mut. (5) The individual of the annihilation attempt and the one of the "
              "reproduction attempt are picked independently, uniformly from the population at "
              "that moment, and N in H is the population at that moment. With this reading the "
              "central result is reproduced: with the parameters of Fig. 3 the population "
              "alternates between quiet periods of about 1300 to 2100 individuals with small "
              "fluctuations and hectic periods in which it swings between about 300 and 1700 "
              "(Fig. 3 shows about 2000 and 500 to 1700); a trial of 500,000 generations, the "
              "length of Fig. 3, had hectic stretches of 70,000 generations and quiet periods of "
              "65,000 and more than 280,000 generations, at about 1550 and 2100 individuals. A "
              "second reading of (1), one number used for all genes of a pair, was tried: the "
              "population then stays near 4000, twice that of Fig. 3, with one brief collapse in "
              "30,000 generations; (1) is therefore read as above, which is also the reading "
              "closest to the notation J_i. Not in the source: with its parameters about 1 run in "
              "100 dies out within the first ten generations (5 of 400), because the starting "
              "population of 500 first falls to about N* = 10 before mutants with helpful "
              "couplings appear. Not checked: the exponents of the lifetime distributions of "
              "Fig. 5 (-2.3 and -1.8), for which the source does not say how a quiet period is "
              "delimited. The couplings are a fixed pseudo-random function of the run's seed and "
              "the two genomes, computed when first needed: the full table (2^L x 2^L x L numbers) "
              "cannot be stored. Limits of this implementation: at most 8192 positions occupied at "
              "once and 2,000,000 individuals; beyond that a run ends with 'size-limit'.",
    ),
    analytic=("tangled_single_position_population", "tangled_reproduction_probability"),
    verification=(
        _T + "test_tangled_couplings_have_the_stated_distribution",
        _T + "test_tangled_single_position_matches_the_exact_chain",
        _T + "test_tangled_two_positions_match_the_exact_chain",
        _T + "test_tangled_births_balance_deaths",
        _T + "test_tangled_population_alternates_between_quiet_and_hectic",
    ),
)

EVOLUTION_SPECS = (TRAP_MODEL, CATALYTIC_NETWORK, TANGLED_NATURE)
