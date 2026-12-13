"""Specs of the influence graph of cascading outages (PM-129, engine E6) and of
the infection with random transmission delays (PM-016, engine E2), and the
reason why a third model of the same work package, the time-domain cascade
simulation (PM-130), is not implemented.

Kept in a module of its own; :mod:`unde.models.catalogue` lists them with the
others.
"""

from __future__ import annotations

from ..spec import InfluenceGraphRule, ModelSpec, ParamSpec, SourceRef, TransmissionDelayRule

_IG = "tests/verification/test_e6_influence_graph.py::"
_TD = "tests/verification/test_e2_transmission_delay.py::"

INFLUENCE_GRAPH = ModelSpec(
    id="PM-129", name="Influence and interaction graphs", engine="E6",
    summary="Outages of the components of a system (for the source, the lines of a power grid) "
            "that spread in generations along a graph of influences: a link from one component "
            "to another says how likely an outage of the first is followed by an outage of the "
            "second. The graph is not the physical network; it is estimated from many recorded "
            "or simulated cascades, and cascades are then generated on it quickly.",
    rule=InfluenceGraphRule(first="lambda0", later="lambda1"),
    variants={"every-component": InfluenceGraphRule(first="lambda0", later="lambda1",
                                                    trial="every-component")},
    params=(
        ParamSpec(name="lambda0", symbol="λ₀", source_symbol="λ_{i,0}", kind="scalar-or-node-vector",
                  lower=0.0,
                  meaning="propagation rate of the initial outages: the mean number of rounds of "
                          "trials an initial outage makes on the components it influences (one "
                          "value, or one per node)",
                  default=0.92, default_origin="chosen",
                  default_reason="the source's per-component values λ_{i,0} of its large case are "
                                 "shown only as a histogram (Fig. 6) and no overall value is "
                                 "printed; its 6-bus case uses one rate for all generations "
                                 "(Sec. II-B), so the default of lambda1 is used here as well"),
        ParamSpec(name="lambda1", symbol="λ₁₊", source_symbol="λ_{i,1+}", kind="scalar-or-node-vector",
                  lower=0.0,
                  meaning="propagation rate of the outages of generation 1 and later (one value, "
                          "or one per node)",
                  default=0.92, default_origin="chosen",
                  default_reason="Sec. IV-C: 'In the original data the propagation rate was "
                                 "λ̄_{1+} = 0.92', the average over the components of the "
                                 "source's 2896-branch case; the per-component values are shown "
                                 "only as a histogram (Fig. 6), so the average is applied to "
                                 "every component"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1109/TPWRS.2016.2578259",
        implemented_from="Hines, Dobson, Rezaei, 'Cascading power outages propagate locally in an "
                         "influence graph that is not the actual grid topology', IEEE Trans. Power "
                         "Systems 32(2) (2017); the authors' accepted manuscript, arXiv "
                         "1508.01775 in its version of 6 June 2016 ('Accepted for publication at "
                         "the IEEE Transactions on Power Systems'), read from its TeX source",
        url="https://arxiv.org/abs/1508.01775", read="full",
        locations="Sec. II: generations, the offspring distribution f[k|i,m] (Poisson, Eq. 2) and "
                  "the influences g[j|i] (Eq. 3); Sec. II-A: the estimates of λ_{i,m} (Eqs. 4, 5) "
                  "with the worked example, the identities Eqs. 6, 7 and the counters of g "
                  "(Eq. 8); Sec. II-B and Table I: the 6-bus case; Sec. III: the six steps of the "
                  "simulation and the remark that a component fails once; Sec. III-A: the "
                  "2896-branch case; Sec. IV: H (Eq. 14), the expected outages a (Eqs. 15-20) and "
                  "the criticality α_j (Eqs. 21-24); Sec. IV-A to IV-C: the numbers of the two "
                  "cases; Sec. V: the assumptions",
        notes="Read in full from the TeX source of the arXiv version (text, equations, tables, "
              "captions, references); Figs. 3 and 8 (the 6-bus influences) were also read as "
              "images. The publisher's file answered a plain request with HTTP 418. "
              "What is implemented: the simulation of Sec. III on a given influence graph (the "
              "engine), the estimate of the rates and of the influence counters from recorded "
              "cascades of Sec. II-A (unde.engines.e6_influence.estimate_influence_graph, not "
              "reachable from the web interface), and the matrix results of Sec. IV (analytic "
              "functions). The registry files the model under engine E6 without a network of its "
              "own ('static' substrate); here the network is the influence graph itself: its "
              "nodes are the components, not the buses of a grid. "
              "Two readings of one step, both provided. Step 4(b) of Sec. III says that the "
              "outages caused by i are found 'by sampling from g[j|i] κ times. This sampling is "
              "done using Bernoulli trials, such that for each trial {1 ... κ} component j will "
              "fail if g[j|i] > r, where r is a uniformly distributed random number'. The main "
              "rule takes a trial to be one draw from g, marking exactly one component: this is "
              "what the rest of the paper describes (g is defined as the probability that j is "
              "the component that fails 'given ... one outage in generation m + 1', Eq. 3; "
              "Fig. 4: 'Drawing twice from g[j|i=2] results in nodes 1 and 5 failing'; 'the "
              "total number of new child outages may be slightly less than κ'; Sec. V: 'the "
              "draw from f indicates the number of times one should draw from g'), and it makes "
              "the number of outages caused by one outage Poisson, as f is defined (Eq. 2). The "
              "variant 'every-component' takes the quoted sentence by the letter: in each trial "
              "every component j is tested separately against its own random number, so a trial "
              "can mark none or several components and the number caused by one outage has "
              "about twice the Poisson variance. Both give a component the probability "
              "1 - exp(-λ g) of being marked (Eqs. 9, 14), and the results of Sec. IV hold for "
              "both; the cascade sizes differ (on the uniform graph of 2896 components with "
              "λ = 0.92 the probability of 50 or more outages is 0.0509 against 0.0456). Which "
              "one produced the source's Fig. 5 cannot be told from the paper, and its data are "
              "not available to decide; a third reading (one random number per trial shared by "
              "all components) is not provided. See REGISTRY_ISSUES 17.E.1. "
              "Other readings: (1) 'a component cannot fail multiple times (and restoration is "
              "not included in this model)': a mark on a component that is out already, in this "
              "or an earlier generation, is dropped. (2) The estimates use as parents the "
              "outages of generations 0 to M - 1, M being the largest generation index in the "
              "data, which is what makes the identities of Eqs. 6 and 7 hold as printed. "
              "Not reproduced, because the data are not in the paper: every number that depends "
              "on the source's cascade data. The influences g of the 6-bus case are given only "
              "as line widths in Fig. 3 (Table I has the rates), so the expected sizes 5.16 and "
              "below 2.28 and the criticalities 0.021 and 0.022 of Sec. IV-A could not be "
              "recomputed; the cascades of the 2896-branch case come from a power-system "
              "simulator (DCSIMSEP) whose output is not published, so the comparison of cascade "
              "sizes of Fig. 5 (the paper's validation of the model), Figs. 6, 7 and 9, the 83% "
              "share of α_j below 1e-7 and Table II were not attempted. No test asserts any of "
              "these. Table I is consistent with λ = C/P to the two decimals printed, for all "
              "nine lines. "
              "Reproduced: the comparison of Sec. IV-C with 'a simple branching process, with "
              "one initiating outage and 2896 components': probability 0.05 of 50 or more "
              "outages at λ = 0.92, falling by 85% at λ = 0.79, and by 96% for 100 or more. With "
              "one component per trial the uniform influence graph on 2896 components is that "
              "process; its exact values are 0.0509, 84.9% and 96.5% (0.0539, 84.4% and 95.9% "
              "without the limit on the number of components), and the engine agrees with the "
              "exact distribution (see the tests). With the 'every-component' reading the same "
              "graph gives 0.0456 and a fall of 70%. "
              "Misprint found: the numerator of the second term of Eq. 23 has e_i where the "
              "rank-one update gives e_j; with e_j the equation equals the difference of Eqs. 20 "
              "and 20 (tested).",
    ),
    analytic=("influence_matrix", "influence_expected_outages", "influence_criticality",
              "influence_uniform_size_tail", "poisson_branching_size_tail"),
    verification=tuple(_IG + name for name in (
        "test_next_generation_of_one_outage_follows_equation_14",
        "test_expected_cascade_size_on_a_tree_is_equation_20",
        "test_a_component_goes_out_only_once",
        "test_uniform_graph_matches_the_exact_size_distribution",
        "test_simple_branching_numbers_of_the_source",
        "test_estimates_of_the_worked_example_and_the_propagation_identities",
        "test_criticality_equals_the_rank_one_update_formula",
        "test_equation_20_bounds_the_simulated_size_when_components_can_be_reached_twice",
    )),
    notes="Needs no time limit: a run ends with the first generation without a new outage, after "
          "at most one generation per component. The network is the influence graph: a link from "
          "i to j with weight w gives g[j|i] = w / (total weight out of i); without weights all "
          "links out of a component count equally. An undirected network is read as influences "
          "in both directions. The initial nodes are the initial outages (one node chosen at "
          "random by default; the source also uses pairs, its n-2 contingencies). Counters "
          "estimated from cascades can be used as link weights directly. The variant "
          "'every-component' is the other reading of a trial (see the source notes). A single run stores, "
          "for every component, the generation in which it went out (−1 if it stayed in service).",
)

TRANSMISSION_DELAY = ModelSpec(
    id="PM-016", name="Continuous-Time Independent Cascade", engine="E2",
    summary="An infection (a piece of information, a disease) spreads over a network in continuous "
            "time. Each link passes it on after a random delay whose typical length is set by the "
            "link's transmission rate, and a node is infected by whichever of its infected "
            "neighbours reaches it first. Stopping the observation at a time T gives the cascades "
            "from which the source infers the network.",
    rule=TransmissionDelayRule(transmission="transmission", rates="rates", rate_low="alpha_min",
                               rate_high="alpha_max", delta="delta"),
    params=(
        ParamSpec(name="transmission", symbol="", kind="choice",
                  choices=("exponential", "power-law", "rayleigh"),
                  meaning="shape of the delay of a link with rate α: exponential, α exp(−α d); "
                          "power-law, (α/δ)(d/δ)^(−1−α) for d > δ; rayleigh, α d exp(−α d²/2)",
                  default="exponential", default_origin="source",
                  default_reason="Table 1 lists the three models, the exponential first; it is "
                                 "the one the source assumes for its real data (Sec. 4.2: 'We "
                                 "assume an exponential model')"),
        ParamSpec(name="rates", symbol="", kind="choice", choices=("uniform-draw", "edge-weights"),
                  meaning="where the transmission rates come from: uniform-draw gives every "
                          "directed link a rate drawn uniformly between alpha_min and alpha_max, "
                          "once for the network (the same in every run); edge-weights reads each "
                          "link's rate from its weight",
                  default="uniform-draw", default_origin="source",
                  default_reason="Sec. 4.1: 'we generate network G* by drawing transmission rates "
                                 "for edges (j, i) from a uniform distribution', before any "
                                 "cascade is generated"),
        ParamSpec(name="alpha_min", symbol="α min", source_symbol="α_{j,i}", lower=0.0,
                  meaning="smallest transmission rate of the uniform draw",
                  default=0.01, default_origin="source",
                  default_reason="Sec. 4.1: 'For the exponential and Rayleigh models α ∈ [0.01, 1] "
                                 "and for the power law α ∈ [0.01, 2]'"),
        ParamSpec(name="alpha_max", symbol="α max", source_symbol="α_{j,i}", lower=0.0,
                  meaning="largest transmission rate of the uniform draw; equal to alpha_min for "
                          "one rate on every link",
                  default=1.0, default_origin="source",
                  default_reason="Sec. 4.1: 'For the exponential and Rayleigh models α ∈ [0.01, 1] "
                                 "and for the power law α ∈ [0.01, 2]': 1 belongs to the default "
                                 "exponential model; the source uses 2 with the power law"),
        ParamSpec(name="delta", symbol="δ", source_symbol="δ",
                  meaning="shortest possible delay of the power-law model (not used by the other "
                          "two)", default=1.0, default_origin="source",
                  default_reason="Sec. 2: 'Without loss of generality, we consider δ = 1 in the "
                                 "power-law model from now on'"),
    ),
    source=SourceRef(
        registry_source="Gomez-Rodriguez et al. 2011 (ICML, no DOI)",
        implemented_from="Gomez-Rodriguez, Balduzzi, Schölkopf, 'Uncovering the temporal dynamics "
                         "of diffusion networks', Proc. 28th International Conference on Machine "
                         "Learning (ICML 2011); the conference paper from icml.cc (8 pages) and the "
                         "authors' arXiv version 1105.0697 version 1 ('To appear in the 28th "
                         "International Conference on Machine Learning'), the latter read from its "
                         "TeX source",
        url="https://arxiv.org/abs/1105.0697", read="full",
        locations="Sec. 1: the five assumptions; Sec. 2: cascades and the observation window T, "
                  "Table 1 (transmission likelihood, log survival and hazard of the exponential, "
                  "power-law and Rayleigh models), δ = 1, the survival of a node Eq. (1), the "
                  "first-parent rule, the likelihood of a cascade Eqs. (2)-(7), of a set of cascades "
                  "Eq. (8), the inference problem Eq. (9) and the log-likelihood Eq. (10); Sec. 3: "
                  "its properties; Sec. 4.1: the generation of "
                  "synthetic cascades (rates uniform on [0.01, 1] or [0.01, 2], roots uniform at "
                  "random, first infection recorded, horizon T = 10); Sec. 4.2: real data; Sec. 5",
        notes="Read in full: the TeX source of the arXiv version (all sections, Table 1, captions); "
              "the conference file was fetched as well and its text compared with it (the same "
              "paper; the settings quoted here appear in both). The registry row gives no DOI; "
              "the paper is identified by authors, year and venue. "
              "What the catalogue model is: the paper's generative model of diffusion (the "
              "process that produces its synthetic cascades). The paper's subject is the "
              "inference of the network from such cascades (NetRate, a convex programme); that "
              "is not a dynamic on a network and is not implemented as a model. The likelihood "
              "it maximises (Eqs. 7 and 8) is provided as the analytic function cascade_log_likelihood "
              "and used in the tests: the rates that maximise it on cascades generated by the "
              "engine recover the true rates. The name 'continuous-time independent cascade' is "
              "the registry's; the paper says only that, 'as in the independent cascade model', "
              "a node is infected by its first parent. "
              "Choices where the paper is silent: (1) the rates of uniform-draw are drawn by a "
              "generator with a fixed seed when the run is set up, so they belong to the network "
              "and do not change from run to run, as in the source, where the network is "
              "generated before the cascades; on an undirected network each direction of a link "
              "gets its own rate. (2) Several initial nodes are allowed, all infected at time 0; "
              "the source starts every cascade from one root chosen uniformly at random, the "
              "default here. (3) A rate of 0 means the link never transmits (the source: as α "
              "tends to 0 'the expected transmission time becomes arbitrarily long'). "
              "The observation window T of the source is the time limit of a run; the source "
              "uses T = 10. Without it a run continues until no further infection is scheduled. "
              "Not attempted: the published accuracy of the inference (Figs. 1 to 4: precision, "
              "recall and error of the rates on Kronecker and forest-fire networks of 1,024 "
              "nodes and on MemeTracker data); it needs the network generators, the data and "
              "the solver of the source and concerns the inference method. No test asserts it.",
    ),
    analytic=("transmission_survival", "transmission_hazard", "cascade_log_likelihood"),
    verification=tuple(_TD + name for name in (
        "test_delay_of_one_link_follows_table_1",
        "test_first_of_two_infected_parents_wins",
        "test_infection_time_over_two_routes",
        "test_infection_times_are_shortest_paths_of_the_delays",
        "test_rate_estimate_of_a_star_with_observation_window",
        "test_maximum_likelihood_of_equation_8_recovers_the_rates",
    )),
    notes="A run ends by itself when no further infection is scheduled (every node that can be "
          "reached is infected), so no time limit is needed; a time limit T ends it earlier and "
          "is the source's observation window (the source uses T = 10). With the power-law model "
          "and small rates the delays can be astronomically long: set a time limit to see the "
          "part of the cascade that happens in a given window. One step is one infection. Works "
          "on directed and undirected networks. A single run stores every node's infection time "
          "(not-a-number if it was not infected) and the node that infected it.",
)

CASCADES3_SPECS = (INFLUENCE_GRAPH, TRANSMISSION_DELAY)

#: PM-130: the registry's source is a review that gives the model one paragraph
BLOCKED_CASCADES3: dict[str, str] = {
    "PM-130": "Time-domain cascade simulation: the registry's source is a review, Guo, Sun, Su, "
              "Simunovic, 'A review on simulation models of cascading failures in power systems', "
              "iEnergy vol. 2 (December 2023). The publisher's file (IEEE Xplore) answered a plain "
              "request with HTTP 418; the authors' accepted manuscript at OSTI "
              "(osti.gov/biblio/2336649, 20 pages, the same paper) was read instead, from its page "
              "images (the body has no text layer). Its Section 3.1.4 gives the COSMIC model one "
              "paragraph and Table 2 one row: the system is described by hybrid "
              "differential-algebraic equations, the discrete part being the actions of five "
              "protective schemes (over-current, temperature and distance relays, under-voltage "
              "and under-frequency load shedding); loads follow a static 'ZIPE' model; the "
              "equations are solved by the trapezoidal rule. No equation of the machines, the "
              "network or the loads, no relay rule or setting, no parameter value and no test "
              "case is given; the only equations of the review (its Eqs. 1 and 2) belong to "
              "another model. For the model the review points to its references 37 (Song, "
              "Cotilla-Sanchez, Ghanavati, Hines, 'Dynamic modeling of cascading failure in power "
              "systems', IEEE Trans. Power Systems) and 38, which are different papers and not "
              "approved as sources. The rules are not stated in the registry's source, so nothing "
              "was implemented; see REGISTRY_ISSUES 17.E.3.",
}
