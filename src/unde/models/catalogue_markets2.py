"""Specs of the second markets package: the connections model of network
formation (PM-271, engine E12), the job-contact network (PM-317, engine E1)
and rate control by congestion prices (PM-200, engine E4).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.  (The first markets package is :mod:`unde.models.catalogue_markets`.)
"""

from __future__ import annotations

from ..spec import AgentRule, JobContactRule, ModelSpec, OdeRule, ParamSpec, SourceRef

_C = "tests/verification/test_e12_connections_model.py::"
_J = "tests/verification/test_e1_job_contact.py::"
_R = "tests/verification/test_e4_rate_control.py::"

CONNECTIONS = ModelSpec(
    id="PM-271", name="Connections model of network formation", engine="E12",
    summary="People keep a link when it is worth its cost. A link gives access to the person at "
            "its other end and, at a discount, to everybody that person can reach; it costs each "
            "of its two ends a fixed amount. A link needs the consent of both, and either can drop "
            "it. The model asks which networks no one wants to change, and shows that they are "
            "often not the ones that would be best for all together: with cheap links everybody "
            "links to everybody, with dear links a star would be best but its centre will not "
            "keep it.",
    rule=AgentRule(model="pairwise-link-formation"),
    params=(
        ParamSpec(name="delta", symbol="δ", lower=0.0, upper=1.0, default=0.9, default_origin="source",
                  default_reason="Example 1 (Sec. 3.1.2): 'If c = 1 and δ = 0.9', the one numerical "
                                 "case of the connections model in the source",
                  meaning="what a player one more link away is worth, as a share: a player at "
                          "distance t (links on the shortest path) is worth δ^t. Strictly between "
                          "0 and 1"),
        ParamSpec(name="cost", symbol="c", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Example 1 (Sec. 3.1.2): 'If c = 1 and δ = 0.9'. This is the range "
                                 "c > δ of Proposition 2(iv), in which a link to a player who brings "
                                 "nobody else is not worth its cost: from a network without links "
                                 "nothing forms",
                  meaning="what each of its two players pays for a link"),
        ParamSpec(name="reach", symbol="D", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="0 is the connections model itself; a positive value is the "
                                 "'truncated connections model' of the same section, for which the "
                                 "source gives no number except the case D = 2 of Proposition 3",
                  meaning="largest distance at which a player is still worth something (a whole "
                          "number); 0: no bound"),
        ParamSpec(name="order", symbol="", kind="choice", choices=("sweep", "random"), default="sweep",
                  default_origin="chosen",
                  default_reason="not in the source, which defines stable networks and no process "
                                 "(Sec. 2.3: 'we have not formally modeled the procedure through "
                                 "which a graph is formed'). 'sweep' makes a run deterministic, as "
                                 "the registry describes the model",
                  meaning="which pair of players is looked at in a step: 'sweep' goes through all "
                          "pairs in a fixed order, again and again; 'random' draws a pair with "
                          "equal chances. Where several stable networks exist, the one a run ends "
                          "in depends on this order and on the starting network"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1006/jeth.1996.0108",
        implemented_from="Jackson, Wolinsky, 'A Strategic Model of Social and Economic Networks', "
                         "Journal of Economic Theory 71, 44-74 (1996): the journal's pages (article "
                         "no. 0108), read from a copy kept on a course page of Carnegie Mellon "
                         "University's mathematics department",
        url="https://www.math.cmu.edu/~af1p/Teaching/INFONET/Papers/NetworkGrowth/jackson-wolinsky.pdf",
        read="sections",
        locations="Sec. 2.1-2.3: graphs, value and allocation, pairwise stability and 'defeated'; "
                  "Sec. 3.1: the utility of the connections model, the symmetric case, "
                  "Proposition 1 with its proof, Proposition 2 with its proof and remarks, "
                  "Example 1 and Fig. 1 (the 'tetrahedron', 16 players), the truncated model and "
                  "Proposition 3; Sec. 3.1.3 (side payments, Examples 2 and 3); Sec. 5 "
                  "(discussion of the stability notion)",
        notes="Read: Secs. 1, 2, 3.1 (all of it) and 5 in full, Sec. 3.2 (the co-author model) up "
              "to the proof of Proposition 4. Not read: Sec. 4 (the general model, Theorems 1-4) "
              "and the appendix. The source has no process in time. It defines each player's "
              "utility, when one network 'is defeated by' another that differs in one link, and "
              "calls a network pairwise stable when nothing defeats it; it says that it has 'not "
              "formally modeled the procedure through which a graph is formed' and that pairwise "
              "stability 'is not dependent on any particular formation process'. The registry "
              "describes agents that add or cut links in discrete time, deterministically. What "
              "is implemented: the utility of Sec. 3.1 (symmetric case), the 'defeated by' "
              "relation of Sec. 2.3 exactly as defined (a link is cut when one of its players "
              "strictly gains; added when one strictly gains and the other does not lose), and a "
              "run that applies it to one pair of players per step until no pair is left to "
              "change. The order of the pairs is the implementers' (parameter 'order'); nothing "
              "the tests assert depends on it except where the source says the stable network is "
              "unique. A run that ends by itself has reached a pairwise stable network; the "
              "source does not say that a run must end, and none of the runs made here failed to "
              "(REGISTRY_ISSUES 18.E.1). Not implemented: unequal values w_ij and costs c_ij "
              "(the general form of the utility), side payments and the allocation rules of "
              "Secs. 3.1.3 and 4, and the co-author model of Sec. 3.2. The source's w_ii, a "
              "constant added to every utility, is left out (the symmetric model sets it aside: "
              "the text prints 'w_ii = 1 for all j ≠ i and w_ij = 0', the indices exchanged; the "
              "proofs use w_ij = 1 and w_ii = 0).",
    ),
    analytic=("connections_utilities", "connections_link_gain", "connections_defeating_changes",
              "connections_efficient_network", "connections_distance_counts"),
    verification=(
        _C + "test_utilities_of_star_line_and_circle_by_hand",
        _C + "test_tetrahedron_of_example_1",
        _C + "test_proposition_1_by_listing_every_network",
        _C + "test_proposition_2_by_listing_every_network",
        _C + "test_four_players_line_and_circle_of_proposition_2",
        _C + "test_runs_end_in_pairwise_stable_networks",
        _C + "test_cheap_links_always_give_the_complete_network",
        _C + "test_truncated_model_and_proposition_3",
    ),
    notes="The network you give is the network at the start; the run changes it. One step looks "
          "at one pair of players. The run ends by itself when the network is pairwise stable; "
          "otherwise it stops at the step limit. Deterministic with order = 'sweep'. At most 500 "
          "players. The links at the end are returned with the run (link_from, link_to).",
)

JOB_CONTACTS = ModelSpec(
    id="PM-317", name="Job-contact network", engine="E1",
    summary="People hear of job openings at random. Someone without a job takes it; someone with "
            "a job passes the news to an acquaintance who has none. Jobs are also lost at random. "
            "Because news of jobs travels along acquaintances, the people one knows matter: the "
            "unemployed whose acquaintances work find jobs faster, employment is correlated "
            "between people who are linked, even indirectly, and the longer someone has been "
            "without a job the worse the chances of finding one, since a long spell says that "
            "the acquaintances are probably unemployed too.",
    rule=JobContactRule(states=("unemployed", "employed"), arrival="arrival", breakup="breakup",
                        start="start"),
    params=(
        ParamSpec(name="arrival", symbol="a", lower=0.0, upper=1.0, default=0.1, default_origin="source",
                  default_reason="Example 2 (Sec. II): 'let a = 0.100 and b = 0.015'; with a period "
                                 "read as a week, an agent 'hears (directly) about a job on average "
                                 "once in every ten weeks'",
                  meaning="probability that an agent hears of a job opening in a period, "
                          "independently of the others"),
        ParamSpec(name="breakup", symbol="b", lower=0.0, upper=1.0, default=0.015, default_origin="source",
                  default_reason="Example 2 (Sec. II): 'let a = 0.100 and b = 0.015': an agent "
                                 "'loses a job roughly on average once in every 67 weeks'",
                  meaning="probability that an employed agent loses the job at the end of a period"),
        ParamSpec(name="start", symbol="", kind="choice",
                  choices=("all-employed", "all-unemployed", "chosen-employed"), default="all-employed",
                  default_origin="source",
                  default_reason="Sec. III.A, Fig. 7: 'Starting from full employment'; Tables 2 and 3 "
                                 "start from everybody employed and from everybody unemployed",
                  meaning="who has a job at the beginning: everybody, nobody, or only the nodes of "
                          "the initial condition"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1257/0002828041464542",
        implemented_from="Calvó-Armengol, Jackson, 'The Effects of Social Networks on Employment and "
                         "Inequality', American Economic Review 94(3), 426-454 (2004): the journal's "
                         "pages, read from a copy kept on a course page at New York University",
        url="https://pages.nyu.edu/debraj/Courses/NewRes05/Papers/CalvoJackson.pdf", read="sections",
        locations="Sec. I: the periods, the arrival probability a, who takes a job and who passes "
                  "it on, the formula for p_ij(s), the breakup probability b; Sec. II: the Markov "
                  "chain, Examples 1-4, Figs. 1-5 (read from page images), footnote 8 (how the "
                  "numbers were obtained), Propositions 1 and 2 with footnotes 13 and 14; Sec. III: "
                  "Fig. 6, Proposition 3, Table 1, Figs. 7 and 8",
        notes="Read in full: the introduction and Secs. I to III (pages 426-435), with the figures "
              "of those pages from page images. Not read: Sec. IV (agents who decide to drop out "
              "of the labour market), Sec. V, the concluding section and the appendix with the "
              "proofs. Only the model of Sec. I is implemented; the drop-out decision of Sec. IV "
              "is a game played on top of it and is not. The rule is stated in full in Sec. I. Two "
              "readings were needed: an agent that gets several offers in a period takes one job "
              "(all jobs are identical), and the breakup at the end of a period applies to "
              "everybody employed then, those just hired included; the second is what the "
              "source's own number for an agent without contacts requires (13.2 per cent: "
              "b / (b + a (1 - b)) = 0.1322, against 0.1304 if the newly hired were spared). "
              "The source's other numbers (Figs. 2, 3 and 5, Example 3) come from its authors' "
              "simulations. The exact chain at the stated a = 0.100 and b = 0.015 gives lower "
              "unemployment than printed: 0.0786 for two linked agents (printed 0.083), 0.0568 on "
              "the circle of four (0.063), 0.0466 on the complete network of four (0.050), 0.0565 "
              "on the circle of eight (0.060), 0.0291 on the complete network of eight (0.030), "
              "0.0453 / 0.0457 / 0.0460 on the bridge network (4.7 / 4.8 / 5.0 per cent), 0.0453 "
              "on the circle of eight with diameters (0.048). The authors' simulation program "
              "(a Maple worksheet on the second author's page; its text could be extracted only "
              "in part) draws whole numbers from 0 to 1000 and compares them with 1000 - 100 and "
              "with 15, which makes the arrival probability 100/1001 and the breakup probability "
              "16/1001 = 0.01598 if read correctly. The exact chain with those two values gives "
              "0.0837, 0.0606, 0.0499, 0.0604, 0.0312, 0.0485 / 0.0489 / 0.0492 and 0.0484, which "
              "agree with the printed numbers within the accuracy of a simulation of the stated "
              "length, except that the circle of four (0.063) and the complete network of eight "
              "(0.030) are each off by about two standard errors. The orderings the source "
              "reports hold at the stated values too. See REGISTRY_ISSUES 18.E.2. The correlations "
              "of Figs. 2 and 3 are called 'only moderately accurate' by the source and are not "
              "asserted.",
    ),
    analytic=("job_contact_isolated_unemployment", "job_contact_hearing_probability",
              "job_contact_transition_matrix", "job_contact_steady_state"),
    verification=(
        _J + "test_one_period_from_example_1_matches_the_formula_of_section_1",
        _J + "test_agent_without_contacts_is_unemployed_13_2_percent_of_the_time",
        _J + "test_two_linked_agents_against_a_chain_written_out_by_hand",
        _J + "test_long_runs_match_the_exact_chain",
        _J + "test_orderings_of_figures_2_3_5_and_example_3_in_the_exact_chain",
        _J + "test_printed_unemployment_rates_at_the_rates_of_the_authors_program",
        _J + "test_employment_of_linked_agents_is_positively_correlated",
    ),
    notes="A run has no end of its own; without a step limit it stops after 100 periods, the "
          "length of the source's Figs. 7 and 8. Long-run averages need many more (the source "
          "uses hundreds of thousands). Link weights and directions are not used and not accepted.",
)

RATE_CONTROL = ModelSpec(
    id="PM-200", name="Rate-control fluid model", engine="E4",
    summary="Many users send data over a shared network; each route uses several links or "
            "switches (resources). Every user says what it is willing to pay per unit time. The "
            "rate of a route creeps up in proportion to that payment and is cut back in proportion "
            "to the congestion signals of the resources it passes. No one coordinates this, yet "
            "the rates settle at the one sharing of the network that is 'proportionally fair' per "
            "unit paid. The dual form lets the prices of the resources move instead, each "
            "following its own excess load.",
    rule=OdeRule(system="rate-control-primal", variables=("x",)),
    variants={"dual": OdeRule(system="rate-control-dual", variables=("mu",))},
    params=(
        ParamSpec(name="gain", symbol="κ", lower=0.0, default=0.01, default_origin="source",
                  default_reason="Examples, four-node network: 'We have simulated (20) and (23), with "
                                 "ε = 1.0, κ = 0.01' (the random network uses 0.005). The source "
                                 "uses these values for its versions with random signals; in the "
                                 "equations without randomness the gain only sets the time scale",
                  meaning="speed of adjustment: the factor κ in front of both equations. Doubling "
                          "it halves every time"),
        ParamSpec(name="willingness", symbol="w", kind="scalar-or-node-vector", lower=0.0,
                  default=0.0002, default_origin="source",
                  default_reason="Examples, four-node network: 'Let w_r = 0.0002, r ∈ R'",
                  meaning="what the user of a route is willing to pay per unit time: one number "
                          "for all routes or one per node (the entries of resource nodes are not "
                          "used). Positive"),
        ParamSpec(name="price", symbol="p_j", kind="choice",
                  choices=("threshold", "threshold-shared", "threshold-cells", "capacity"),
                  default="threshold", default_origin="source",
                  default_reason="Examples, four-node network: 'suppose p_j(y) is given by (40)'; the "
                                 "other choices are Eqs. 41 and 42 and the function printed below "
                                 "Theorem 1",
                  meaning="primal form: how the price of a resource depends on its load y. "
                          "'threshold' (Eq. 40): P(more than N cells in a slot) / τ, the cells "
                          "arriving as a Poisson stream of mean y τ per slot. 'threshold-shared' "
                          "(Eq. 41): the same divided by y. 'threshold-cells' (Eq. 42): P(N cells "
                          "or more in a slot). 'capacity': max(y − C, 0) / ε²"),
        ParamSpec(name="threshold", symbol="N", lower=1.0, default=128.0, default_origin="source",
                  default_reason="Examples, four-node network: 'choose N = 128, τ = 50' for Eq. 40 "
                                 "(N = 125 for Eq. 41)",
                  meaning="number of cells in a slot above which the slot signals congestion (a "
                          "whole number; threshold prices only)", unit="cells"),
        ParamSpec(name="slot", symbol="τ", lower=0.0, default=50.0, default_origin="source",
                  default_reason="Examples, four-node network: 'choose N = 128, τ = 50'",
                  meaning="length of a slot: a load y brings y τ cells per slot on average "
                          "(threshold prices only)"),
        ParamSpec(name="capacity", symbol="C", kind="scalar-or-node-vector", lower=0.0, default=1.0,
                  default_origin="chosen",
                  default_reason="the source gives no number for a capacity; with 1 the loads read "
                                 "as shares of a resource's capacity",
                  meaning="capacity of a resource: one number for all or one per node (the entries "
                          "of route nodes are not used). Used by the price 'capacity' and the "
                          "supply 'capacity' only"),
        ParamSpec(name="epsilon", symbol="ε", lower=0.0, default=0.1, default_origin="chosen",
                  default_reason="the source lets ε tend to 0 and gives no number; 0.1 keeps the "
                                 "load within a few per cent of the capacity without making the "
                                 "equations hard to integrate",
                  meaning="how soft the capacity is: in the price max(y − C, 0) / ε² and in the "
                          "supply C η / (η + ε). The smaller, the closer to a hard limit"),
        ParamSpec(name="supply", symbol="q_j", kind="choice", choices=("per-route", "capacity"),
                  default="per-route", default_origin="source",
                  default_reason="Examples, a random network: 'let q_j(η) = η Σ_s A_js', generalised "
                                 "there to (a (η − 1) + 1) Σ_s A_js; 'capacity' is the function "
                                 "printed below Theorem 3",
                  meaning="dual form: the flow through a resource that goes with the price η there. "
                          "'per-route': (a (η − 1) + 1) times the number of routes through the "
                          "resource. 'capacity': C η / (η + ε)"),
        ParamSpec(name="sensitivity", symbol="a", lower=0.0, default=1.0, default_origin="source",
                  default_reason="Examples, a random network: 'The case a = 1 is that discussed so "
                                 "far; the case a = 2' is the other curve of Fig. 4",
                  meaning="dual form, supply 'per-route': how strongly the flow that a resource "
                          "accepts grows with its price"),
        ParamSpec(name="start", symbol="", lower=0.0, default=0.5, default_origin="chosen",
                  default_reason="the source gives no starting values: by Theorems 1 and 3 every "
                                 "start leads to the same point. 0.5 is half the rate at which "
                                 "the four-node example rests",
                  meaning="value of every rate (primal form) or of every price (dual form) at the "
                          "beginning, when no initial values are given"),
        ParamSpec(name="resources", symbol="|J|", lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="bookkeeping, not part of the model: 0 finds the two sides from "
                                 "the links, the side of the lowest-numbered node being the "
                                 "resources, so that a ring of 8 nodes is the four-node network of "
                                 "the source's Fig. 1",
                  meaning="number of resources: the nodes 0 to resources − 1 are resources and the "
                          "others routes. Needed when the sides cannot be told from the links"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1057/palgrave.jors.2600523",
        implemented_from="Kelly, Maulloo, Tan, 'Rate control for communication networks: shadow "
                         "prices, proportional fairness and stability', Journal of the Operational "
                         "Research Society 49, 237-252 (1998): the journal's pages, read from the "
                         "first author's page at the University of Cambridge",
        url="http://www.statslab.cam.ac.uk/~frank/rate.pdf", read="full",
        locations="'The basic model': routes, resources, the matrix A, the problems SYSTEM, USER "
                  "and NETWORK, Eqs. 1-4; 'A primal algorithm': Eqs. 5-7, Theorem 1 and the price "
                  "(y − C)^+ / ε², Eqs. 14-16 (rate of convergence), Eqs. 17-24 (random signals); "
                  "'A dual algorithm': Eqs. 9-11, Theorem 3 and q = C η / (η + ε), Eqs. 31-32; "
                  "'Examples': Eqs. 40-42, Fig. 1, the matrices Σ1 and Σ2, the random network",
        notes="Read in full: the text of all sections (16 journal pages); the equations of the "
              "model and the four-node example were checked on page images. The source's network "
              "is a set of resources and a set of routes, each route a set of resources; it is "
              "given here as a network with a node for every resource and every route and a link "
              "where the route uses the resource, which loses nothing. Implemented: the primal "
              "algorithm (Eqs. 5-6) and the dual algorithm (Eqs. 9-10), without randomness, as "
              "the registry describes the model. Not implemented: the versions with random "
              "signals (Eqs. 8, 12, 20, 23), with time lags in discrete time (Eqs. 25-26, 35-36, "
              "43), the variant of Eq. 39, users who adapt what they pay ('User adaptation') and "
              "routing (Eqs. 47-48); so Figs. 2-4 and the critical gain 0.011 of the lagged random "
              "network are not reproduced. The covariance matrices of the versions with random "
              "signals are available as a formula (rate_control_covariance) and reproduce the "
              "printed Σ1 and Σ2. The source says N = 128, τ = 50 are chosen 'so that the "
              "equilibrium point is x_r = 1.0, μ_j = 0.0001': the exact resting point for those "
              "values is x_r = 1.0157, μ_j = 0.0000985 (Eq. 40; 1.0137 and 0.0000987 for Eq. 41 "
              "with N = 125), which is what the printed numbers are when rounded; the price of "
              "Eq. 40 at a load of exactly 2 is 0.0000606. Eq. 41 is not increasing in the load "
              "everywhere, as the source notes; with it Theorem 1 does not apply and a resting "
              "point need not exist for large willingness.",
    ),
    analytic=("rate_control_price", "rate_control_penalty", "rate_control_supply",
              "rate_control_equilibrium", "rate_control_decay_matrix", "rate_control_covariance",
              "rate_control_dual_equilibrium", "rate_control_dual_matrix", "rate_control_incidence"),
    verification=(
        _R + "test_right_hand_sides_are_equations_5_6_and_9_10_on_a_worked_case",
        _R + "test_one_resource_with_a_capacity_price_in_closed_form",
        _R + "test_four_node_network_rests_where_the_source_says",
        _R + "test_printed_covariance_matrices_of_the_four_node_network",
        _R + "test_objective_of_equation_7_never_falls_and_ends_at_its_maximum",
        _R + "test_approach_to_rest_has_the_rate_of_equation_16",
        _R + "test_dual_algorithm_on_a_random_network_rests_at_one",
        _R + "test_dual_objective_and_rate_of_equations_11_and_32",
        _R + "test_small_epsilon_approaches_the_proportionally_fair_rates",
        _R + "test_price_integrals_against_numerical_integration",
    ),
    notes="Needs an end time. With the default values the four-node network (a ring of 8 nodes) "
          "started from the default 0.5 has its rates climb by κ w = 0.000002 per time unit "
          "until about time 260,000 and is at rest by about time 500,000 (measured). Near the "
          "rest point deviations decay at the rate κ times an eigenvalue of the matrix of Eq. 15: "
          "about 0.00006 per time unit for a deviation common to all routes, and κ w / x = "
          "0.000002 for the slowest difference between routes. Deterministic: "
          "every realisation is the same. Initial values are one positive number per route "
          "(primal) or per resource (dual), in node order.",
)

MARKETS2_SPECS = (CONNECTIONS, JOB_CONTACTS, RATE_CONTROL)
