"""Specs of three opinion models: attraction-repulsion (PM-313), weighted-median
opinion dynamics (PM-314) and argument-exchange polarization (PM-236).

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, OpinionUpdateRule, ParamSpec, SourceRef

_V = "tests/verification/test_batch9_opinion2.py::"

ATTRACTION_REPULSION = ModelSpec(
    id="PM-313", name="Attraction-repulsion opinion model", engine="E1",
    summary="Agents hold a position between 0 and 1. An agent meets others mostly near its own position; "
            "it moves closer to one within its tolerance and further from one outside it. Low tolerance "
            "drives everyone to the two ends; high tolerance brings everyone to one position.",
    rule=OpinionUpdateRule(update="attraction-repulsion", agents="agents", tolerance="tolerance",
                           responsiveness="responsiveness", exposure="exposure",
                           self_interest="self_interest", initial_mean="initial_mean",
                           initial_sd="initial_sd", default_steps=10_000),
    params=(
        ParamSpec(name="tolerance", symbol="T", source_symbol="T", lower=0.0, upper=1.0,
                  meaning="distance up to which another position attracts; beyond it, it repels",
                  default=0.25, default_origin="source", default_reason="Table 1: T = 0.25"),
        ParamSpec(name="responsiveness", symbol="R", source_symbol="R", lower=0.0, upper=1.0,
                  meaning="fraction of the distance to the other agent that an agent moves in one "
                          "interaction (above 0, at most 1)",
                  default=0.25, default_origin="source", default_reason="Table 1: R = 0.25"),
        ParamSpec(name="exposure", symbol="E", source_symbol="E", lower=0.0,
                  meaning="distance at which the chance that two agents interact has fallen to one half "
                          "(above 0); large values mean agents meet distant positions almost as often "
                          "as near ones",
                  default=0.1, default_origin="source", default_reason="Table 1: E = 0.1"),
        ParamSpec(name="self_interest", symbol="P", source_symbol="P", lower=0.0, upper=1.0,
                  meaning="probability that an agent's turn is a move back towards its own starting "
                          "position instead of a meeting",
                  default=0.0, default_origin="chosen",
                  default_reason="not in the source's Table 1: self-interest is an intervention added to "
                                 "the model in its section 'Economic Self-Interest', whose baseline is "
                                 "P = 0 (Fig. 7 varies P from 0 to 10%)"),
        ParamSpec(name="agents", symbol="N", source_symbol="N", lower=2.0,
                  meaning="number of agents (a whole number)",
                  default=100.0, default_origin="source", default_reason="Table 1: N = 100"),
        ParamSpec(name="initial_mean", symbol="", lower=0.0, upper=1.0,
                  meaning="mean of the normal distribution of starting positions",
                  default=0.5, default_origin="source", default_reason="Table 1: (0.5, 0.2)"),
        ParamSpec(name="initial_sd", symbol="σ", source_symbol="σ", lower=0.0,
                  meaning="standard deviation of the normal distribution of starting positions "
                          "(positions outside [0, 1] are drawn again)",
                  default=0.2, default_origin="source", default_reason="Table 1: (0.5, 0.2)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1073/pnas.2102139118",
        implemented_from="Axelrod, Daymude, Forrest, 'Preventing extreme polarization of political attitudes', "
                         "PNAS 118(50), e2102139118 (2021); read as the authors' arXiv version "
                         "arXiv:2103.06492v2 (14 June 2021), which includes the Supplementary Materials. "
                         "The journal's page and the PubMed Central copy answered with an "
                         "automated-access check.",
        url="https://arxiv.org/abs/2103.06492", read="sections",
        locations="'The Attraction-Repulsion Model (ARM)': the Interaction Rule (probability (1/2)^(d/E)) "
                  "and the Attraction-Repulsion Rule with its worked example (an actor at 0.4 with "
                  "T = 0.15, R = 0.25 moves to 0.425 after meeting 0.5 and to 0.475 after meeting 0.1); "
                  "polarization = variance of positions; Table 1 (defaults); Figs. 1-3 (tolerance and "
                  "responsiveness), 4-5 (exposure), 7 (self-interest). Supplementary Materials, 'Formal "
                  "Specification': initialization by rejection sampling, the active actor alone moves, "
                  "attraction when the distance is <= T, clipping to [0, 1], the self-interest step "
                  "x <- x + R(x0 - x) with probability P.",
        notes="Read: the introduction, the model, all results sections, the model extensions and the "
              "supplement's formal specification, initial-distribution and stochastic-rule parts; not "
              "read: the Discussion and the supplement's sensitivity analysis. "
              "Differences between the arXiv version and the journal article are unknown. Implemented: "
              "one ideological dimension with the self-interest intervention. Not implemented: several "
              "dimensions with one exposure each, the external shock, initial positions from survey "
              "data, and the stochastic repulsion variant of the supplement. The registry row claims a "
              "static network; the source has none (an actor picks any other actor uniformly at random), "
              "so the model runs without a network. Measured here over 20 runs with the defaults "
              "(REGISTRY_ISSUES 12.C.1): mean polarization after 10^6 turns 0.234, 0.248, 0.236, 0.026, "
              "0.007, 0, 0 for T = 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, in line with Figs. 1 and 3.",
    ),
    analytic=("attraction_repulsion_interaction_probability", "attraction_repulsion_polarization_of_split"),
    verification=(
        _V + "test_arm_worked_example_of_the_source",
        _V + "test_arm_one_turn_matches_exact_expectation[0.0]",
        _V + "test_arm_one_turn_matches_exact_expectation[0.3]",
        _V + "test_arm_matches_independent_implementation",
        _V + "test_arm_tolerance_regimes_of_fig_1",
        _V + "test_arm_self_interest_of_fig_7",
    ),
    notes="There is no network. One step of the engine is N turns (our choice; it only sets how often the "
          "series is recorded) and the time axis counts turns, the source's 'steps'. A run that gives no "
          "limit lasts 10,000 steps, which with 100 agents is the 10^6 turns of the source's Fig. 3. The "
          "run ends early when no turn can change anything: all agents at one position, or all at 0 "
          "and 1 with a tolerance below 1 (and, with self-interest, everyone at its starting position). "
          "Positions approach a common value geometrically, so consensus is usually reached only to "
          "rounding and the run continues to its limit; read the polarization, not the stop reason.",
)

WEIGHTED_MEDIAN = ModelSpec(
    id="PM-314", name="Weighted-median opinion dynamics", engine="E1",
    summary="One node at a time replaces its opinion by the weighted median of the opinions of the nodes "
            "it listens to. No new opinions appear, distant opinions pull no harder than near ones, and "
            "the network usually settles into several groups instead of full agreement.",
    rule=OpinionUpdateRule(update="weighted-median", self_weight="self_weight", default_steps=10_000),
    params=(
        ParamSpec(name="self_weight", symbol="w_ii", source_symbol="w_ii", lower=0.0,
                  kind="scalar-or-node-vector",
                  meaning="weight a node gives its own opinion, on the scale of the link weights (a link "
                          "of a network without weights counts 1); 0 leaves the node's own opinion out; "
                          "one number for all nodes, or one per node",
                  default=1.0, default_origin="source",
                  default_reason="Fig. 3 caption: 'Each individual has a self loop and uniformly assigns "
                                 "weights to all their neighbors including themself'; Sec. 3.3: 'unless "
                                 "specified, self loops are added to each node'"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevresearch.4.023213",
        implemented_from="Mei, Bullo, Chen, Hendrickx, Dörfler, 'Micro-foundation of opinion dynamics: Rich "
                         "consequences of the weighted-median mechanism', Phys. Rev. Research 4, 023213 "
                         "(2022); read as the authors' arXiv version arXiv:1909.06474v9 (17 December 2022, "
                         "titled 'Rethinking the Micro-Foundation of Opinion Dynamics: ...'), main text, "
                         "methods and supplement. The publisher's PDF link was refused (HTTP 403).",
        url="https://arxiv.org/abs/1909.06474", read="full",
        locations="Sec. 2.1 'Model set-up', Eq. (3) and the definition of Med_i(x; W); Fig. 1(c) (worked "
                  "example); Fig. 3 (lattice, self loop, equal weights, initial opinions uniform on "
                  "[-1, 1]); Sec. 3.2-3.4 (initial opinions, random graphs and weights, convergence and "
                  "consensus criteria); Supplement S2.1: Definition 1, Facts 1-2, Definition 2 (tie rule: "
                  "the weighted median closest to the node's own opinion, cases i-iii) and the condition "
                  "x_i rises iff the weight on opinions above x_i exceeds 1/2; S2.2 Proposition 1 (the "
                  "weighted median minimises the sum of w_ij |z - x_j|).",
        notes="The arXiv version is dated after the journal article; differences from the journal text "
              "are unknown. A link from i to j of weight w means that i gives weight w to j's opinion "
              "(the source's w_ij); on an undirected network every link counts in both directions. "
              "Weights need not sum to 1: the engine compares twice the weight on one side with the total, "
              "which is the source's rule after dividing each row by its sum. Not implemented: the "
              "source's comparison models and its random link weights (Sec. 3.3: every link weight "
              "uniform on [0, 1]); supply a weighted network for those. Fig. 4 was not reproduced "
              "exactly and is not asserted; see REGISTRY_ISSUES 12.C.2.",
    ),
    analytic=("weighted_median_dissonance", "weighted_median_is_equilibrium"),
    verification=(
        _V + "test_median_worked_example_of_fig_1c",
        _V + "test_median_minimises_the_dissonance_of_proposition_1",
        _V + "test_median_tie_rule_of_definition_2",
        _V + "test_median_direction_condition_of_the_supplement",
        _V + "test_median_consensus_probability_matches_exact_markov_chain",
        _V + "test_median_keeps_initial_opinions_and_ends_in_equilibrium",
        _V + "test_median_consensus_is_rarer_in_larger_networks",
    ),
    notes="Directed and weighted networks are accepted. Starting opinions are uniform on [-1, 1] (the "
          "source's Figs. 3-5) or, from Python, a list of values. One step of the engine is N turns (our "
          "choice) and the time axis counts turns. After every step the engine tests exactly whether "
          "every node already holds its weighted median; if so nothing can change and the run ends. "
          "The source instead stops when the opinions have changed by less than 0.001 in total over "
          "ten checks (Sec. 3.4); since opinions only ever take starting values the two agree except "
          "for when the end is noticed. A node with no links and no self weight keeps its opinion.",
)

ARGUMENT_EXCHANGE = ModelSpec(
    id="PM-236", name="Argument-exchange polarization", engine="E12",
    summary="Agents hold a few arguments for or against an issue; their opinion is the balance. An agent "
            "talks mostly to others of similar opinion and picks up one of their arguments, forgetting "
            "its oldest. Like-minded agents feed each other one-sided arguments, and with strong "
            "homophily the population splits into two opposed camps without anyone pushing away.",
    rule=AgentRule(model="argument-exchange"),
    params=(
        ParamSpec(name="h", symbol="h", source_symbol="h", lower=0.0,
                  meaning="strength of homophily: the chance of picking a partner is proportional to "
                          "similarity^h (0: any partner equally likely)",
                  default=9.0, default_origin="source",
                  default_reason="Fig. 2 and Sec. 1.3.3, the illustrative run: h = 9 (Fig. 3 varies h "
                                 "from 0 to 8)"),
        ParamSpec(name="pro", symbol="P", source_symbol="P", lower=0.0,
                  meaning="number of different arguments for the issue (a whole number)",
                  default=30.0, default_origin="source", default_reason="Fig. 2: P = C = 30 (Fig. 3: 20)"),
        ParamSpec(name="con", symbol="C", source_symbol="C", lower=0.0,
                  meaning="number of different arguments against the issue (a whole number)",
                  default=30.0, default_origin="source", default_reason="Fig. 2: P = C = 30 (Fig. 3: 20)"),
        ParamSpec(name="memory", symbol="S", source_symbol="S", lower=1.0,
                  meaning="number of arguments an agent keeps in mind (a whole number)",
                  default=10.0, default_origin="source", default_reason="Fig. 2: S = 10 (Fig. 3: 6)"),
        ParamSpec(name="start", symbol="", kind="choice", choices=("balanced", "uniform"),
                  meaning="starting arguments: 'balanced' gives every agent S/2 random arguments for and "
                          "S/2 against (all opinions 0); 'uniform' gives every agent one of the S + 1 "
                          "possible opinions at random and a random set of arguments that yields it",
                  default="balanced", default_origin="source",
                  default_reason="Sec. 1.3.3 (Fig. 2): 'assigning to each agent a random set of 5 pro and "
                                 "5 con arguments'; 'uniform' is the start of Sec. 1.3.4 (Fig. 3)"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1371/journal.pone.0074516",
        implemented_from="Mäs, Flache, 'Differentiation without Distancing. Explaining Bi-Polarization of "
                         "Opinions without Negative Influence', PLoS ONE 8(11), e74516 (2013); the "
                         "published open-access article",
        url="https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0074516&type=printable",
        read="sections",
        locations="Sec. 1.3.2 'The formal model' (read with its Eqs. 1-3 from the page images): opinion = "
                  "mean of the S relevant arguments; recency vector; partner selection by similarity "
                  "(2 - |o_i - o_j|)/2 raised to h; the partner's argument is picked uniformly among its "
                  "S relevant ones, gets the highest recency, and arguments that were more recent move "
                  "down one place; the two equilibria. Sec. 1.3.3 and Fig. 2 (N = 100, P = C = 30, "
                  "S = 10, h = 9, 5 pro and 5 con each). Sec. 1.3.4 and Fig. 3 (N = 20, P = C = 20, "
                  "S = 6, h = 0..8, 500 runs, uniform start; measure of bi-polarization). Sections 1.1-1.2 "
                  "were read; the experiment (Sec. 2 onwards) and Supporting Information S1, which "
                  "describes the other models of Fig. 1, were not.",
        notes="Implemented: the model of Sec. 1.3.2 with forgetting. Not implemented: the version without "
              "forgetting used for the laboratory setting, and the comparison models of Fig. 1. Chosen "
              "here because the source does not say: the order in which an agent's starting arguments "
              "count as heard (random); h = 0 gives every partner the same chance, also one at "
              "similarity 0; an agent whose every possible partner is at similarity 0 does nothing in "
              "its event. The registry row claims a static network; the source has none (the partner is "
              "drawn from all other agents), so the model runs without a network. The source's text calls "
              "its measure of bi-polarization the standard deviation of pairwise opinion distances; the "
              "values in its Fig. 3B match the variance instead (REGISTRY_ISSUES 12.C.3). The series "
              "reports the standard deviation, as the text says. Measured in a separate trial: the "
              "share of runs ending split (Fig. 3A) and the largest bi-polarization (Fig. 3B) agree "
              "with the figure for h = 1 to 8; the events until equilibrium (Fig. 3C) agree for h = 7 "
              "and 8 and are below the figure for h = 4 to 6 (REGISTRY_ISSUES 12.C.3).",
    ),
    analytic=("argument_exchange_similarity", "argument_exchange_partner_probabilities"),
    verification=(
        _V + "test_arguments_opinion_and_similarity_of_eqs_1_to_3",
        _V + "test_arguments_memory_matches_the_recency_vector_of_the_source",
        _V + "test_arguments_one_argument_each_is_the_voter_model",
        _V + "test_arguments_three_agents_match_exact_markov_chain",
        _V + "test_arguments_split_needs_strong_homophily_as_in_fig_3",
    ),
    notes="There is no network; the number of agents is the run's count (the source uses 100 in Fig. 2 and "
          "20 in Fig. 3). One step of the engine is N events (our choice) and the time axis counts "
          "events. The run ends in one of the source's two equilibria: all agents hold the same set of "
          "arguments, or (h > 0) two camps at opinions -1 and +1, each agreeing on its arguments. "
          "Opinions stop changing earlier, as soon as every agent holds arguments of one sign only; that "
          "moment is reported as 'events_until_opinions_fixed'. Reaching agreement on the arguments "
          "themselves can take millions of events: set a step limit for quick looks.",
)

OPINION2_SPECS = (ATTRACTION_REPULSION, WEIGHTED_MEDIAN, ARGUMENT_EXCHANGE)
