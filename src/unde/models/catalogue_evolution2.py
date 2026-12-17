"""Specifications of the Moran process on a graph (PM-057, engine E1), image
scoring (PM-274, engine E1) and the grammar-learning (replicator-mutator)
equation (PM-054, engine E4).  They are listed in
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GraphSelectionRule, ImageScoringRule, ModelSpec, OdeRule, ParamSpec, SourceRef

_T = "tests/verification/test_batch15_evolution2.py::"

GRAPH_SELECTION = ModelSpec(
    id="PM-057", name="Evolutionary graph theory", engine="E1",
    summary="One individual sits on every node of a graph; individuals reproduce in proportion to "
            "their fitness and the offspring replaces a neighbour. Whether a single mutant takes "
            "over depends on the graph: some graphs act like a well-mixed population, some "
            "suppress selection and some amplify it.",
    rule=GraphSelectionRule(states=("resident", "mutant"), fitness="r", update="update"),
    params=(
        ParamSpec(name="r", symbol="r", lower=0.0,
                  meaning="relative fitness of the mutant; residents have fitness 1. Above 1 the "
                          "mutant is advantageous, below 1 disadvantageous, 1 is neutral drift",
                  default=1.1, default_origin="source",
                  default_reason="Fig. 4a, caption: 'Simulation results for the fixation probability "
                                 "of an advantageous mutant, r = 1.1' (star and super-star)"),
        ParamSpec(name="update", symbol="", kind="choice", choices=("vertex", "edge"),
                  meaning="how the reproducing individual is chosen. vertex: an individual in "
                          "proportion to its fitness, then one of its outgoing links in proportion "
                          "to the link weights. edge: a link in proportion to its weight times the "
                          "fitness of the individual at its tail",
                  default="vertex", default_origin="source",
                  default_reason="the process of the main text: 'At each time step, an individual is "
                                 "chosen for reproduction with a probability proportional to its "
                                 "fitness', the offspring going along link i -> j with probability "
                                 "w_ij. The edge form is the generalisation to non-negative weights "
                                 "stated near the end of the main text"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nature03204",
        implemented_from="E. Lieberman, C. Hauert, M. A. Nowak, 'Evolutionary dynamics on graphs', "
                         "Nature 433, 312-316 (2005): the authors' manuscript of the same paper with "
                         "its Supplementary Notes (28 pages: text, figure legends, figures 1-5 and the "
                         "notes with proofs), from the course archive of the last author's Harvard "
                         "course Math 153; all of it read",
        url="https://legacy-www.math.harvard.edu/archive/153_fall_04/Additional_reading_material/"
            "evolutionary%20graph%20theory.pdf",
        read="full",
        locations="Main text: the process on a graph with stochastic matrix W; Eq. (1), fixation "
                  "probability of the Moran process; isothermal theorem; rooted graphs; Eq. (2), "
                  "amplification with exponent K; star (K = 2), super-star (K = k); the general "
                  "form with any non-negative weights, 'the probability that an edge ij is selected "
                  "for reproduction is proportional to the product of its weight and the fitness of "
                  "the individual at its tail', and the circulation theorem. Fig. 4a (star and "
                  "super-star, r = 1.1) and Fig. 4b (scale-free networks). Supplementary Notes: "
                  "definitions, proofs of the isothermal and circulation theorems, the star and "
                  "super-star, one-rooted and multi-rooted graphs. Read but not implemented: games "
                  "on graphs (the directed cycle with four orientations of interaction and "
                  "replacement) and the remark on death-birth updating",
        notes="The rule is stated in full. Links from a node to itself are not kept by the "
              "substrate, so a W with a non-zero diagonal cannot be given. The super-star and funnel "
              "have no generator here; they can be loaded as edge lists. Fig. 4a for the star is "
              "reproduced by the exact calculation (0.18186, 0.17027, 0.17322, 0.17352 for N = 10, "
              "100, 1000, 10000 against the figure and Eq. (2) with K = 2, 0.17355). Fig. 4b is "
              "reproduced in kind only: scale-free networks amplify, most for small advantages, but "
              "the measured exponents K are smaller than those read from the figure, and the source "
              "does not say how the networks were grown (docs/REGISTRY_ISSUES.md 18.B.3). The "
              "registry lists a higher-order substrate; the source defines weighted directed "
              "graphs only.",
    ),
    analytic=("moran_fixation_probability", "amplified_fixation_probability", "amplification_factor",
              "graph_temperatures", "graph_root_count", "graph_fixation_probability",
              "star_fixation_probability"),
    verification=(
        _T + "test_selection_matches_the_exact_chain_on_small_graphs",
        _T + "test_circulations_fix_like_the_well_mixed_population",
        _T + "test_rooted_graphs_suppress_selection",
        _T + "test_star_amplifies_selection_as_in_fig_4a",
        _T + "test_scale_free_graphs_amplify_mild_advantages",
    ),
)

IMAGE_SCORING = ModelSpec(
    id="PM-274", name="Image scoring (indirect reciprocity)", engine="E1",
    summary="Agents meet at random as donor and recipient, never twice in a way that allows direct "
            "return. A donor helps if the recipient's image score, which rises with helping and "
            "falls with refusing, is at least the donor's own threshold. Offspring are in "
            "proportion to payoff. Cooperation by discriminating strategies can become established "
            "and is undermined again and again by unconditional helpers.",
    rule=ImageScoringRule(agents="n", interactions="m", benefit="b", cost="c", baseline="baseline",
                          baseline_to="baseline_to", mutation="mutation", score_limit="score_limit",
                          information="information", observers="observers"),
    params=(
        ParamSpec(name="n", symbol="n", lower=2.0,
                  meaning="number of agents (whole number)",
                  default=100.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'We consider a population of n = 100 individuals'; "
                                 "also Fig. 2"),
        ParamSpec(name="m", symbol="m", lower=1.0,
                  meaning="number of donor-recipient pairs drawn in one generation (whole number)",
                  default=300.0, default_origin="source",
                  default_reason="Fig. 2 caption: 'm = 300 rounds per generation' (Fig. 1 uses "
                                 "m = 125, Fig. 3 uses m = 10 n)"),
        ParamSpec(name="b", symbol="b", lower=0.0,
                  meaning="benefit to the recipient of being helped",
                  default=1.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'the benefit is b = 1'"),
        ParamSpec(name="c", symbol="c", lower=0.0,
                  meaning="cost to the donor of helping",
                  default=0.1, default_origin="source",
                  default_reason="Fig. 1 caption: 'The cost of helping is c = 0.1'"),
        ParamSpec(name="baseline", symbol="", lower=0.0,
                  meaning="amount added to the payoff in every interaction so that payoffs are not "
                          "negative; it must be at least the cost",
                  default=0.1, default_origin="source",
                  default_reason="Fig. 1 caption: 'to avoid negative payoffs we add 0.1 in each "
                                 "interaction'"),
        ParamSpec(name="baseline_to", symbol="", kind="choice", choices=("both", "donor"),
                  meaning="who receives the baseline amount in an interaction: both players, or the "
                          "donor only",
                  default="both", default_origin="chosen",
                  default_reason="the source does not say to whom the 0.1 is added. Over 10^7 "
                                 "generations of the Fig. 2 case, adding it to both players gave "
                                 "strategy frequencies close to Fig. 2c at every k (share of k <= 0: "
                                 "0.709 against about 0.69 read from the figure); adding it to the "
                                 "donor only gave 0.642 and too many k = 4 to 6"),
        ParamSpec(name="mutation", symbol="", lower=0.0, upper=1.0,
                  meaning="probability that an offspring takes one of the other strategies, chosen "
                          "uniformly, instead of its parent's",
                  default=0.001, default_origin="source",
                  default_reason="Fig. 2 caption: 'there is a probability of 0.001 that an offspring "
                                 "does not act like its parent, but uses another strategy chosen at "
                                 "random' (Fig. 1 is without mutation: set 0)"),
        ParamSpec(name="score_limit", symbol="L", lower=1.0, upper=100.0,
                  meaning="largest image score; scores run from -L to L and strategies k from -L to "
                          "L + 1 (whole number)",
                  default=5.0, default_origin="source",
                  default_reason="Fig. 1 caption: 'The image scores range from -5 to +5 ... The "
                                 "strategies are given by k values from -5 to +6'"),
        ParamSpec(name="information", symbol="", kind="choice", choices=("public", "onlookers"),
                  meaning="who learns of an interaction. public: everybody knows every score. "
                          "onlookers: only the recipient and a few randomly chosen observers update "
                          "their own record of the donor's score",
                  default="public", default_origin="source",
                  default_reason="Figs 1 and 2: 'each player's image score is known to every other "
                                 "player'; the onlooker form is that of Fig. 3"),
        ParamSpec(name="observers", symbol="", lower=0.0,
                  meaning="average number of onlookers of an interaction (used with onlookers "
                          "only); every agent other than donor and recipient observes with "
                          "probability observers/(n - 2)",
                  default=10.0, default_origin="source",
                  default_reason="Fig. 3 caption: 'Each interaction is observed by 10 randomly chosen "
                                 "individuals' (the text says 'on average 10')"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/31225",
        implemented_from="M. A. Nowak, K. Sigmund, 'Evolution of indirect reciprocity by image "
                         "scoring', Nature 393, 573-577 (1998): the authors' report IIASA Interim "
                         "Report IR-98-040, whose first part (pages 1-11, with Methods and Figs 1-4) is "
                         "this paper; that part read in full, Figs 2 and 3 also as page images. The "
                         "report's second part, 'The dynamics of indirect reciprocity', is a different "
                         "paper and was not used",
        url="https://pure.iiasa.ac.at/id/eprint/5608/1/IR-98-040.pdf", read="full",
        locations="Text: the strategies k, the image score, 'a random pair of players is chosen, one "
                  "as donor, the other as recipient'; Fig. 1 caption: n = 100, k from -5 to 6, "
                  "scores from -5 to 5, b = 1, c = 0.1, 'we add 0.1 in each interaction', m = 125, "
                  "'at the end of each generation, players leave offspring in proportion to their "
                  "payoff', scores start at 0; Fig. 2 caption: m = 300, mutation 0.001, panel c the "
                  "long-run frequency of strategies; Fig. 3 caption: onlookers, m = 10 n, cooperative "
                  "shares of 90%, 47% and 18% for n = 20, 50, 100; Methods: the model with two score "
                  "values, the condition for discriminators and the constant 0.7380294688360. Read "
                  "but not implemented: Fig. 4, strategies that also look at their own score",
        notes="Left open by the source and how they are read here: (1) to whom the 0.1 is added "
              "(parameter baseline_to, default chosen by comparison with Fig. 2c); (2) scores at "
              "the ends of the range stay there; (3) the n offspring are drawn independently with "
              "probability proportional to payoff; (4) with onlookers every other agent observes "
              "independently with probability 10/(n - 2), and an agent without information takes "
              "the score to be 0 (stated). With these readings the trial runs gave cooperative "
              "shares of 92.7%, 45.8% and 19.1% for n = 20, 50, 100 against the published 90%, 47% "
              "and 18%. Not reproduced: the payoff levels of Fig. 2b (docs/REGISTRY_ISSUES.md "
              "18.B.5). There is no network: the registry lists static networks, the source draws "
              "pairs from the whole population.",
    ),
    analytic=("image_discriminator_advantage", "image_minimum_rounds", "image_score_round",
              "image_score_cooperation_limit"),
    verification=(
        _T + "test_image_generation_matches_exact_enumeration",
        _T + "test_image_first_generation_payoffs_and_fixation",
        _T + "test_image_two_score_model_and_universal_constant",
        _T + "test_image_long_run_strategies_as_in_fig_2c",
        _T + "test_image_onlookers_and_group_size_as_in_fig_3",
    ),
)

REPLICATOR_MUTATOR = ModelSpec(
    id="PM-054", name="Replicator–mutator", engine="E4",
    summary="Shares of n types (in the source: candidate grammars) change by selection and by "
            "errors of inheritance: a type reproduces in proportion to its payoff and an offspring "
            "of one type may end up as another. When inheritance is accurate enough the population "
            "settles on one type; below a threshold of accuracy all types stay equally common.",
    rule=OdeRule(system="replicator-mutator", variables=("x",)),
    params=(
        ParamSpec(name="n", symbol="n", lower=2.0, upper=100.0,
                  meaning="number of types (candidate grammars; whole number)",
                  default=10.0, default_origin="source",
                  default_reason="Fig. 1 caption, where the number of grammars is 10"),
        ParamSpec(name="a", symbol="a", kind="vector", lower=0.0, upper=1.0,
                  meaning="a_ij, the probability that a sentence of a speaker of type i is "
                          "understood by a hearer of type j: one number for all pairs i != j, or the "
                          "n x n table row by row with 1 on the diagonal. The payoff is "
                          "F_ij = (a_ij + a_ji)/2",
                  default=(0.5,), default_origin="source",
                  default_reason="Fig. 1 caption: a = 1/2 for all pairs of different grammars"),
        ParamSpec(name="learning", symbol="", kind="choice",
                  choices=("accuracy", "memoryless", "batch", "matrix"),
                  meaning="where the matrix Q of inheritance comes from. accuracy: Q_ii = q and "
                          "the rest spread evenly. memoryless: the learner of the source that keeps "
                          "one hypothesis and jumps to another when a sentence does not fit, after b "
                          "sentences. batch: the learner that keeps all b sentences and picks a "
                          "grammar that fits them all (one number a only). matrix: Q is given",
                  default="accuracy", default_origin="source",
                  default_reason="Fig. 1 plots the equilibria against the accuracy q for "
                                 "Q_ii = q, Q_ij = (1 - q)/(n - 1)"),
        ParamSpec(name="q", symbol="q", lower=0.0, upper=1.0,
                  meaning="accuracy of learning: probability that a child ends with its parent's "
                          "type (used with learning = accuracy)",
                  default=0.95, default_origin="chosen",
                  default_reason="the source gives no single value; Fig. 1 sweeps q. Chosen above the "
                                 "threshold q1 = 2 sqrt(a)/(1 + sqrt(a)) = 0.828 for a = 1/2 and above "
                                 "the point where the uniform state loses stability for n = 10, so "
                                 "that a run from random shares ends with one dominant type"),
        ParamSpec(name="b", symbol="b", lower=0.0,
                  meaning="number of sample sentences a child receives (whole number; used with the "
                          "memoryless and batch learners)",
                  default=100.0, default_origin="chosen",
                  default_reason="the source gives no single value; Fig. 2 sweeps b. Chosen above "
                                 "3.5 n = 35, where Fig. 2 places the first transition"),
        ParamSpec(name="Q", symbol="Q", kind="vector", lower=0.0, upper=1.0,
                  meaning="Q_ij, the probability that a child of a parent of type i ends as type j "
                          "(used with learning = matrix): the n x n table row by row, rows adding up "
                          "to 1; the single number 1 stands for no errors",
                  default=(1.0,), default_origin="chosen",
                  default_reason="no errors: Eq. (1) is then the replicator equation, a limit the "
                                 "source names. A table has no natural default"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1126/science.291.5501.114",
        implemented_from="M. A. Nowak, N. L. Komarova, P. Niyogi, 'Evolution of universal grammar', "
                         "Science 291, 114-118 (2001): the published article (journal pages 114-118, "
                         "with Figs 1 and 2 and the notes), from the Language Evolution and "
                         "Computation bibliography; all of it read",
        url="https://langev.com/pdf/nowak01evolutionOf.pdf", read="full",
        locations="Eq. (1): dx_i/dt = sum_j x_j f_j Q_ji - phi x_i with f_i = sum_j x_j F_ij, "
                  "F_ij = (a_ij + a_ji)/2 and phi the average fitness (grammatical coherence); the "
                  "symmetric case a_ij = a, Q_ii = q with its one-grammar solutions, "
                  "q1 = 2 sqrt(a)/(1 + sqrt(a)) and the loss of stability of the uniform solution; "
                  "Fig. 1 (n = 10, a = 1/2); the memoryless learner, q = 1 - [1 - (1 - a)/n]^b, and "
                  "the batch learner, q = [1 - (1 - a^b)^n]/(n a^b); Eqs. (2) and (3), b > C1 n and "
                  "b > C2 log n; Fig. 2 (n = 20, a_ij random, memoryless learner, first transition "
                  "near b = 3.5 n; 'Some grammars lead to stable equilibrium solutions only for "
                  "large numbers of sample sentences'). Read but not implemented: grammars of "
                  "different fitness, and the competition between universal grammars with Fig. 3 "
                  "(it uses an equation for two universal grammars that this paper cites from "
                  "its note 34 and does not write out)",
        notes="The equation is stated in full. The source's closed forms are for many grammars; "
              "analytic.one_grammar_equilibria and analytic.symmetric_stability_accuracy give the "
              "exact values for any n (own calculation, checked against the engine). For n = 10, "
              "a = 1/2 the uniform state loses stability at q = 0.925, where the large-n form "
              "gives 0.9. The Fig. 1 caption's statement that for q near 1 the most common grammar "
              "has frequency q holds for a -> 0 only (docs/REGISTRY_ISSUES.md 18.B.7). A run needs "
              "a time limit. There is no network: the registry lists none-or-static; the source "
              "has a well-mixed population.",
    ),
    analytic=("grammar_learning_rate", "uniform_learning_matrix", "memoryless_learning_matrix",
              "memoryless_learner_accuracy", "batch_learner_accuracy", "coherence_thresholds",
              "one_grammar_share", "one_grammar_equilibria", "symmetric_stability_accuracy",
              "sentences_for_coherence"),
    verification=(
        _T + "test_grammar_equation_matches_independent_integration",
        _T + "test_grammar_one_grammar_states_as_in_fig_1",
        _T + "test_grammar_symmetric_state_loses_stability_at_q2",
        _T + "test_grammar_learners_accuracy",
        _T + "test_grammar_coherence_appears_near_3_5_n_sentences_as_in_fig_2",
    ),
)

EVOLUTION2_SPECS = (GRAPH_SELECTION, IMAGE_SCORING, REPLICATOR_MUTATOR)
BLOCKED_EVOLUTION2: dict[str, str] = {}
