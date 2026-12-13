"""Specifications of three models of learning on a network, all on engine E1:
log-linear ('logit') strategy revision (PM-114), learning from neighbours
(PM-272) and regret matching (PM-303).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import MatrixGameRule, ModelSpec, NeighbourLearningRule, ParamSpec, SourceRef

_TL = "tests/verification/test_e1_logit_response.py::"
_TR = "tests/verification/test_e1_regret_matching.py::"
_TN = "tests/verification/test_e1_learning_from_neighbours.py::"

_START = ParamSpec(
    name="start", symbol="start", kind="choice", choices=("seeded", "uniform"),
    meaning="how play starts: 'seeded' puts the initially chosen nodes on strategy 1 and all others "
            "on strategy 0; 'uniform' gives every node a strategy drawn uniformly at random (the "
            "initially chosen nodes are then ignored)",
    default="seeded", default_origin="chosen",
    default_reason="{}; 'seeded' is the default so that the choice of initial nodes has an effect")

LOGIT_RESPONSE = ModelSpec(
    id="PM-114", name="Logit response dynamics", engine="E1",
    summary="Every node plays the same matrix game with each of its neighbours. From time to time a "
            "node reconsiders its strategy and picks one at random, favouring those that pay more "
            "against what its neighbours are doing now: the probability of a strategy grows "
            "exponentially with its payoff. The higher the sensitivity β, the closer to always "
            "picking the best reply.",
    rule=MatrixGameRule(procedure="log-linear", states=("strategy 0", "strategy 1"), payoffs="payoffs",
                        sensitivity="beta", start="start"),
    params=(
        ParamSpec(name="payoffs", symbol="G", source_symbol="G", kind="vector",
                  meaning="the payoff matrix written row by row: G[v][w] is what a player using "
                          "strategy v gets from one neighbour using strategy w (4 numbers for two "
                          "strategies, 9 for three, ...)",
                  default=(1.0, 0.0, 0.0, 2.0), default_origin="source",
                  default_reason="Sec. 5.4: the coordination game with rows (1, 0) and (0, 2), 'the "
                                 "special case of Example 5.1 where x = 2'"),
        ParamSpec(name="beta", symbol="β", source_symbol="β",
                  meaning="sensitivity of choice to payoffs: the log of the odds of picking one "
                          "strategy over another is β times their payoff difference; 0 is a uniformly "
                          "random choice, large values approach the best reply",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no number: its results are for β growing large or "
                                 "near 0. β = 1 with the default payoffs makes a mistake against two "
                                 "agreeing neighbours unlikely but not rare (about 2% to 12%), so that "
                                 "both the drift to the risk-dominant strategy and the noise are visible"),
        _START.model_copy(update={"default_reason": _START.default_reason.format(
            "the source's results for two strategies hold 'for all initial configurations' (Theorem "
            "5.3) and its Theorem 6.3 takes independent random initial strategies")}),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1006/game.1993.1023",
        implemented_from="Blume, 'The Statistical Mechanics of Strategic Interaction', Games and "
                         "Economic Behavior 5, 387-424 (1993); read as a scan of the published article "
                         "held in the David K. Levine archive (the publisher's page refused automated "
                         "access)",
        url="http://www.dklevine.com/archive/refs4488.pdf", read="sections",
        locations="Sec. 2: players on a lattice with finite symmetric neighbourhoods, payoff "
                  "sum over neighbours of G(w, φ(t)), revision at independent Poisson alarm clocks of "
                  "mean 1, the log-linear rule (Eq. 2.3) and its selection probabilities; Sec. 5.1: "
                  "two strategies as a stochastic Ising model, constants a and b, Gibbs states "
                  "(Eqs. 5.1 to 5.3); Sec. 5.3 and 5.4: Examples 5.1 to 5.3 and Theorem 5.3 "
                  "(risk dominance); Sec. 6.1: potential of an n x n game (Definition 6.3, Eqs. 6.1 "
                  "and 6.3), Theorem 6.1",
        notes="The file is a page-image scan without a text layer; it was read page by page from the "
              "images. Read in full: Secs. 1 to 7 (pp. 387-415). Not read: the appendices (proofs, "
              "pp. 415-424) beyond the first page of Appendix 1. Implemented: the log-linear "
              "strategy revision process of Sec. 2 (Eq. 2.3) for any square payoff matrix. Not "
              "implemented: simple best-response revision (Eq. 2.1, the limit β = ∞) and perturbed "
              "best response (Eq. 2.2, which leaves the perturbing distribution q open). The source "
              "is about infinite lattices Z^d with translation-invariant neighbourhoods; here the "
              "same rule runs on any finite undirected network (a lattice with joined edges is the "
              "closest to the source). On a finite network the process can reach every configuration, "
              "so it has exactly one stationary distribution; for a matrix with a potential it is the "
              "Gibbs distribution of Eqs. 6.1 and 6.3, which the verification confirms against the "
              "exact Markov chain. The phase transitions and non-ergodic cases the source discusses "
              "(Facts 7 to 9) belong to the infinite lattice and appear on a finite one only as very "
              "long-lived states. Misprints found: (1) the selection probabilities displayed before "
              "Eq. 5.1 have the wrong sign in front of b: with strategies labelled 0 (first row) and "
              "1 as the source says, Eq. 2.3 gives p(0|φ) = 1 / (1 + exp(−2β{a|V| − b Σ(2φ(t) − 1)})); "
              "(2) Sec. 5.4 prints a = 1/4 for the matrix with rows (1, 0), (0, 2), while the "
              "definition and Example 5.1's own a = (1 − x)/4 give a = −1/4 (the conclusion drawn, "
              "that the second strategy is selected, is the one for a < 0); (3) for the matrix of "
              "Example 5.2 the definition gives the constant −a, not a (harmless: the statements "
              "depend on |a|). See REGISTRY_ISSUES 15.A.1.",
    ),
    analytic=("logit_choice_probabilities", "matrix_game_potential", "logit_stationary_distribution",
              "logit_ring_shares", "risk_dominant_strategy"),
    verification=(
        _TL + "test_stationary_distribution_matches_the_exact_markov_chain[potential-two-strategies]",
        _TL + "test_stationary_distribution_matches_the_exact_markov_chain[potential-three-strategies]",
        _TL + "test_stationary_distribution_matches_the_exact_markov_chain[rock-scissors-paper]",
        _TL + "test_gibbs_distribution_of_the_source_is_stationary_exactly_for_games_with_a_potential",
        _TL + "test_distribution_at_a_finite_time_matches_the_matrix_exponential",
        _TL + "test_ring_shares_match_the_transfer_matrix[0.5]",
        _TL + "test_ring_shares_match_the_transfer_matrix[1.0]",
        _TL + "test_risk_dominant_strategy_is_selected_as_beta_grows",
        _TL + "test_two_strategy_selection_probabilities_and_the_misprinted_sign",
    ),
    notes="A run has no end of its own: give a time limit (max_time). One unit of time is the mean "
          "interval between two revisions of the same node. With a payoff matrix for more than two "
          "strategies the node states are called 'strategy 0', 'strategy 1', and so on.",
)

REGRET_MATCHING = ModelSpec(
    id="PM-303", name="Regret matching", engine="E1",
    summary="Players repeat a game and keep track, for every pair of their strategies, of how much "
            "better they would have done had they used the second every time they used the first. "
            "A player switches from its last strategy to another with a probability proportional to "
            "that regret, and otherwise repeats it. Over time all regrets vanish, which means that "
            "the record of play approaches a correlated equilibrium of the game.",
    rule=MatrixGameRule(procedure="regret-matching", states=("strategy 0", "strategy 1"),
                        payoffs="payoffs", inertia="inertia", start="start", default_steps=1000),
    params=(
        ParamSpec(name="payoffs", symbol="G", source_symbol="u", kind="vector",
                  meaning="the payoff matrix written row by row: G[v][w] is what a player using "
                          "strategy v gets from one neighbour using strategy w (4 numbers for two "
                          "strategies, 9 for three, ...)",
                  default=(6.0, 2.0, 7.0, 0.0), default_origin="chosen",
                  default_reason="the source gives no payoff numbers. It names 'chicken' as a simple "
                                 "game whose correlated equilibria go beyond its Nash equilibria "
                                 "(Sec. 2); these numbers, the implementers' choice, are a game of "
                                 "chicken: strategy 0 yields, strategy 1 dares"),
        ParamSpec(name="inertia", symbol="μ / μ_min", source_symbol="μ",
                  meaning="the constant μ that divides the regrets, as a multiple of the smallest "
                          "value μ_min that keeps the probability of repeating a strategy above 0 "
                          "(μ_min = (strategies − 1) × largest number of neighbours × largest payoff "
                          "difference between two strategies against the same strategy); a larger "
                          "value means slower switching",
                  lower=1.0, default=2.0, default_origin="chosen",
                  default_reason="the source asks only for μ 'large enough', any value above the "
                                 "bound of its footnote 5, and notes that the speed of convergence "
                                 "changes with μ (Sec. 2, comment 3); twice the bound is the "
                                 "implementers' choice"),
        _START.model_copy(update={"default_reason": _START.default_reason.format(
            "'the play at the initial period is chosen arbitrarily' (Sec. 2)")}),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1468-0262.00153",
        implemented_from="Hart, Mas-Colell, 'A Simple Adaptive Procedure Leading to Correlated "
                         "Equilibrium', Econometrica 68, 1127-1150 (2000); read as the published "
                         "article held in the David K. Levine archive (the repository copy listed "
                         "for the DOI, repositori.upf.edu, redirected to an error page)",
        url="http://www.dklevine.com/archive/refs4572.pdf", read="sections",
        locations="Sec. 2: the game, correlated equilibrium, the differences D_t(j, k) and regrets "
                  "R_t(j, k) (Eqs. 2.1a to 2.1c), the switching probabilities (Eq. 2.2), footnote 5 "
                  "(how large μ must be), the Main Theorem and comments 1 to 5; Sec. 3: the "
                  "Proposition (regrets vanish if and only if play approaches the correlated "
                  "equilibria) and its proof; Sec. 4 (g), (h): inertia and friction, the 2 x 2 "
                  "coordination example",
        notes="Read in full: Secs. 1 to 4. Not read: the Appendix (proof of the Main Theorem). "
              "Implemented: the procedure of Sec. 2 (Eq. 2.2). Not implemented: the procedure of "
              "Theorem A (play the invariant vector of the regret matrix), unconditional regret "
              "matching (Eq. 4.2), trembles (comment 2) and the unknown-game variant of Sec. 4 (j). "
              "The source has no network: its game is any finite game of N players in strategic "
              "form. The game here is one such game, specified by a network: the players are the "
              "nodes, every node plays the same matrix game with each of its neighbours using one "
              "strategy against all of them, and its payoff is the sum. Two nodes joined by one link "
              "play the two-person game with that matrix; games in which the two players have "
              "different payoff matrices, and games that are not sums of two-player games, cannot be "
              "entered. Nothing in the procedure was changed for the network: every node applies "
              "Eq. 2.2 to its own payoffs, exactly as the source states it for player i. One μ is "
              "used for all players, as in the source's main text. A run ends by itself only when "
              "play reaches a pure equilibrium from which no player has a positive regret (the "
              "source's comment 4: play either converges to a pure Nash equilibrium or keeps "
              "leaving the set of correlated equilibria).",
    ),
    analytic=("regret_matching_inertia_bound", "two_player_regrets"),
    verification=(
        _TR + "test_first_switch_has_the_probabilities_of_eq_2_2",
        _TR + "test_play_after_four_periods_matches_exact_enumeration[rock-scissors-paper]",
        _TR + "test_play_after_four_periods_matches_exact_enumeration[three-strategies]",
        _TR + "test_regrets_equal_their_definition_and_the_correlated_equilibrium_gap",
        _TR + "test_regrets_vanish_as_the_main_theorem_states",
        _TR + "test_coordination_game_settles_on_a_pure_equilibrium",
    ),
    notes="Time counts periods. At step n the node states are the strategies chosen for period n + 1 "
          "and the largest regret is computed from the first n periods. A run that does not settle "
          "stops at the step limit (1000 periods unless another limit is given). With a payoff matrix "
          "for more than two strategies the node states are called 'strategy 0', 'strategy 1', and "
          "so on.",
)

LEARNING_FROM_NEIGHBOURS = ModelSpec(
    id="PM-272", name="Learning from neighbours (Bala-Goyal)", engine="E1",
    summary="Agents choose in every period between a known action and a new one that may be better "
            "or worse; they do not know which. Each agent takes the new action while it believes it "
            "is more likely good than bad, and updates that belief by Bayes' rule from the results "
            "of its own trials and of the trials of the agents it observes. The network decides "
            "whether a good new action spreads to everyone or is given up by all.",
    rule=NeighbourLearningRule(states=("known action", "new action"), success="success",
                               truth="truth", prior_seeded="prior_seeded", prior_others="prior_others",
                               default_steps=500),
    params=(
        ParamSpec(name="success", symbol="θ", source_symbol="θ̄ (Example 2.1), q₂ (Sec. 6)",
                  meaning="probability that one trial of the new action pays 1 if the new action is "
                          "good; if it is bad the probability is 1 − θ. The known action pays 1 with "
                          "probability 1/2",
                  lower=0.5, upper=1.0, default=0.55, default_origin="source",
                  default_reason="Sec. 6, first simulation: the new crop 'can be of quality level "
                                 "q1 = 0.45 or q2 = 0.55', the known crop pays 1/2"),
        ParamSpec(name="truth", symbol="truth", kind="choice", choices=("better", "worse"),
                  meaning="whether the new action is in fact good ('better': it pays 1 with "
                          "probability θ) or bad ('worse': with probability 1 − θ)",
                  default="better", default_origin="source",
                  default_reason="Sec. 6: 'the true quality of Crop 1 is q2, and so it is better than "
                                 "Crop 0'; Example 4.1 also takes the new action to be the better one"),
        ParamSpec(name="prior_seeded", symbol="μ₁ (chosen nodes)", source_symbol="μ_{i,1}",
                  meaning="starting belief of the initially chosen nodes: their probability that the "
                          "new action is good (above 1/2 they start with the new action)",
                  lower=0.0, upper=1.0, default=0.75, default_origin="chosen",
                  default_reason="the source does not give the starting beliefs of its simulations, "
                                 "only that they are 'heterogeneous, with about 1% of the farmers "
                                 "having a prior above 1/2' (Sec. 6); 0.75 and 0.25, symmetric about "
                                 "1/2, are the implementers' choice (see REGISTRY_ISSUES 15.A.2)"),
        ParamSpec(name="prior_others", symbol="μ₁ (other nodes)", source_symbol="μ_{i,1}",
                  meaning="starting belief of all other nodes (below 1/2 they start with the known "
                          "action and need to see successes of others before they try the new one)",
                  lower=0.0, upper=1.0, default=0.25, default_origin="chosen",
                  default_reason="as for prior_seeded: not given by the source; the implementers' "
                                 "choice"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1467-937x.00059",
        implemented_from="Bala, Goyal, 'Learning from Neighbours', Review of Economic Studies 65, "
                         "595-621 (1998); read as the authors' manuscript 'Learning from Neighbors', "
                         "first version October 1993, 'this version: July 1996', in the Erasmus "
                         "University repository (the submitted version of the same paper, text only, "
                         "without its figures)",
        url="https://repub.eur.nl/pub/1362/eeb19960111120062.pdf", read="sections",
        locations="Sec. 2.1: states, actions, beliefs, expected utility (Eqs. 2.1 to 2.3), Example "
                  "2.1 (two actions, two states, Eq. 2.4); Sec. 2.2: neighbourhoods N(i) with i in "
                  "N(i), the Royal Family, connectedness; Sec. 2.3: the dynamics, Bayes' rule over "
                  "the neighbours' outcomes (Eq. 2.10); Sec. 3: Theorem 3.2; Sec. 4: footnote 24, "
                  "Example 4.1 (Eq. 4.1) and the remark after Lemma 4.1; Sec. 6: the simulations "
                  "(20 x 20 grid, 8 neighbours, q1 = 0.45, q2 = 0.55)",
        notes="Read in full: Secs. 1 to 7 and Appendix A. Not read: Appendices B to D (proofs). The "
              "manuscript has no figures, so Figs. 1 to 9 of the article were not seen. Implemented: "
              "the model of Sec. 2 for the decision problem of Example 2.1, which is the one used in "
              "the source's Example 4.1, its footnote 24 and the first simulation of Sec. 6 (there "
              "with a known payoff of exactly 1/2 for the old crop, which changes nothing because "
              "the known action carries no information). Not implemented: the general decision "
              "problem (any finite sets of states and actions), the bandit of Example 2.2 with "
              "several unknown actions (used in Sec. 5 and in the four-crop simulation of Sec. 6) "
              "and normally distributed payoffs. An agent whose belief is exactly 1/2 takes the new "
              "action, as Eq. 2.4 says. On a directed network a link from i to j means that i "
              "observes j, which gives the source's one-sided observation (its Royal Family is "
              "observed by all without observing all). The source's own simulation results could "
              "not be compared number by number: it does not state the starting beliefs, and the "
              "figures are missing from the version read (see REGISTRY_ISSUES 15.A.2 for what was "
              "measured).",
    ),
    analytic=("learning_observations_needed", "learning_ruin_probability",
              "learning_abandon_probability"),
    verification=(
        _TN + "test_single_agent_gives_up_with_the_gamblers_ruin_probability",
        _TN + "test_group_that_sees_everything_follows_the_exact_count_distribution[better]",
        _TN + "test_group_that_sees_everything_follows_the_exact_count_distribution[worse]",
        _TN + "test_beliefs_are_bayes_rule_over_the_observed_outcomes",
        _TN + "test_royal_family_overwhelms_local_information_as_in_example_4_1",
        _TN + "test_connected_society_ends_on_one_action",
    ),
    notes="Time counts periods: at step n the node states are the actions chosen for period n + 1 and "
          "the beliefs are those after n periods. A run ends by itself only if everybody gives up "
          "the new action; otherwise it stops at the step limit (500 periods unless another limit is "
          "given). With init mode 'values' the starting belief of every node is given directly.",
)

LEARNING_SPECS = (LOGIT_RESPONSE, LEARNING_FROM_NEIGHBOURS, REGRET_MATCHING)
