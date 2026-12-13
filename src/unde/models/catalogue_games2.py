"""Specifications of experience-weighted attraction learning (PM-301, engine
E1), the network game with strategic complements (PM-304, engine E3) and
non-Bayesian social learning (PM-234, engine E4).  They are added to
:data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import (
    ComplementsGameRule,
    MatrixGameRule,
    ModelSpec,
    ParamSpec,
    SocialLearningRule,
    SourceRef,
)

_TA = "tests/verification/test_batch13_attraction_learning.py::"
_TC = "tests/verification/test_batch13_complements_game.py::"
_TS = "tests/verification/test_batch13_social_learning.py::"

ATTRACTION_LEARNING = ModelSpec(
    id="PM-301", name="Experience-weighted attraction learning", engine="E1",
    summary="Players repeat a game and keep a score, the attraction, for each of their strategies. "
            "After every round the score of each strategy is raised by what it earned, or by a "
            "fraction δ of what it would have earned had it been played, and old scores fade. "
            "Strategies with higher scores are chosen more often. Learning from received payoffs "
            "only (reinforcement) and learning from beliefs about the others (fictitious play) are "
            "the two ends of the same rule.",
    rule=MatrixGameRule(procedure="attraction", states=("strategy 0", "strategy 1"), payoffs="payoffs",
                        sensitivity="sensitivity", decay="phi", experience_decay="rho",
                        imagination="delta", initial_experience="initial_experience",
                        initial_attractions="initial_attractions", default_steps=200),
    params=(
        ParamSpec(name="payoffs", symbol="G", source_symbol="π", kind="vector",
                  meaning="the payoff matrix written row by row: G[v][w] is what a player using "
                          "strategy v gets from one neighbour using strategy w (4 numbers for two "
                          "strategies, 9 for three, ...)",
                  default=(1.0, 0.0, 0.0, 2.0), default_origin="chosen",
                  default_reason="the games of the source (constant-sum games between a row and a "
                                 "column player, a median-action game, a guessing game) are not games "
                                 "between neighbours with one common matrix and their payoff tables "
                                 "are not in the version read; this coordination game, the default "
                                 "of PM-114, is the implementers' choice"),
        ParamSpec(name="delta", symbol="δ", source_symbol="δ",
                  meaning="weight of a payoff that was not received because another strategy was "
                          "played, relative to a payoff received: 0 learns from received payoffs "
                          "only, 1 treats both alike",
                  lower=0.0, upper=1.0, default=0.85, default_origin="source",
                  default_reason="Sec. 5.3 and Sec. 6: the estimate for the median-action "
                                 "coordination game, 'δ (.85)'"),
        ParamSpec(name="phi", symbol="φ", source_symbol="φ",
                  meaning="factor by which an attraction fades from one period to the next",
                  lower=0.0, default=0.8, default_origin="source",
                  default_reason="Sec. 6: 'the decay parameters φ and ρ average 1.00 and .94, .80 and "
                                 "0, and 1.33 and .94' in the three classes of games; .80 and 0 are "
                                 "the median-action estimates"),
        ParamSpec(name="rho", symbol="ρ", source_symbol="ρ",
                  meaning="factor by which the experience weight N fades before 1 is added each "
                          "period: N(t) = ρ N(t − 1) + 1. With 0 attractions add up; with ρ = φ they "
                          "are weighted averages of payoffs",
                  lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="Sec. 5.3 ('because ρ = 0') and Sec. 6: the median-action estimate"),
        ParamSpec(name="initial_experience", symbol="N(0)", source_symbol="N(0)",
                  meaning="experience weight before the first period: how many periods of payoffs "
                          "the initial attractions count for",
                  lower=0.0, default=0.65, default_origin="source",
                  default_reason="Sec. 5.3 and Sec. 6: 'the low value of N(0), .65' in the "
                                 "median-action game"),
        ParamSpec(name="sensitivity", symbol="λ", source_symbol="λ",
                  meaning="sensitivity of choice to attractions: the log of the odds of picking one "
                          "strategy over another is λ times the difference of their attractions",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source's estimates of λ are in its tables, which the version "
                                 "read does not contain; 1 is the implementers' choice (with the "
                                 "default payoffs a strategy that would have earned 1 more per period "
                                 "ends about e⁴ times as likely as the other)"),
        ParamSpec(name="initial_attractions", symbol="A(0)", source_symbol="A^j(0)", kind="vector",
                  meaning="attractions before the first period, the same for all players: one number "
                          "per strategy, or a single number for all strategies",
                  default=(0.0,), default_origin="chosen",
                  default_reason="the source estimates initial attractions from each data set and "
                                 "says they are left open on purpose (Sec. 3.3); equal attractions, a "
                                 "uniformly random first period, are the assumption it says most "
                                 "earlier studies made (Sec. 4)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/1468-0262.00054",
        implemented_from="Camerer, Ho, 'Experience-weighted Attraction Learning in Normal Form Games', "
                         "Econometrica 67, 827-874 (1999); read as the authors' working paper of the "
                         "same title, Caltech Social Science Working Paper 1003, March 1997, revised "
                         "December 1997 (42 pages, text only: its tables and figures are not included)",
        url="https://authors.library.caltech.edu/records/4e2kf-nme71/files/sswp1003.pdf", read="sections",
        locations="Sec. 2.1: the experience weight and the attraction update (Eqs. 1 and 2); Sec. 2.2: "
                  "choice reinforcement as a special case (Eqs. 3 and 4); Sec. 2.3: weighted fictitious "
                  "play as a special case (Eqs. 5 to 9); Sec. 2.4: the logit choice rule (Eq. 10); "
                  "Sec. 3.2: steady-state attractions; Sec. 3.3: initial attractions and N(0) (Eq. 12); "
                  "Sec. 5.3 and Sec. 6: the estimates quoted as defaults",
        notes="Read in full: Secs. 1 to 6 and the appendix (proofs of the two special cases). The "
              "file's text layer has lost its Greek letters; the equations and the passages giving "
              "numbers were read from the page images. Not seen: Tables 1 to 6 and Figures 1a to 1d, "
              "which this version announces ('Table 1 about here') but does not contain, so no "
              "estimate of λ and no payoff table of the source's games is known here. Implemented: "
              "the updating rules (Eqs. 1 and 2) with the logit choice rule (Eq. 10), which is the "
              "form the source estimates. Not implemented: the power choice rule (Eq. 11), players "
              "with different parameters ('segments'), and the estimation from data. The source has "
              "no network: its game is any game of n players in normal form. The game here is one "
              "such game, specified by a network: the players are the nodes, every node plays the "
              "same matrix game with each of its neighbours using one strategy against all of them, "
              "and its payoff is the sum. Two nodes joined by one link play the two-person game with "
              "that matrix; games in which players have different payoff matrices (the source's "
              "constant-sum games), and games that are not sums of two-player games (its "
              "median-action and guessing games), cannot be entered. Nothing in the rule was changed "
              "for the network: every node applies Eqs. 1, 2 and 10 to its own payoffs. All players "
              "have the same parameters and initial attractions, as in the source's one-segment "
              "estimates. The source restricts N(0) to at most 1/(1 − ρ) in its estimation; this is "
              "not enforced. See REGISTRY_ISSUES 16.A.1.",
    ),
    analytic=("attraction_update", "attraction_choice_probabilities", "attraction_steady_state"),
    verification=(
        _TA + "test_first_period_choices_follow_the_logit_rule",
        _TA + "test_attractions_follow_eqs_1_and_2_along_a_run",
        _TA + "test_play_of_three_periods_matches_exact_enumeration",
        _TA + "test_delta_one_and_equal_decays_give_weighted_fictitious_play",
        _TA + "test_reinforcement_special_case_adds_received_payoffs",
        _TA + "test_constant_payoffs_reach_the_steady_state_level",
    ),
    notes="Time counts periods. At step n the node states are the strategies chosen for period n + 1 "
          "and the attractions are those after n periods. There are no initially chosen nodes: the "
          "first period is drawn from the initial attractions. A run has no end of its own and stops "
          "at the step limit (200 periods unless another limit is given). With a payoff matrix for "
          "more than two strategies the node states are called 'strategy 0', 'strategy 1', and so on.",
)

COMPLEMENTS_GAME = ModelSpec(
    id="PM-304", name="Network game with strategic complements", engine="E3",
    summary="Every node chooses how much effort to make. Effort is costly, but each unit of a "
            "neighbour's effort makes one's own more rewarding. In the only equilibrium a node's "
            "effort is proportional to its Bonacich centrality, the number of walks that start from "
            "it with longer walks counting less. The node whose removal lowers total effort most, the "
            "key player, is found from a related measure and need not be the most active one.",
    rule=ComplementsGameRule(benefit="alpha", concavity="beta", substitution="gamma",
                             complementarity="lam"),
    params=(
        ParamSpec(name="alpha", symbol="α", source_symbol="α",
                  meaning="return to the first unit of effort, the same for all players; efforts "
                          "are proportional to it",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no number; α only sets the scale of the efforts, "
                                 "and with α = β = 1 and γ = 0 the effort of a node equals its "
                                 "Bonacich centrality"),
        ParamSpec(name="beta", symbol="β", source_symbol="β",
                  meaning="how fast the return to one's own effort falls as it grows (Eq. 2: the "
                          "own-concavity part of the cross effects); only the ratio λ/β enters the "
                          "centrality",
                  lower=0.0, default=1.0, default_origin="chosen",
                  default_reason="the source gives no number; with β = 1 the parameter λ is the decay "
                                 "factor a of its Example 1"),
        ParamSpec(name="gamma", symbol="γ", source_symbol="γ",
                  meaning="how much every player's effort lowers the return to every other player's "
                          "effort, linked or not (0: efforts are nowhere substitutes)",
                  lower=0.0, default=0.0, default_origin="chosen",
                  default_reason="the source gives no number; 0 is its case in which no pair of "
                                 "efforts are substitutes (Sec. 2.2, lower panel of Fig. 1), and "
                                 "effort is then exactly the centrality times α/β"),
        ParamSpec(name="lam", symbol="λ", source_symbol="λ",
                  meaning="how much one unit of a neighbour's effort raises the return to one's own "
                          "(times the link weight); must stay below β divided by the largest "
                          "eigenvalue of the network",
                  lower=0.0, default=0.1, default_origin="source",
                  default_reason="Example 1, Table 1: decay factor a = λ/β = 0.1 (the other value "
                                 "tabulated is 0.2)"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1111/j.1468-0262.2006.00709.x",
        implemented_from="Ballester, Calvó-Armengol, Zenou, 'Who's Who in Networks. Wanted: The Key "
                         "Player', Econometrica 74, 1403-1417 (2006); read as the authors' working "
                         "paper of the same title, Barcelona Economics Working Paper 178, version of "
                         "March 2, 2005 (first version July 5, 2004), 21 pages",
        url="https://bse.eu/sites/default/files/working_paper_pdfs/178.pdf", read="full",
        locations="Sec. 2.1: payoffs (Eq. 1); Sec. 2.2: the decomposition of the cross effects into "
                  "β, γ, λ and the network G (Proposition 1, Eqs. 2 and 3); Sec. 2.3: the walk matrix "
                  "M(g, a) and Bonacich centrality (Definition 1); Sec. 3.1: the equilibrium (Theorem "
                  "1, Eqs. 4 and 5), Remarks 1 and 2, Corollary 1; Sec. 3.2: Theorem 2; Sec. 4.1: the "
                  "key player, inter-centrality (Definition 2, Theorem 3, Lemma 1), Example 1 with "
                  "Fig. 2 and Table 1, footnote 20, Remark 4; Sec. 6: the key group of Example 1",
        notes="Read in full (Secs. 1 to 6). Implemented: the game in the form of Eq. 3 with one α, β, "
              "γ and λ for all players and any non-negative link weights g_ij (the source normalises "
              "them to at most 1; a larger weight is the same as a larger λ), its equilibrium "
              "(Eq. 4) and the inter-centrality of every node. On a directed network a link from i "
              "to j says that j's effort raises i's return (g_ij > 0), and the inter-centrality is "
              "the one of Remark 4. Not implemented: players with different α (Remark 1), the "
              "applications of Sec. 5 as separate models, key groups, and the tax and network "
              "formation extensions of Sec. 6. The model is an equilibrium, not a process: the "
              "registry's 'discrete time' is here the length of the walks summed (Definition 1's "
              "series), one length per step. Table 1 reproduces to all printed digits. Misprint "
              "found: footnote 20 gives 2/(3 + √41) ≈ 0.213 as the largest admissible decay for the "
              "network of Fig. 2, but the largest eigenvalue of that network is the largest root of "
              "μ³ − 3μ² − 8μ + 8 = 0, 4.404, and the bound is 0.2271 (the printed value is the root "
              "of μ² − 3μ − 8 = 0, the same equation without its constant term). See "
              "REGISTRY_ISSUES 16.A.2.",
    ),
    analytic=("bonacich_centrality", "intercentrality", "complements_game_equilibrium",
              "complements_decay_bound"),
    verification=(
        _TC + "test_table_1_of_the_source_is_reproduced",
        _TC + "test_key_group_of_two_is_not_the_two_best_single_removals",
        _TC + "test_equilibrium_efforts_are_best_replies[undirected]",
        _TC + "test_equilibrium_efforts_are_best_replies[directed-weighted]",
        _TC + "test_intercentrality_is_the_loss_from_removing_each_node[undirected]",
        _TC + "test_intercentrality_is_the_loss_from_removing_each_node[directed-weighted]",
        _TC + "test_steps_sum_the_walks_by_length",
        _TC + "test_existence_bound_is_the_largest_eigenvalue_not_footnote_20",
        _TC + "test_total_effort_rises_with_every_added_link",
    ),
    notes="The model has no time and no randomness: the step axis is the length of the walks summed, "
          "and a run ends by itself when longer walks no longer change the sum. The scalars and node "
          "values are those of the exact equilibrium whatever the number of steps (series_gap says "
          "how far the summed series is from it). Inter-centralities and the key player are computed "
          "for networks of up to 3000 nodes; above that they are reported as missing. A run is "
          "refused when λ is not below β divided by the largest eigenvalue of the network.",
)

SOCIAL_LEARNING = ModelSpec(
    id="PM-234", name="Non-Bayesian social learning", engine="E4",
    summary="Agents try to find out which of several states of the world is true. Each one sees a "
            "private signal in every period, updates its own belief on it by Bayes' rule, and then "
            "averages the result with the beliefs of its neighbours without asking where those come "
            "from. Although no agent's signals are enough to find the truth, on a strongly connected "
            "network everybody learns it.",
    rule=SocialLearningRule(states=tuple(f"state {s}" for s in range(8)), n_states="n_states",
                            truth="truth", self_reliance="self_reliance", signal_marked="signal_marked",
                            signal_other="signal_other", start="start", default_steps=3000),
    params=(
        ParamSpec(name="n_states", symbol="K", source_symbol="|Θ|",
                  meaning="number of possible states of the world, numbered from 0 (a whole number "
                          "from 2 to 64)",
                  lower=2.0, upper=64.0, default=8.0, default_origin="source",
                  default_reason="Example 2: Θ = {θ*, θ1, ..., θ7}, eight states"),
        ParamSpec(name="truth", symbol="θ*", source_symbol="θ*",
                  meaning="number of the true state. State 0 is no agent's marked state; states 1 to "
                          "K − 1 are each marked by the agents i with 1 + (i mod (K − 1)) equal to it",
                  lower=0.0, upper=63.0, default=0.0, default_origin="source",
                  default_reason="Example 2: the true state θ* is the one that no agent's signals "
                                 "single out"),
        ParamSpec(name="self_reliance", symbol="a_ii", source_symbol="a_ii", kind="scalar-or-node-vector",
                  meaning="weight an agent gives to its own Bayesian update; the rest is shared among "
                          "the agents it listens to (one number, or one per node)",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="the source gives no number and requires only that it be positive "
                                 "(Theorem 3 (b)); 0.5, equal weight on one's own update and on the "
                                 "neighbours, is the implementers' choice"),
        ParamSpec(name="signal_marked", symbol="p₁", source_symbol="ℓ_i(H | θ_i)",
                  kind="scalar-or-node-vector",
                  meaning="probability of the first of the two signals when the agent's marked state "
                          "is the true one (one number, or one per node)",
                  lower=0.0, upper=1.0, default=0.5, default_origin="chosen",
                  default_reason="Example 2 gives agent i the values i/(i + 1) and 1/(i + 1)², which "
                                 "differ from agent to agent; the values of its agent 1, 1/2 and 1/4, "
                                 "are used for all agents by default (give one value per node for the "
                                 "example itself)"),
        ParamSpec(name="signal_other", symbol="p₀", source_symbol="ℓ_i(H | θ), θ ≠ θ_i",
                  kind="scalar-or-node-vector",
                  meaning="probability of the first signal in every state other than the agent's "
                          "marked state (one number, or one per node); equal to signal_marked the "
                          "agent's signals carry no information",
                  lower=0.0, upper=1.0, default=0.25, default_origin="chosen",
                  default_reason="as for signal_marked: the value of agent 1 of Example 2, 1/(1 + 1)²"),
        ParamSpec(name="start", symbol="start", kind="choice", choices=("seeded", "uniform"),
                  meaning="starting beliefs: 'seeded' gives the initially chosen nodes equal beliefs "
                          "in all states and all other nodes probability 0 for the true state and "
                          "equal beliefs in the rest; 'uniform' gives every node equal beliefs in all "
                          "states (the initially chosen nodes are then ignored)",
                  default="seeded", default_origin="chosen",
                  default_reason="the source fixes no prior: Theorem 3 (c) needs only one agent with "
                                 "a positive prior belief in the truth, the situation of its Example "
                                 "3; 'seeded' is the default so that the choice of initial nodes has "
                                 "an effect"),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1016/j.geb.2012.06.001",
        implemented_from="Jadbabaie, Molavi, Sandroni, Tahbaz-Salehi, 'Non-Bayesian social learning', "
                         "Games and Economic Behavior 76, 210-225 (2012); read as the working paper of "
                         "the same title by Jadbabaie, Sandroni and Tahbaz-Salehi, PIER Working Paper "
                         "10-005, 'second version', February 2010 (first version June 2009), the "
                         "submitted version listed for the DOI",
        url="https://economics.sas.upenn.edu/sites/default/files/filevault/working-papers/10-005.pdf",
        read="sections",
        locations="Sec. 3.1: states, signals, likelihoods, observational equivalence, Assumption (*); "
                  "Sec. 3.2: the network and neighbours; Sec. 3.3: the belief update (Eqs. 1 to 4) and "
                  "its two special cases (DeGroot's model without informative signals, Bayesian "
                  "agents when A is the identity); Sec. 4: Definitions 1 and 2, Propositions 1 and 2, "
                  "Theorem 3, Examples 1 to 3; Appendix A: Example 4",
        notes="Read in full: Secs. 1 to 5 and Appendix A. Not read beyond the statements of Lemmas 1 "
              "and 2: Appendix B (proofs). The published article has a fourth author and was revised "
              "after this version; the article itself was not seen, so differences between the two "
              "are not known here (REGISTRY_ISSUES 16.A.3). Implemented: the update of Eq. 3 on any "
              "network. The source leaves the states, signal spaces and likelihoods general; "
              "implemented is the family of its Example 2: two signals per agent, drawn independently "
              "across agents, each agent telling one marked state from all others. Which state an "
              "agent marks, 1 + (i mod (K − 1)), is the implementers' extension of the example (in "
              "which agent i marks θ_i and there are as many agents as false states) to any number "
              "of agents. Not implemented: signals that are correlated between agents (Example 4), "
              "more than two signals, other likelihood tables, the prior-bias variant of footnote 5. "
              "Every signal must have positive probability in every state, as the source assumes; "
              "its own Example 1 uses a perfectly informative signal, which is entered here with "
              "probabilities close to 0 and 1. The weights a_ij are general in the source; here "
              "a_ii is given and the rest is shared in proportion to the link weights. The source "
              "draws an arrow from the agent listened to towards the listener; here a link from i to "
              "j means that i listens to j, as for the other learning models of the catalogue. An "
              "agent that listens to nobody gets a_ii = 1 whatever the parameter says, because its "
              "weights must sum to 1.",
    ),
    analytic=("social_learning_update", "social_learning_without_signals", "bayes_two_signal_posterior"),
    verification=(
        _TS + "test_beliefs_follow_eq_3_along_a_run[ring-uniform]",
        _TS + "test_beliefs_follow_eq_3_along_a_run[directed-weighted-seeded]",
        _TS + "test_without_information_beliefs_follow_repeated_averaging",
        _TS + "test_agents_that_listen_to_nobody_are_bayesian",
        _TS + "test_signals_are_drawn_at_the_true_state",
        _TS + "test_example_2_everybody_learns_the_true_state",
        _TS + "test_example_1_one_sided_listening_prevents_learning",
    ),
    notes="Time counts periods. A node's state is the state of the world it finds most likely (the "
          "lowest number if several are equally likely). A run stops at the step limit (3000 periods "
          "unless another limit is given); it ends earlier only if every belief has become exactly "
          "1 for one common state. With another number of states than 8 the node states are still "
          "called 'state 0', 'state 1', and so on.",
)

GAMES2_SPECS = (ATTRACTION_LEARNING, COMPLEMENTS_GAME, SOCIAL_LEARNING)
