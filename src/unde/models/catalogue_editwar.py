"""Spec of the collaborative edit-conflict model (PM-315).

Kept in a module of its own; :mod:`unde.models.catalogue` lists it with the
others.  The model was blocked first (REGISTRY_ISSUES 13.D.2): the start the
source describes does not give the three opinion groups its results rest on.
It is built here with a start of three groups given as parameters, which the
owner approved (DECISIONS D-054, O-33); see REGISTRY_ISSUES 14.G.
"""

from __future__ import annotations

from ..spec import AgentRule, ModelSpec, ParamSpec, SourceRef

_V = "tests/verification/test_batch11_editwar.py::"

_START = ("chosen, not from the source: the source starts from the groups that bounded-confidence "
          "dynamics forms out of uniformly random opinions and does not give their sizes or positions; "
          "simulated, that start gives two large groups, not the three the source describes "
          "(REGISTRY_ISSUES 13.D.2). A start of three groups given as parameters was approved by the "
          "owner (DECISIONS O-33). ")

EDIT_CONFLICT = ModelSpec(
    id="PM-315", name="Collaborative edit-conflict model", engine="E12",
    summary="Editors with different opinions work on one shared text. Two editors with similar opinions "
            "move towards each other; an editor who cannot accept the text rewrites it towards their own "
            "view, and an editor who can accept it moves towards the text. Depending on how tolerant the "
            "text's readers are and how far one edit moves it, a mainstream holds the text in place for "
            "an extremely long time, or swings to one extreme, or draws the extremists in.",
    rule=AgentRule(model="shared-medium"),
    params=(
        ParamSpec(name="eps_A", symbol="ε_A", source_symbol="epsilon_A", lower=0.0, upper=1.0,
                  meaning="tolerance of the medium: an agent further than this from the medium's opinion "
                          "changes the medium; an agent within it moves towards the medium",
                  default=0.075, default_origin="source",
                  default_reason="Fig. 2, regime II: (ε_A, μ_A) = (0.075, 0.45); regime I is (0.075, 0.2) "
                                 "and regime III (0.15, 0.7)"),
        ParamSpec(name="mu_A", symbol="μ_A", source_symbol="mu_A", lower=0.0, upper=1.0,
                  meaning="convergence parameter of the medium: the fraction of the difference by which "
                          "the medium moves towards a dissatisfied agent, or a satisfied agent towards "
                          "the medium",
                  default=0.45, default_origin="source",
                  default_reason="Fig. 2, regime II: (ε_A, μ_A) = (0.075, 0.45); the section on agent "
                                 "replacement fixes μ_A = 0.1"),
        ParamSpec(name="eps_T", symbol="ε_T", source_symbol="epsilon_T", lower=0.0,
                  meaning="tolerance between agents: two agents who meet move towards each other only if "
                          "their opinions differ by less than this (above 0)",
                  default=0.2, default_origin="source",
                  default_reason="'For the sake of simplicity we fix ε_T = 0.2' (before 'Fixed agent pool')"),
        ParamSpec(name="mu_T", symbol="μ_T", source_symbol="mu_T", lower=0.0, upper=0.5,
                  meaning="convergence parameter between agents: the fraction of their difference by which "
                          "each of two agents moves towards the other (0.5: both take the midpoint)",
                  default=0.5, default_origin="source",
                  default_reason="'and μ_T = 0.5 (implying a fair compromise of opinions)' (same sentence)"),
        ParamSpec(name="p_new", symbol="p_new", source_symbol="p_new", lower=0.0, upper=1.0,
                  meaning="agent replacement: probability, in every time step before the interactions, "
                          "that an agent is replaced by a new one with an opinion drawn uniformly from "
                          "[0, 1] (0: the agent pool is fixed)",
                  default=0.0, default_origin="source",
                  default_reason="version (i) of the source, the fixed agent pool; version (ii), 'Agent "
                                 "replacement', uses N p_new = 4 (Fig. 1 insets) and p_new = 0.01 (Fig. 4 "
                                 "inset)"),
        ParamSpec(name="share_low", symbol="n_-", source_symbol="n_-", lower=0.0, upper=1.0,
                  meaning="start: share of the agents in the extremist group at position_low",
                  default=0.15, default_origin="chosen",
                  default_reason=_START + "0.15: 'small extremist groups'; among the equal shares tried "
                                 "(0.05, 0.1, 0.15, 0.2) all gave the three regimes of Fig. 2; at 0.15 and "
                                 "0.2 the relaxation time of regime II changes little with the number of "
                                 "agents (the source: independent of N), at 0.05 and 0.1 it grows"),
        ParamSpec(name="share_high", symbol="n_+", source_symbol="n_+", lower=0.0, upper=1.0,
                  meaning="start: share of the agents in the extremist group at position_high",
                  default=0.15, default_origin="chosen",
                  default_reason=_START + "0.15, equal to share_low: the source's analysis of regimes I "
                                 "and II takes n_- = n_+ (Fig. 3a, solid lines)"),
        ParamSpec(name="position_low", symbol="x_-", source_symbol="x_-", lower=0.0, upper=1.0,
                  meaning="start: opinion of the lower extremist group",
                  default=0.0, default_origin="chosen",
                  default_reason=_START + "0: the source's analysis of regime III takes the extremists "
                                 "at a distance 1/2 from a mainstream at 1/2"),
        ParamSpec(name="position_mainstream", symbol="x_0", source_symbol="x_0", lower=0.0, upper=1.0,
                  meaning="start: opinion of the mainstream group, which holds all agents not in the two "
                          "extremist groups",
                  default=0.5, default_origin="chosen",
                  default_reason=_START + "1/2: the source's analysis has the mainstream at 1/2 ('a "
                                 "stationary state where the opinion of the mainstream group is at 1/2')"),
        ParamSpec(name="position_high", symbol="x_+", source_symbol="x_+", lower=0.0, upper=1.0,
                  meaning="start: opinion of the upper extremist group",
                  default=1.0, default_origin="chosen",
                  default_reason=_START + "1: the source's analysis of regime III takes the extremists "
                                 "at a distance 1/2 from a mainstream at 1/2"),
    ),
    substrates=("none",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.110.088701",
        implemented_from="Török, Iñiguez, Yasseri, San Miguel, Kaski, Kertész, 'Opinions, Conflicts and "
                         "Consensus: Modeling Social Dynamics in a Collaborative Environment', Phys. Rev. "
                         "Lett. 110, 088701 (2013); read as the authors' preprint arXiv:1207.4914v2 "
                         "(22 Nov 2012), the TeX source with the Supplementary Material appended to it",
        url="https://arxiv.org/abs/1207.4914v2", read="full",
        locations="Model (before 'Fixed agent pool'): Eq. (1), the pair rule for |x_i - x_j| < ε_T; the "
                  "medium rule, A -> A + μ_A (x_i - A) if |x_i - A| > ε_A and x_i -> x_i + μ_A (A - x_i) "
                  "if |x_i - A| <= ε_A; 'N pairs of agent-agent and agent-medium interactions are "
                  "performed in each time step'; consensus when all agents are within the tolerance of "
                  "the medium; Eq. (2), the conflict measure S; ε_T = 0.2, μ_T = 0.5. 'Fixed agent "
                  "pool': consensus is always reached for finite N; the limit of oscillation "
                  "ε_A* = 1/(2 - μ_A); regimes I to III (Figs. 2 and 3); the boundary of regime III, "
                  "μ_A = 1 - ε_A/(1/2 - ε_A). 'Agent replacement': p_new, μ_A = 0.1, Figs. 1 (insets) "
                  "and 4. Supplementary Material: the medium starts 'random and uniformly "
                  "distributed'; the relaxation time for ε_A > 0.25",
        notes="The whole preprint was read, with its figures. Chosen here, because the source does not "
              "say or cannot be followed: (1) The start. The source runs bounded confidence from "
              "uniformly random opinions 'until opinion groups are formed' and says this gives 'one large "
              "mainstream and two small extremist groups'. Simulated, it gives two large groups at about "
              "0.27 and 0.73, from which the source's regimes do not appear (REGISTRY_ISSUES 13.D.2). "
              "Here the run starts from three groups whose shares and positions are parameters, all "
              "marked as chosen (the owner's decision O-33). (2) The order within a time step: N times "
              "one random pair of agents followed by one random agent meeting the medium; the source "
              "says only 'N pairs of agent-agent and agent-medium interactions'. (3) The two agents of a "
              "pair are distinct, and the agent that meets the medium is drawn independently of the pair. "
              "(4) Consensus is tested at the end of each time step, so the relaxation time is a whole "
              "number of time steps. (5) Replacement: 'the probability for an agent to be replaced by a "
              "new one with random opinion before the interactions' is read as: at the start of every "
              "time step, each agent independently, the new opinion uniform on [0, 1] as at "
              "initialisation. (6) A conflict period, for the count reported with replacement, is a run "
              "of consecutive time steps in each of which the medium moved; the source defines a "
              "conflict as 'the period between two plateaus of S' without saying how long a plateau must "
              "be. The medium's start, uniform on [0, 1], is from the Supplementary Material. Not "
              "implemented: the start by bounded confidence from random opinions (an explicit list of "
              "opinions can be given from Python instead). What the chosen start reproduces and what it "
              "does not is recorded in REGISTRY_ISSUES 14.G.1: the three regimes of Fig. 2 appear; in "
              "regime I no run reached consensus, so the stated exponential growth of the relaxation "
              "time with N could not be measured. The registry row claims a static network; the source "
              "has none (any two agents can meet), and the model runs without a network.",
    ),
    analytic=("medium_oscillation_limit", "medium_regime3_boundary", "medium_moves_to_tolerance"),
    verification=(
        _V + "test_medium_meeting_by_hand",
        _V + "test_time_step_matches_independent_implementation",
        _V + "test_agents_of_one_opinion_pull_the_medium_geometrically",
        _V + "test_oscillation_limit_of_the_source",
        _V + "test_medium_moves_one_way_above_the_oscillation_limit",
        _V + "test_medium_reverses_below_the_oscillation_limit",
        _V + "test_regime_three_boundary_of_the_source",
        _V + "test_without_the_medium_it_is_bounded_confidence",
        _V + "test_consensus_is_an_end_state",
        _V + "test_replacement_rate_and_conflict_measure",
        _V + "test_three_regimes_of_fig_2_with_the_chosen_start",
        _V + "test_conflict_rate_peaks_at_the_tolerance_of_fig_4",
        _V + "test_three_groups_start",
    ),
    notes="There is no network; the number of agents is the run's count. One step of the engine is one "
          "time step of the source (N pair meetings and N meetings with the medium). With a fixed agent "
          "pool the run ends at consensus, when every agent is within the medium's tolerance; in regime I "
          "that does not happen in any run of feasible length, and the run stops at the step limit. With "
          "replacement (p_new > 0) there is no end state and the run always goes to the step limit. The "
          "start is three groups (see the parameters); from Python an explicit list of opinions can be "
          "given instead (init mode 'values').",
)

EDITWAR_SPECS = (EDIT_CONFLICT,)
