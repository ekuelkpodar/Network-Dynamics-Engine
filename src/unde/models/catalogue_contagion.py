"""Specs of the awareness-epidemic model on a multiplex network (PM-014) and
of spontaneous recovery (PM-191), and the reason generalized contagion
(PM-099) is blocked.

Kept in a module of their own; :mod:`unde.models.catalogue` lists them with
the others.
"""

from __future__ import annotations

from ..spec import AwarenessEpidemicRule, FailureRecoveryRule, ModelSpec, ParamSpec, SourceRef

_VA = "tests/verification/test_batch9_awareness.py::"
_VR = "tests/verification/test_batch9_recovery.py::"


def _probability(name: str, symbol: str, meaning: str, default: float | None = None, where: str = "") -> ParamSpec:
    if default is None:
        return ParamSpec(name=name, symbol=symbol, meaning=meaning, unit="probability per time step",
                         lower=0.0, upper=1.0)
    return ParamSpec(name=name, symbol=symbol, meaning=meaning, unit="probability per time step",
                     lower=0.0, upper=1.0, default=default, default_origin="source", default_reason=where)


AWARENESS_EPIDEMIC = ModelSpec(
    id="PM-014", name="Awareness–epidemic coupled", engine="E1",
    summary="A disease spreads over physical contacts while word of it spreads over a second network of "
            "the same people. Those who have heard of it are harder to infect, and the infected always "
            "know. Enough talk raises the infectiousness the disease needs to persist.",
    rule=AwarenessEpidemicRule(states=("unaware susceptible", "aware susceptible", "aware infected"),
                               inform="inform", forget="forget", infect="infect", recover="recover",
                               attenuation="attenuation"),
    params=(
        _probability("infect", "β", "probability that an infected neighbour of the contact layer infects "
                     "an unaware susceptible node in one time step (the source's β^U; it sweeps this "
                     "from 0 to 1 and states no single value)"),
        _probability("recover", "μ", "probability that an infected node recovers in one time step", 0.4,
                     "Fig. 3 caption ('The values for the recovery probabilities are δ = 0.6, and μ = 0.4')"),
        _probability("inform", "λ", "probability that an aware neighbour of the information layer makes "
                     "an unaware node aware in one time step", 0.15,
                     "Fig. 3 caption ('for a fixed value of λ = 0.15')"),
        _probability("forget", "δ", "probability that an aware node becomes unaware in one time step", 0.6,
                     "Fig. 3 caption ('The values for the recovery probabilities are δ = 0.6, and μ = 0.4')"),
        ParamSpec(name="attenuation", symbol="γ", meaning="factor by which awareness lowers the "
                  "probability of infection: an aware susceptible node is infected with probability γβ "
                  "per infected neighbour (0: aware nodes cannot be infected; 1: awareness has no effect)",
                  lower=0.0, upper=1.0, default=0.0, default_origin="source",
                  default_reason="'For the sake of simplicity, we will present the results for γ = 0' "
                                 "(all figures of the source)"),
    ),
    substrates=("multilayer",),
    source=SourceRef(
        registry_source="https://doi.org/10.1103/physrevlett.111.128701",
        implemented_from="Granell, Gomez, Arenas, 'Dynamical interplay between awareness and epidemic "
                         "spreading in multiplex networks', Phys. Rev. Lett. 111, 128701 (2013); read as "
                         "the authors' preprint arXiv:1306.4136v2 (19 Sep 2013), main text",
        url="https://arxiv.org/abs/1306.4136", read="full",
        locations="Definition of the two processes and of γ (page 2); Fig. 2: the probability trees of one "
                  "time step (awareness, then infection, then recovery); Eq. 1: r_i, q_i^A, q_i^U; Eq. 2: "
                  "the Markov chain equations; Eqs. 3-5: the onset β_c = μ/Λ_max(H); text after Eq. 5: "
                  "λ_c = δ/Λ_max(A) and β_c = μ/Λ_max(B) below it; Fig. 3 caption: δ = 0.6, μ = 0.4, "
                  "λ = 0.15, initial infected fraction 0.2, the two layers",
        notes="Read in full as the arXiv preprint (v2, dated after the journal's publication), not the "
              "journal text; the Supplemental Material was not obtained and nothing is taken from it. "
              "The order of the three stages inside a time step is that of the trees of Fig. 2 and of "
              "Eq. 2. The source does not say who is aware at the start of a simulation beyond the "
              "infected: here every node that is not infected starts unaware. The first layer of the "
              "multilayer graph carries awareness and the second the infection. The registry also "
              "lists static and adaptive substrates; the source defines the model on a two-layer "
              "multiplex only (a single network used for both layers is the special case of two equal "
              "layers). Fig. 3 itself is not reproduced point by point: the source's network is one "
              "random draw that is not published; a network built by the same recipe is used.",
    ),
    analytic=("awareness_epidemic_markov_chain", "awareness_epidemic_threshold", "awareness_onset",
              "awareness_alone_stationary"),
    verification=(
        _VA + "test_one_step_follows_the_trees_of_figure_2",
        _VA + "test_simulated_counts_match_the_exact_markov_chain[0.0-3]",
        _VA + "test_simulated_counts_match_the_exact_markov_chain[0.5-4]",
        _VA + "test_simulated_counts_match_the_exact_markov_chain[1.0-2]",
        _VA + "test_markov_chain_equations_are_eqs_1_and_2",
        _VA + "test_simulation_agrees_with_the_markov_chain_equations_as_in_figure_3",
        _VA + "test_levels_read_from_figure_3",
        _VA + "test_onset_of_the_epidemic_is_eq_5",
        _VA + "test_infection_dies_out_below_the_onset_and_persists_above",
        _VA + "test_a_run_reports_its_states_and_ends_when_all_are_unaware",
    ),
    notes="Needs a network with two layers on the same nodes: the first for talk, the second for "
          "contacts. A run starts with the chosen nodes infected and everybody else unaware.",
)

SPONTANEOUS_RECOVERY = ModelSpec(
    id="PM-191", name="Spontaneous recovery", engine="E1",
    summary="Nodes fail at random and stay failed for a while, and a node whose working neighbours are "
            "too few is likely to fail with them, for one moment at a time. The network then has two "
            "states, mostly working and mostly failed, and a small network flips between them by itself.",
    rule=FailureRecoveryRule(states=("active", "internally failed", "externally failed"),
                             internal="internal", external="external", threshold="threshold",
                             recovery="recovery"),
    params=(
        ParamSpec(name="internal", symbol="p", meaning="probability that a node suffers an internal "
                  "failure in one time step; the average internally failed share is p* = 1 − exp(−pτ)",
                  unit="probability per time step", lower=0.0, upper=1.0, default=0.003285,
                  default_origin="source",
                  default_reason="Fig. 2a (point A): p* = 0.28 with τ = 100, and p* ≡ 1 − exp(−pτ) gives "
                                 "p = −ln(1 − 0.28)/100 = 0.003285"),
        ParamSpec(name="external", symbol="r", meaning="probability that a node with at most m active "
                  "neighbours is externally failed in a time step (the source's damage conductivity)",
                  unit="probability per time step", lower=0.0, upper=1.0, default=0.8,
                  default_origin="source", default_reason="Fig. 2a (point A): r = 0.80"),
        ParamSpec(name="threshold", symbol="m", meaning="a node is at risk of external failure when at "
                  "most this many of its neighbours are active", unit="neighbours", lower=0.0, default=4.0,
                  default_origin="source",
                  default_reason="Figs. 1 and 2: m = 4, on networks where every node has k = 10 neighbours"),
        ParamSpec(name="recovery", symbol="τ", meaning="number of time steps a node stays internally "
                  "failed after its most recent internal failure", unit="time steps", lower=1.0,
                  default=100.0, default_origin="source",
                  default_reason="'In simulations we use τ = 100'"),
    ),
    substrates=("static",),
    source=SourceRef(
        registry_source="https://doi.org/10.1038/nphys2819",
        implemented_from="Majdandzic, Podobnik, Buldyrev, Kenett, Havlin, Stanley, 'Spontaneous recovery in "
                         "dynamical networks', Nature Physics 10, 34-38 (2014): the published article in "
                         "the copy on the last author's university pages, and the Supplementary "
                         "Information from the publisher's site",
        url="http://polymer.bu.edu/hes/articles/mpbkhs14.pdf", read="full",
        locations="Main text: the three assumptions (internal failure p dt, external failure r dt for "
                  "nodes with at most m active neighbours, recovery after τ and τ' = 1), τ = 100, "
                  "p* = 1 − exp(−pτ), Eq. 1 and Methods (mean field), Figs. 1 and 2 with captions "
                  "(k = 10, m = 4; critical point r = 0.637, p* = 0.386; point A: r = 0.80, p* = 0.28, "
                  "N = 100, <z> about 0.7 and 0.14). Supplementary Information A: a new internal "
                  "failure of a failed node restarts its recovery time; B: discrete time steps, every "
                  "node has probability p of a new internal failure at each step",
        notes="The journal's page is closed; the article was read in full from the copy of the published "
              "pages kept on H. E. Stanley's pages at Boston University, the Supplementary Information "
              "from the publisher. Time is discrete, as in Supplementary Information B: the registry "
              "lists continuous time. External failures last one time step (τ' = 1, the only value the "
              "source uses; longer external failures are not implemented because the source does not "
              "say whether a failed node can fail externally again). Our reading where the source is "
              "silent: all nodes are updated at once, and 'at most m active neighbours during the "
              "interval dt' counts the neighbours active in the previous time step. With it the "
              "source's mean-field values, the simulated spinodals of Fig. 1b and the two levels of "
              "Fig. 2a are reproduced. Not reproduced: how long the network stays in each state "
              "(Fig. 2d). At N = 100 the mean stay in the low state is here about e^10 time steps "
              "against about e^7 in the figure, so a run of the default length sits mostly in the "
              "low state; no test asserts these times (REGISTRY_ISSUES 12.A.3). "
              "The source does not state how a run starts; here the chosen nodes start internally "
              "failed and all others active. The registry also lists multilayer networks; the source "
              "has none. The lifetime formula (Eq. 2) and the stock-market data are not used.",
    ),
    analytic=("spontaneous_recovery_mean_field", "spontaneous_recovery_internal_share",
              "spontaneous_recovery_internal_probability"),
    verification=(
        _VR + "test_one_step_by_hand",
        _VR + "test_a_new_internal_failure_restarts_the_recovery_time",
        _VR + "test_simulated_counts_match_the_exact_markov_chain[2-1-4]",
        _VR + "test_simulated_counts_match_the_exact_markov_chain[3-0-5]",
        _VR + "test_simulated_counts_match_the_exact_markov_chain[1-2-3]",
        _VR + "test_internally_failed_share_is_p_star",
        _VR + "test_mean_field_solutions_solve_eq_1",
        _VR + "test_levels_agree_with_the_mean_field_of_eq_1_away_from_the_jumps",
        _VR + "test_spinodals_of_figure_1b",
        _VR + "test_no_hysteresis_below_the_critical_point",
        _VR + "test_a_small_network_flips_between_the_two_levels_of_figure_2a",
    ),
    notes="To start in the mostly-failed state choose all nodes as initial nodes. The defaults are the "
          "source's point A, inside the region with two states, for networks where every node has 10 "
          "neighbours.",
)

#: PM-099, attempted and not implemented
BLOCKED_CONTAGION: dict[str, str] = {
    "PM-099": "Generalized contagion: the registry's source (Dodds, Watts, Phys. Rev. Lett. 92, 218701 "
              "(2004); read in full as arXiv:cond-mat/0403699v1) states the simulation rule in one "
              "paragraph and leaves parts of it open, and its most literal reading does not give the "
              "paper's central result. The text says a dose is received 'if i is susceptible and j is "
              "infected'; simulated that way (well-mixed, 10^5 individuals, T = 10, lognormal doses "
              "of mean 1 and variance 0.433, r = ρ = 1) the steady infected fraction for d* = 0.5 is "
              "0.384, 0.697 and 0.850 at p = 0.2, 0.4 and 0.8, against 0.718, 0.985 and 1.000 from the "
              "paper's Eq. 3, which it calls exact and in agreement with its simulations. If every "
              "individual, infected or not, receives doses, the simulation gives 0.717, 0.985 and "
              "1.000: that rule fits, but it is not the one the text states, and choosing it would be "
              "choosing by fit. Also open: the dose memory of the initially infected (it decides "
              "whether a start of 0.174 or 0.175 at p = 0.445 dies out, Fig. 2b), and the order of "
              "recovery (probability r) and return to susceptible (probability ρ) inside a step. The "
              "paper refers to a longer article 'in preparation' for its simulations; that is a "
              "different paper and not an approved source. The source defines no network (random "
              "mixing), which the registry lists. Nothing was implemented; see REGISTRY_ISSUES 12.A.1.",
}
