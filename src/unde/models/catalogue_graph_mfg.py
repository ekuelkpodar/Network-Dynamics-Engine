"""Specification of the mean field game on a graph of batch B13 (PM-438, engine E13).
Listed in :data:`unde.models.catalogue.SPECS`.
"""

from __future__ import annotations

from ..spec import GraphMfgRule, ModelSpec, SourceRef
from ._b13 import p, wiring

_T = "tests/verification/test_b13_graph_mfg.py::"
_R = wiring("horizon", "kappa", "aversion", "terminal_aversion", "prize", "start", "target",
            "time_steps", "iterations", "tolerance", "damping")

GRAPH_MFG = ModelSpec(
    id="PM-438", name="Mean-field game on a graph", engine="E13",
    summary="A huge crowd of identical players moves around the nodes of a network. Each "
            "player chooses how fast to hop to neighbouring nodes, paying more to move out of a "
            "crowded node, disliking crowded places along the way and wanting to end at a "
            "prized node when time runs out. Everyone plans against the crowd that everyone's "
            "plans create, and the result is an equilibrium where nobody gains by changing "
            "plan alone. Crowd aversion makes that equilibrium unique, whatever the congestion.",
    rule=GraphMfgRule(**_R),
    variants={
        "spread_start": GraphMfgRule(**_R, start_spread=True),
        "guess_at_target": GraphMfgRule(**_R, initial_guess="at_target"),
    },
    substrates=("static",),
    params=(
        p("horizon", "T", "length of the game", 1.0, "one time unit", lower=1e-6, upper=1e4),
        p("kappa", "kappa", "congestion: moving out of node i costs (1 + kappa m_i)/2 times the "
          "squared jump rates", 1.0, "one, so a node holding everybody doubles the cost",
          upper=1e4),
        p("aversion", "c", "running crowd aversion: payoff -c m_i per unit time at node i", 1.0,
          "one, comparable to the prize", upper=1e4),
        p("terminal_aversion", "c_T", "crowd aversion at the horizon: payoff -c_T m_i(T)", 1.0,
          "one", upper=1e4),
        p("prize", "G", "terminal payoff of the target node", 1.0, "one", upper=1e4),
        p("start", "i_0", "node where everyone starts", 0.0, "node 0", upper=1e9),
        p("target", "i_*", "node that pays the prize (-1: the last node)", -1.0, "the last node",
          lower=-1.0, upper=1e9),
        p("time_steps", "K", "time steps on [0, T] (raised if needed for a monotone scheme)",
          200.0, "two hundred", lower=1.0, upper=1e6),
        p("iterations", "iterations", "most rounds of fictitious play", 400.0, "four hundred",
          lower=1.0, upper=1e6),
        p("tolerance", "tol", "stop once the distribution changes by less than this in a round",
          1e-6, "one in a million", lower=0.0, upper=1.0),
        p("damping", "theta", "weight of the new distribution in each round (0: fictitious play, "
          "weight 1/(k+1))", 0.5, "one half, which settles in a few dozen rounds here",
          upper=1.0),
    ),
    source=SourceRef(
        registry_source="https://doi.org/10.1007/s00245-014-9280-2",
        implemented_from="O. Guéant, 'Existence and uniqueness result for mean field games with "
                         "congestion effect on graphs', Appl. Math. Optim. 72 (2015) 291-303, "
                         "read as arXiv:1110.3442v4 (7 May 2014)",
        url="https://arxiv.org/abs/1110.3442v4",
        read="full",
        locations="Section 1.1 (players, controls, costs L, payoffs f and g, assumptions), "
                  "Section 1.2 (Definition 1, Nash-MFG equilibrium; Definition 2, the G-MFG "
                  "equations), Section 2 (Lemma 1 comparison principle, Theorem 1 existence and "
                  "the a priori bound), Section 3 (Theorem 2 uniqueness and the matrix M)",
        substitute=False,
        notes="Read from the arXiv version 4, posted seven months before the journal version and "
              "carrying its title; the publisher's text was not read. The paper proves existence "
              "and uniqueness for general L, f and g and gives no example, no numbers and no "
              "numerical method: the quadratic congestion cost, the linear crowd aversion, the "
              "prize at one node and the fictitious-play solver are all chosen here, so that the "
              "paper's hypotheses (strict convexity, super-linearity, monotone f and g, M >= 0) "
              "hold and its statements can be checked.",
    ),
    analytic=("mfg_a_priori_bound", "mfg_uniqueness_matrix", "mfg_deviation_value"),
    verification=(
        _T + "test_solution_satisfies_both_halves_of_the_equations",
        _T + "test_value_respects_the_a_priori_bound",
        _T + "test_equilibrium_is_unique_from_different_guesses",
        _T + "test_uniqueness_matrix_is_positive",
        _T + "test_no_player_gains_by_deviating",
        _T + "test_congestion_and_aversion_spread_the_crowd",
    ),
)

GRAPH_MFG_SPECS = (GRAPH_MFG,)
