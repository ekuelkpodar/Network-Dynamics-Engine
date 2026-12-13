"""Plain-language explanation of three models of learning: log-linear strategy
revision (PM-114), regret matching (PM-303) and learning from neighbours
(PM-272).  Hooked into :mod:`unde.explain`; each function returns ``None`` (or
nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_learning as results
from .spec import MatrixGameRule, ModelSpec, NeighbourLearningRule

_GAME = ("Every node is a player. It plays the same two-person game with each of its neighbours, "
         "using one strategy against all of them, and its payoff is the sum of what it gets from "
         "each. The payoff matrix G says what a player using the row strategy gets from one "
         "neighbour using the column strategy.")


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, NeighbourLearningRule):
        return [
            "Every node is an agent that chooses, in every period, between a known action and a new "
            "one. The known action pays 1 or 0 with equal chances. The new action pays 1 with "
            "probability θ if it is good and with probability 1 − θ if it is bad; the agents do not "
            "know which it is.",
            "Every agent holds a belief: its probability that the new action is good. It takes the "
            "new action when that belief is at least 1/2 and the known action otherwise. It does "
            "not experiment for the sake of learning.",
            "After each period an agent sees the results of its own trial and of the trials of the "
            "agents it observes: its neighbours, or on a directed network the nodes its links point "
            "to. It updates its belief by Bayes' rule: every success of the new action it sees "
            "multiplies the odds that the action is good by θ / (1 − θ), every failure divides them "
            "by the same number. Results of the known action teach nothing.",
            "Agents learn only from results, not from what others choose: seeing a neighbour take "
            "the new action is not by itself a reason to follow.",
            "At the start the chosen nodes hold the belief 'prior_seeded' and all others "
            "'prior_others'; an explicit list of starting beliefs can be given instead.",
            "If at some moment nobody takes the new action, no new information can arrive and the "
            "run ends: the new action is given up for good, even if it is the better one. Otherwise "
            "the run goes on until the step limit (500 periods unless you set another); no time "
            "limit is needed.",
        ]
    if not isinstance(rule, MatrixGameRule) or rule.procedure == "attraction":
        return None  # the attraction procedure is explained in explain_games2
    start = ("At the start the chosen nodes use strategy 1 and all others strategy 0; with start "
             "'uniform' every node gets a strategy at random instead.")
    if rule.procedure == "log-linear":
        return [
            _GAME,
            "Every node reconsiders its strategy at random moments, on average once per unit of "
            "time, independently of the others (so two nodes never revise at the same instant).",
            "A revising node looks at what its neighbours are doing now and picks a strategy at "
            "random: the probability of a strategy is proportional to exp(β × the payoff it would "
            "bring). With β = 0 the choice is blind; the larger β, the more surely the node picks "
            "its best reply. Its own current strategy has no special standing.",
            start,
            "The process never stops: even a state in which everybody plays a best reply is left "
            "again by chance. A run therefore needs a time limit (max_time).",
        ]
    return [
        _GAME,
        "The game is repeated period after period, all nodes choosing at the same time. Each node "
        "remembers, for every pair of its strategies j and k, how much more it would have earned on "
        "average per period if it had used k in every past period in which it used j, the others "
        "playing as they did. If that number is positive it is the node's regret for j against k.",
        "A node that used j in the last period switches to k with probability regret(j, k) / μ, and "
        "repeats j with the remaining probability. So it only moves to strategies that would have "
        "done better, more readily the larger the regret, and it always has a chance of staying.",
        "μ is the 'inertia' times the smallest value that keeps these probabilities valid on this "
        "network: (strategies − 1) × largest number of neighbours × largest payoff difference "
        "between two strategies against the same strategy.",
        start,
        "Time counts periods. The run ends by itself when play has reached an equilibrium in which "
        "no node regrets its current strategy; otherwise it stops at the step limit (1000 periods "
        "unless you set another). No time limit is needed.",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, NeighbourLearningRule):
        return [
            "The number of agents on the new action over time: with a good new action and a few "
            "believers it typically grows slowly at first, then faster as adopting regions meet, and "
            "levels off (an S-shaped curve).",
            "Whether the run ends with everybody on the known action although the new one is "
            "better. In an ensemble, the share of runs with all_known_action = 1 is the probability "
            "of that failure; it falls quickly as the number of independent early adopters grows.",
            "The mean belief, and on the network the beliefs of single agents: agents near early "
            "adopters are convinced first.",
            "The effect of agents that everybody observes: a few bad results of theirs can turn the "
            "whole population away at once.",
            "The same network with a larger θ: results are more informative and the new action "
            "spreads faster.",
        ]
    if not isinstance(rule, MatrixGameRule) or rule.procedure == "attraction":
        return None
    if rule.procedure == "log-linear":
        return [
            "The number of nodes on each strategy over time. In a coordination game with large β "
            "the population ends up almost entirely on the risk-dominant strategy, even from a "
            "start on the other one.",
            "The time shares of the strategies (scalars time_share_...): over a long run they "
            "approach the stationary probabilities.",
            "The average payoff per node, which rises as neighbours coordinate.",
            "The effect of β: near 0 the strategies are used about equally; as it grows the "
            "pattern sharpens, and changes of the whole population become rare and sudden.",
        ]
    return [
        "The largest regret of any node, which falls towards 0: this is the source's main result, "
        "and it means that the frequencies of play approach a correlated equilibrium.",
        "The number of nodes on each strategy: it may keep changing even while the regrets vanish, "
        "because only the long-run frequencies settle, not the play itself.",
        "Whether the run settles (scalar 'settled'): that happens only at a pure equilibrium of "
        "the game.",
        "The effect of the inertia: a larger value means fewer switches per period and a slower "
        "fall of the regrets.",
    ]


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the exact results of the sources say about the chosen parameters."""
    rule = spec.rule
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return []
    if isinstance(rule, NeighbourLearningRule):
        return _learning_hints(rule, graph, p)
    if not isinstance(rule, MatrixGameRule) or rule.procedure == "attraction":
        return []
    try:
        g = results._matrix(np.asarray(p[rule.payoffs], np.float64).ravel())
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    k = g.shape[0]
    degree = np.asarray(graph.out_degree)
    out: list[str] = []
    pure = [v for v in range(k) if g[v, v] >= g[:, v].max()]
    if rule.procedure == "log-linear":
        beta = float(p[rule.sensitivity])
        if results.matrix_game_potential(g) is None:
            out.append("This payoff matrix has no potential (the source's Definition 6.3): the "
                       "long-run distribution has no closed form.")
        else:
            out.append("This payoff matrix has a potential (the source's Definition 6.3): in the long "
                       "run a configuration has probability proportional to exp(β × potential), "
                       "exactly, on any finite network (the source's Gibbs state, Eqs. 6.1 and 6.3).")
        if k == 2:
            best = results.risk_dominant_strategy(g)
            if best is not None:
                out.append(f"This is a coordination game and strategy {best} is risk dominant: as β "
                           "grows the population is almost surely found on it in the long run, "
                           "whatever the start (the source's Theorem 5.3).")
        typical = int(np.median(degree)) if degree.size else 0
        if typical > 0:
            for v in range(k):
                counts = np.zeros(k)
                counts[v] = typical
                q = results.logit_choice_probabilities(g, counts, beta)
                reply = int(np.argmax(g[:, v]))
                out.append(f"A node whose {typical} neighbours all use strategy {v} picks its best "
                           f"reply (strategy {reply}) with probability {_fmt(float(q[reply]))} at "
                           f"β = {_fmt(beta)} (exact, the source's Eq. 2.3).")
                if len(out) >= 4:
                    break
        return out
    bound = results.regret_matching_inertia_bound(g, int(degree.max()) if degree.size else 0)
    if bound > 0:
        mu = float(p[rule.inertia]) * bound
        out.append(f"On this network μ must exceed {_fmt(bound)} (the source's footnote 5); with this "
                   f"inertia μ = {_fmt(mu)}, so a node switches with probability at most "
                   f"{_fmt(bound / mu)} in a period.")
    else:
        out.append("With no links, or with payoffs that do not depend on the strategy, nobody ever "
                   "has a regret and play never changes.")
    out.append("The largest regret tends to 0 with probability 1, for any game (the source's Main "
               "Theorem with the Proposition of its Sec. 3). The source gives no rate for this "
               "procedure; for a related one the regrets fall as 1/√(periods).")
    if pure:
        names = " or ".join(str(v) for v in pure)
        out.append(f"Between two players, both using strategy {names} is an equilibrium; play can "
                   "settle only at an equilibrium in pure strategies of the whole network.")
    else:
        out.append("Between two players no pair of equal strategies is an equilibrium, so "
                   "neighbours do better by differing.")
    return out


def _learning_hints(rule: NeighbourLearningRule, graph: Any, p: dict[str, Any]) -> list[str]:
    try:
        theta = float(p[rule.success])
        seeded, others = float(p[rule.prior_seeded]), float(p[rule.prior_others])
        need_seeded = results.learning_observations_needed(seeded, theta)
        need_others = results.learning_observations_needed(others, theta)
    except (ValueError, TypeError, KeyError):
        return []
    out: list[str] = []
    if need_seeded <= 0:
        ruin = results.learning_ruin_probability(seeded, theta)
        out.append(f"A chosen node starts on the new action and gives it up once the failures it has "
                   f"seen exceed the successes by {1 - need_seeded}. Alone, without anyone to observe, "
                   f"it would sooner or later give up a good new action with probability "
                   f"{_fmt(ruin)} (exact: ((1 − θ)/θ) to that power).")
    else:
        out.append(f"A chosen node starts on the known action: it would need to see {need_seeded} more "
                   "successes than failures of the new action before trying it.")
    if need_others > 0:
        out.append(f"Any other node starts on the known action and tries the new one once it has seen "
                   f"{need_others} more successes than failures among the agents it observes.")
    else:
        out.append("The other nodes also start on the new action.")
    if p[rule.truth] == "better":
        out.append(f"The new action is the better one. Each trial an agent sees is a success with "
                   f"probability {_fmt(theta)}, so what it has seen drifts upwards by "
                   f"{_fmt(2 * theta - 1)} per observed trial on average. On a connected network all "
                   "agents end up with the same expected payoff (the source's Theorem 3.2): all on "
                   "the new action, or all on the known one.")
    else:
        out.append("The new action is the worse one: every group of agents that tries it gives it up "
                   "in the end, with probability 1.")
    return out
