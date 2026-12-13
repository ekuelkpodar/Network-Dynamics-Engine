"""Plain-language explanation of experience-weighted attraction learning
(PM-301), the network game with strategic complements (PM-304) and
non-Bayesian social learning (PM-234).  Hooked into :mod:`unde.explain`; each
function returns ``None`` (or nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import analytic_games2 as results
from .spec import ComplementsGameRule, MatrixGameRule, ModelSpec, SocialLearningRule


def _attraction(rule: Any) -> bool:
    return isinstance(rule, MatrixGameRule) and rule.procedure == "attraction"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if _attraction(rule):
        return [
            "Every node is a player. It plays the same two-person game with each of its neighbours, "
            "using one strategy against all of them, and its payoff is the sum of what it gets from "
            "each. The payoff matrix G says what a player using the row strategy gets from one "
            "neighbour using the column strategy.",
            "Every player keeps a number for each of its strategies, the attraction. In every period "
            "all players choose at the same time: a strategy is picked with probability proportional "
            "to exp(λ × its attraction), so a higher attraction means a more likely choice and λ "
            "says how strongly.",
            "After the period each attraction is updated with what the strategy earned, or would "
            "have earned against what the neighbours did: the payoff counts in full for the strategy "
            "that was played and with the weight δ for the others. δ = 0 learns only from payoffs "
            "actually received (reinforcement); δ = 1 treats payoffs received and forgone alike, as a "
            "player would who keeps beliefs about the others.",
            "Old attractions fade by the factor φ per period. The experience weight N, which starts "
            "at N(0) and becomes ρN + 1 each period, divides the result: new attraction = "
            "(φ × old N × old attraction + weighted payoff) / new N. With ρ = 0 attractions add up; "
            "with ρ = φ they are weighted averages of past payoffs.",
            "All players start with the same initial attractions, and the first period is drawn "
            "from them; there are no initially chosen nodes.",
            "The process has no end state, because every strategy always keeps some probability. A "
            "run stops at the step limit (200 periods unless you set another); no time limit is "
            "needed. With φ above 1 attractions grow without bound and the run is ended before the "
            "numbers overflow.",
        ]
    if isinstance(rule, ComplementsGameRule):
        return [
            "Every node is a player that chooses an effort, a number that is not negative. Effort "
            "brings a benefit α per unit and costs more and more as it grows (the term with β). "
            "Along every link the efforts of the two players reinforce each other: each unit of a "
            "neighbour's effort raises the return to one's own by λ. With γ above 0 every player's "
            "effort also lowers the return to everybody else's by γ.",
            "The model is not a process in time but an equilibrium: the efforts at which nobody "
            "gains by changing alone. It exists and is the only one when β is larger than λ times "
            "the largest eigenvalue of the network; otherwise the mutual reinforcement has no bound "
            "and the run is refused.",
            "In equilibrium a player's effort is proportional to its Bonacich centrality: the number "
            "of walks that start from it along the links, a walk of k links counted (λ/β)^k times. "
            "Effort = α × centrality / (β + γ × sum of all centralities).",
            "A run builds that count one walk length at a time: step k adds the walks of exactly k "
            "links. It ends when longer walks no longer change the sum. The step axis is the walk "
            "length, not time; no time limit is needed.",
            "The values reported at the end (efforts, centralities, the key player) do not depend on "
            "how many steps were run: they come from solving the equilibrium equations directly.",
            "There is no initial condition and no randomness: every run on the same network gives "
            "the same result.",
        ]
    if isinstance(rule, SocialLearningRule):
        return [
            "There are K possible states of the world, one of which is true. Every node is an agent "
            "holding a belief: a probability for each state.",
            "In every period each agent sees a private signal, one of two, drawn at random with "
            "chances that depend on the true state. Agent number i can tell exactly one state from "
            "the others, its marked state 1 + (i mod (K − 1)): the chance of the first signal is "
            "'signal_marked' if the marked state is true and 'signal_other' otherwise. No agent can "
            "find the truth from its own signals unless K = 2.",
            "Then all agents update at once. An agent first updates its own belief on its signal by "
            "Bayes' rule, and then takes a weighted average of that result (weight: its "
            "self-reliance) and of the beliefs its neighbours held before the period. It does not "
            "reason about where the neighbours' beliefs come from.",
            "On a directed network a link from i to j means that i listens to j. The weight not "
            "kept for itself is shared among the agents it listens to, in proportion to the link "
            "weights. An agent that listens to nobody is an ordinary Bayesian.",
            "With start 'seeded' only the initially chosen nodes consider the true state possible "
            "(they start with equal beliefs in all states; all others give the truth probability 0); "
            "with 'uniform' everybody starts with equal beliefs in all states.",
            "A node is shown in the state of the world it currently finds most likely. With the default "
            "signals learning is slow, thousands of periods on a network of some tens of nodes: a "
            "run stops at the step limit (3000 periods unless you set another); no time limit is "
            "needed. It ends earlier only if all beliefs have become exactly certain of one state.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if _attraction(rule):
        return [
            "The number of nodes on each strategy over time: from a random first period, neighbours "
            "learn to coordinate and the counts settle.",
            "The average payoff per node, which rises as neighbours come to agree; regions that "
            "settled on different strategies leave it below the best possible value.",
            "The effect of δ: with δ = 0 a player learns only about the strategy it used and can "
            "lock in early; with δ near 1 it moves quickly to what would have paid best.",
            "The effect of φ and ρ: with ρ = 0 attractions add up and choices become sharp; with "
            "ρ = φ attractions stay within the range of the payoffs and choices stay noisier.",
            "The node values attraction_0, attraction_1, ...: the attractions every player holds "
            "at the end.",
        ]
    if isinstance(rule, ComplementsGameRule):
        return [
            "The node values 'effort' and 'centrality': well connected nodes, and nodes with well "
            "connected neighbours, work more.",
            "Total effort as walk lengths are added: it rises towards the equilibrium value, the "
            "faster the further λ is from its upper bound.",
            "The key player (scalar key_player, node value 'intercentrality'): the node whose "
            "removal lowers total effort most. It need not be the most active node "
            "(most_active_node).",
            "The effect of λ: close to its upper bound, efforts and their differences between nodes "
            "grow very large.",
            "The effect of adding links: total effort rises with every link added (the source's "
            "Theorem 2).",
        ]
    if isinstance(rule, SocialLearningRule):
        return [
            "The mean and the lowest belief in the true state: on a strongly connected network both "
            "go to 1, although no agent could learn the truth alone.",
            "The largest disagreement between two agents' beliefs in a state, which falls to 0: "
            "the agents come to agree.",
            "The number of nodes that find each state most likely: false states drop out one after "
            "another as the agents who can tell them from the truth gather evidence.",
            "With start 'seeded' and a single chosen node: beliefs in the truth start at 0 almost "
            "everywhere and still take over, spreading from that node.",
            "A directed network on which some agent is listened to but listens to nobody: the others "
            "can be held away from the truth for ever (the source's Example 1).",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the sources say about the chosen parameters."""
    rule = spec.rule
    if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 1:
        return []
    try:
        if _attraction(rule):
            return _attraction_hints(rule, graph, p)
        if isinstance(rule, ComplementsGameRule):
            return _complements_hints(rule, graph, p)
        if isinstance(rule, SocialLearningRule):
            return _learning_hints(rule, graph, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []


def _attraction_hints(rule: Any, graph: Any, p: dict[str, Any]) -> list[str]:
    flat = np.asarray(p[rule.payoffs], np.float64).ravel()
    k = round(float(np.sqrt(flat.size)))
    if k * k != flat.size or k < 2:
        return []
    first = np.broadcast_to(np.atleast_1d(np.asarray(p[rule.initial_attractions], np.float64)), (k,))
    lam, phi, rho = float(p[rule.sensitivity]), float(p[rule.decay]), float(p[rule.experience_decay])
    delta, weight = float(p[rule.imagination]), float(p[rule.initial_experience])
    q = results.attraction_choice_probabilities(first, lam)
    out = ["In the first period every player picks its strategies with probabilities "
           + ", ".join(_fmt(float(x)) for x in q) + " (exact, the source's Eq. 10 at the initial "
           "attractions)."]
    if phi < 1.0 and rho < 1.0:
        factor = results.attraction_steady_state(1.0, phi, rho)
        out.append(f"A strategy that keeps earning the same weighted payoff ends with an attraction "
                   f"of {_fmt(factor)} times that payoff ((1 − ρ)/(1 − φ), the source's Sec. 3.2), so "
                   f"a lasting payoff difference of 1 per period ends as odds of "
                   f"exp({_fmt(lam * factor)}) to 1 between two strategies.")
    elif phi >= 1.0 and rho < phi:
        out.append("With φ at least 1 and ρ below φ attractions keep growing, so choices become "
                   "ever sharper.")
    if delta == 0.0 and rho == 0.0 and weight == 1.0:
        out.append("With δ = 0, ρ = 0 and N(0) = 1 this is cumulative choice reinforcement: only "
                   "the strategy played is reinforced, by the payoff received (the source's Eq. 4).")
    elif delta == 1.0 and rho == phi:
        out.append("With δ = 1 and ρ = φ this is weighted fictitious play: the attractions are the "
                   "expected payoffs against beliefs that count past play of the others with the "
                   "weight φ per period of age, provided the initial attractions are expected "
                   "payoffs under some prior (the source's Sec. 2.3).")
    else:
        out.append(f"δ = {_fmt(delta)}: a payoff the player did not receive, because it played "
                   "another strategy, counts that fraction of a payoff received.")
    if rho < 1.0 and weight > 1.0 / (1.0 - rho) + 1e-12:
        out.append(f"N(0) is above its long-run value 1/(1 − ρ) = {_fmt(1.0 / (1.0 - rho))}, so the "
                   "experience weight falls over time and later payoffs count more than earlier "
                   "ones; the source's estimates keep N(0) at or below that value.")
    return out


def _complements_hints(rule: ComplementsGameRule, graph: Any, p: dict[str, Any]) -> list[str]:
    from .engines.e3_complements import INVERSE_LIMIT, largest_eigenvalue

    alpha, beta = float(p[rule.benefit]), float(p[rule.concavity])
    gamma, lam = float(p[rule.substitution]), float(p[rule.complementarity])
    if beta <= 0.0:
        return []
    g = sp.csr_array(graph.to_scipy(), dtype=np.float64)
    mu = largest_eigenvalue(g)
    if mu <= 0.0:
        return [f"The network has no links: every player's effort is α / (β + γ × number of players) "
                f"= {_fmt(alpha / (beta + gamma * graph.n_nodes))}."]
    bound = beta / mu
    out = [f"The largest eigenvalue of this network is about {_fmt(mu)}, so an equilibrium exists, "
           f"and is the only one, for λ below {_fmt(bound)} (β / largest eigenvalue, the source's "
           f"Theorem 1); here λ = {_fmt(lam)}"
           + (", inside the range." if lam < bound else ", outside the range: the run is refused.")]
    if lam >= bound or graph.n_nodes > INVERSE_LIMIT:
        return out
    a = lam / beta
    b = results.bonacich_centrality(g, a)
    c = results.intercentrality(g, a)
    total = float(b.sum())
    effort = alpha * total / (beta + gamma * total)
    out.append(f"Total equilibrium effort is {_fmt(effort)} (exact, the source's Eq. 4); without any "
               f"links it would be {_fmt(alpha * graph.n_nodes / (beta + gamma * graph.n_nodes))}.")
    key, top = int(np.argmax(c)), int(np.argmax(b))
    rest = total - float(c[key])
    out.append(f"The key player is node {key}: removing it lowers total effort to "
               f"{_fmt(alpha * rest / (beta + gamma * rest))} (the source's Theorem 3). The most "
               f"active player is node {top}"
               + ("." if key == top or np.isclose(c[key], c[top]) else ", a different one."))
    return out


def _learning_hints(rule: SocialLearningRule, graph: Any, p: dict[str, Any]) -> list[str]:
    n = int(graph.n_nodes)
    k, truth = int(p[rule.n_states]), int(p[rule.truth])
    if not (2 <= k and 0 <= truth < k):
        return []
    marked = 1 + np.arange(n) % (k - 1)
    informative = np.broadcast_to(np.asarray(p[rule.signal_marked], np.float64), (n,)) != np.broadcast_to(
        np.asarray(p[rule.signal_other], np.float64), (n,))
    reliance = np.broadcast_to(np.asarray(p[rule.self_reliance], np.float64), (n,))
    parts, _ = connected_components(sp.csr_array(graph.to_scipy()), directed=True, connection="strong")
    # a false state is told from the truth by an informative agent marking it, or marking the truth
    sees_truth = bool(np.any(informative & (marked == truth)))
    hidden = [s for s in range(k) if s != truth
              and not (sees_truth or np.any(informative & (marked == s)))]
    out: list[str] = []
    alone = int(np.count_nonzero(informative & (marked == truth))) if k > 2 else int(informative.sum())
    out.append(f"{alone} of the {n} agents could learn the true state from their own signals alone; "
               "every other agent cannot tell the truth from at least one other state.")
    problems = []
    if parts > 1:
        problems.append("the network is not strongly connected (some agent cannot be reached from "
                        "some other along the links)")
    if np.any(reliance <= 0.0):
        problems.append("some agents have self-reliance 0 and ignore their signals")
    if hidden:
        problems.append(f"no agent can tell state {hidden[0]} from the true state"
                        + (f" (and {len(hidden) - 1} more such states)" if len(hidden) > 1 else ""))
    if problems:
        out.append("The source's Theorem 3 does not apply here, because " + "; ".join(problems)
                   + ". Learning the truth is then not guaranteed.")
    else:
        out.append("The conditions of the source's Theorem 3 hold on this network (strongly "
                   "connected, positive self-reliance, every false state told from the truth by "
                   "some agent): if at least one agent starts with a positive belief in the truth, "
                   "all agents' beliefs in the true state go to 1 with probability 1.")
    if p[rule.start] == "seeded":
        out.append("Start 'seeded': only the initially chosen nodes give the truth a positive "
                   "probability at the start. One such node is enough for the theorem.")
    out.append("If no signal carried information (signal_marked = signal_other) the beliefs would "
               "follow repeated averaging, belief(t) = Aᵗ belief(0), the model of DeGroot (the "
               "source's Sec. 3.3).")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """What stops a run of one of these models before it starts and depends on
    the network as well as on the parameters (for the complements game: a
    decay at or above 1 / largest eigenvalue), as sentences for the check an
    interface makes.  Empty for every other model."""
    if not isinstance(rule, (ComplementsGameRule, SocialLearningRule)):
        return []
    if getattr(graph, "kind", "none") != "static" or not graph.n_nodes:
        return []
    from .engines import engine_for
    from .engines.stepped import SteppedEngine

    engine = engine_for(spec.engine, rule)
    assert isinstance(engine, SteppedEngine)
    try:
        engine.check_params(spec, p, rule)
    except ValueError:
        return []  # reported by the general parameter check
    try:
        engine._check(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
