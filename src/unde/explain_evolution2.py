"""Plain-language explanation of selection on graphs (PM-057), indirect
reciprocity by image scoring (PM-274) and the grammar-learning equation
(PM-054).  Hooked into :mod:`unde.explain`; each function returns ``None`` (or
nothing) for rules that are not this module's.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_evolution2 as results
from .spec import GraphSelectionRule, ImageScoringRule, ModelSpec, OdeRule

#: largest network for which the hints build the dense matrix of weights
DENSE_LIMIT = 2000


def _grammar(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "replicator-mutator"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GraphSelectionRule):
        return [
            "Every node holds one individual, a resident or a mutant. Residents have fitness 1 and "
            "mutants fitness r. The initially chosen nodes hold mutants (by default one node, "
            "chosen at random).",
            "In an elementary event one individual reproduces: its offspring, of the same type, "
            "takes the place of the individual on a node that the parent's node has a link to. The "
            "population size never changes. On a directed network offspring travel along the "
            "direction of the links.",
            "With update 'vertex' the parent is chosen among all individuals with probability "
            "proportional to its fitness, and the node that receives the offspring is chosen among "
            "the parent's out-neighbours in proportion to the link weights (equally likely without "
            "weights). An individual on a node without outgoing links can be chosen, and then "
            "nothing happens.",
            "With update 'edge' a link is chosen with probability proportional to its weight times "
            "the fitness of the individual at its start, and that individual's offspring replaces "
            "the individual at the link's end.",
            "A step of the run is N elementary events, N being the number of nodes: one generation.",
            "The run ends when every node holds the same type: the mutants have taken over "
            "(fixation) or have died out. No time limit is needed; a run that has not ended after "
            "100,000 generations stops at the step limit. On a network with two or more parts "
            "that nothing can replace, neither end is reachable once the parts differ, and the run "
            "always stops at the step limit.",
        ]
    if isinstance(rule, ImageScoringRule):
        return [
            "There is no network: a population of n agents, any two of which can meet. Every agent "
            "has a strategy, a whole number k, and an image score that everybody starts each "
            "generation with at 0 and that stays between −L and L.",
            "A generation is m interactions in succession. For each, two different agents are "
            "drawn at random, one as donor and one as recipient. The donor helps if the "
            "recipient's score is at least the donor's k. Helping costs the donor c and gives the "
            "recipient b.",
            "The donor's score goes up by one if it helps and down by one if it does not. The "
            "recipient's score does not change. So k ≤ 0 means helping those who have not yet "
            "refused more often than helped (cooperative strategies), k = −L means helping "
            "everybody, and k = L + 1 means helping nobody.",
            "A fixed amount is added to payoffs in every interaction so that no payoff is negative "
            "(to donor and recipient, or to the donor only: parameter baseline_to).",
            "At the end of the generation the population is replaced: each new agent is the child "
            "of an agent drawn with probability proportional to its payoff and inherits its "
            "strategy; with the mutation probability it uses another strategy, picked at random, "
            "instead. Scores are not inherited.",
            "With information 'onlookers' a score is not public: every agent keeps its own record "
            "of every other agent. An interaction changes the donor's score only in the records of "
            "the recipient and of the onlookers; each other agent looks on with probability "
            "(observers)/(n − 2). A donor decides on its own record of the recipient.",
            "A step of the run is one generation. With mutation the process never ends: a run "
            "stops at the step limit (30,000 generations unless you set another); no time limit is "
            "needed. Without mutation it ends when one strategy is left.",
        ]
    if _grammar(rule):
        return [
            "There is no network: a large population in which every individual uses one of n types "
            "(in the source: candidate grammars). The state is the share x_i of each type; the "
            "shares add up to 1.",
            "a_ij is the probability that a sentence of a speaker of grammar i is understood by a "
            "user of grammar j. Two individuals with grammars i and j get the payoff "
            "(a_ij + a_ji)/2 from talking to each other, and an individual's payoff f_i is the "
            "average over the whole population.",
            "Individuals reproduce in proportion to their payoff, and children learn the grammar of "
            "their parent, with mistakes: Q_ij is the probability that the child of a parent with "
            "grammar i ends up with grammar j. Shares change as dx_i/dt = Σ_j x_j f_j Q_ji − φ x_i, "
            "where φ = Σ x_i f_i, the grammatical coherence, is the probability that a sentence said "
            "by one individual is understood by another.",
            "The parameter 'learning' says where Q comes from. 'accuracy': the right grammar is "
            "learned with probability q and each other one with (1 − q)/(n − 1). 'memoryless': the "
            "child starts with a random grammar, hears b sentences of the parent, and each time a "
            "sentence does not fit its current grammar it jumps to another one at random. 'batch': "
            "the child remembers b sentences and picks the grammar that fits them best (only when "
            "all grammars are equally far apart). 'matrix': Q is given.",
            "A single number for a means that all pairs of different grammars have that value; "
            "otherwise a is the whole n × n table, row by row.",
            "The equation is deterministic. A run starts from shares drawn at random (or the "
            "shares you give) and integrates up to the time limit, which it needs: the equation "
            "has no end state.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not this module's."""
    if isinstance(rule, GraphSelectionRule):
        return [
            "The number of mutants over time: it wanders up and down until it hits 0 or N.",
            "In an ensemble, the mean of 'fixed': the fixation probability of the mutant. On a "
            "network where every node is replaced as often as it replaces others it equals the "
            "value of a well-mixed population, (1 − 1/r)/(1 − 1/r^N).",
            "A star (one hub joined to many leaves): the fixation probability of an advantageous "
            "mutant is higher than in a well-mixed population, that of a disadvantageous one lower.",
            "A directed line or a tree with one root: only a mutant that starts on the root can "
            "win, whatever its fitness, so the fixation probability is 1/N.",
            "The scalar 'absorbed_time', the number of generations until the end: structures that "
            "favour selection are slow.",
        ]
    if isinstance(rule, ImageScoringRule):
        return [
            "The cooperative share (agents with k ≤ 0) over time: long stretches near 1 broken by "
            "collapses to 0 and recoveries.",
            "The average strategy: cooperative periods sit at k = 0 or −1, then drift down to the "
            "strategies that help everybody (k = −4, −5), which lets strategies that help nobody "
            "(k = 5, 6) take over; discriminating strategies then win again.",
            "The helping rate: the share of interactions in which the donor helped.",
            "The effect of m: with few interactions per generation refusing help is hardly ever "
            "answered, and cooperation is rare.",
            "With onlookers, the effect of n at a fixed number of observers: the larger the "
            "population, the smaller the share of agents who know what a donor did, and the rarer "
            "cooperation.",
            "The result 'strategy_time_share': how often each strategy was used over the whole run.",
        ]
    if _grammar(rule):
        return [
            "The shares of the types: either one type ends up used by most of the population "
            "(a coherent grammar) or all end up equally frequent.",
            "The coherence φ: it is high when one grammar dominates and low when all are equally "
            "frequent.",
            "The effect of the learning accuracy: below a first threshold only the state with all "
            "types equally frequent is stable; above a second one that state is unstable and one "
            "type always wins; in between the outcome depends on the starting shares.",
            "With 'memoryless' or 'batch' learning, the number of sentences b needed for a coherent "
            "grammar: about proportional to n for the memoryless learner and to log n for the "
            "batch learner.",
            "The scalars 'largest_share' and 'dominant_type' at the end of the run.",
        ]
    return None


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _dense(graph: Any) -> np.ndarray[Any, np.dtype[np.float64]]:
    n = int(graph.n_nodes)
    w = np.zeros((n, n))
    rows = np.repeat(np.arange(n), np.diff(graph.indptr))
    w[rows, np.asarray(graph.indices)] = 1.0 if graph.weights is None else np.asarray(graph.weights)
    return w


def _selection_hints(rule: GraphSelectionRule, graph: Any, p: dict[str, Any]) -> list[str]:
    r = float(p[rule.fitness])
    update = str(p[rule.update])
    n = int(graph.n_nodes)
    mixed = results.moran_fixation_probability(r, n)
    out = [f"In a well-mixed population of {n} a single mutant of fitness {_fmt(r)} takes over with "
           f"probability {_fmt(mixed)} (the source's Eq. 1); a neutral mutant with 1/N = {_fmt(1 / n)}."]
    if n > DENSE_LIMIT:
        return out
    w = _dense(graph)
    roots = results.graph_root_count(w)
    if roots > 1:
        out.append(f"This network has {roots} parts that nothing outside them can replace. A single "
                   "mutant can never take over all of them: the fixation probability is 0, and a "
                   "run in which such parts differ never ends by itself.")
        return out
    heat = results.graph_temperatures(w, update)
    leaving = w.sum(axis=1) if update == "edge" else np.where(w.sum(axis=1) > 0, 1.0, 0.0)
    if np.allclose(heat, leaving, rtol=1e-9, atol=1e-12) and np.all(leaving > 0):
        out.append("On this network every node is replaced exactly as often as it replaces others "
                   "(the weight coming in equals the weight going out at every node), so the "
                   "fixation probability is exactly the well-mixed value above (the source's "
                   "isothermal and circulation theorems).")
    else:
        out.append("On this network some nodes are replaced more often than others (temperatures "
                   f"from {_fmt(float(heat.min()))} to {_fmt(float(heat.max()))}), so the fixation "
                   "probability differs from the well-mixed value.")
        if np.count_nonzero(heat == 0.0) == 1:
            out.append("One node is never replaced (a root): only a mutant that starts there can "
                       f"take over, so the fixation probability is 1/N = {_fmt(1 / n)} whatever the "
                       "fitness.")
    if n <= results.MOST_VERTICES_EXACT:
        exact = results.graph_fixation_probability(w, r, update)
        out.append(f"Exact fixation probability of one mutant placed at random on this network: "
                   f"{_fmt(exact)} (from the chain over all arrangements of mutants).")
    elif (update == "vertex" and not graph.directed and graph.weights is None
          and int(np.count_nonzero(w)) == 2 * (n - 1) and int(w.sum(axis=1).max()) == n - 1):
        star = results.star_fixation_probability(r, n)
        limit = results.amplified_fixation_probability(r, n, 2.0)
        out.append(f"This network is a star. Exact fixation probability of one mutant placed at "
                   f"random: {_fmt(star)}; the source's large-population value, with r² in place "
                   f"of r, is {_fmt(limit)}.")
    return out


def _image_hints(rule: ImageScoringRule, p: dict[str, Any]) -> list[str]:
    n, m = float(p[rule.agents]), float(p[rule.interactions])
    b, c = float(p[rule.benefit]), float(p[rule.cost])
    out = [f"Each agent takes part in 2m/n = {_fmt(2 * m / n)} interactions per generation on "
           "average, half of them as donor. The source finds that about 2 are enough for "
           "cooperation to prevail when scores are public."]
    if b > 0.0:
        known = 1.0
        if str(p[rule.information]) == "onlookers" and n > 2:
            known = min(1.0, float(p[rule.observers]) / (n - 2))
            out.append(f"An agent that is neither donor nor recipient sees an interaction with "
                       f"probability {_fmt(known)}.")
        out.append("The source's simplified model (two scores, defectors against discriminators) "
                   "needs the probability of knowing a co-player's score to exceed c/b = "
                   f"{_fmt(c / b)}, and more than (bq + c)/(bq − c) rounds per generation: "
                   f"{_fmt(results.image_minimum_rounds(b, c, 1.0))} with public scores. These are "
                   "results of that simplified model, not of this simulation.")
    if float(p[rule.mutation]) == 0.0:
        out.append("Without mutation one strategy is left in the end and the run stops there: "
                   "cooperation has won if its k is 0 or less.")
    return out


def _grammar_hints(spec: ModelSpec, p: dict[str, Any]) -> list[str]:
    from .engines.e4_mutation import prepare

    c = prepare(spec, None, p)
    n = int(c["n"])
    accuracy = float(c["accuracy"])
    out = [f"With these parameters the right grammar is learned with probability {_fmt(accuracy)}"
           + (" on average over the grammars." if not c["uniform"] else ".")]
    if not c["uniform"] or str(p["learning"]) == "matrix":
        out.append("The source's thresholds are stated for grammars that are all equally far "
                   "apart; for its random table of Fig. 2 it reports the first coherent grammars at "
                   "about b = 3.5 n sentences for the memoryless learner.")
        return out
    a = float(c["a"][0, 1])
    if not 0.0 < a < 1.0:
        return out
    q1, q2 = results.coherence_thresholds(a, n)
    exact_q2 = results.symmetric_stability_accuracy(a, n)
    branches = results.one_grammar_equilibria(accuracy, a, n)
    out.append(f"The source's thresholds for many grammars: one-grammar states exist above "
               f"q1 = {_fmt(q1)}, and the state with all grammars equally frequent is unstable above "
               f"q2 = {_fmt(q2)}. For exactly n = {n} grammars the second threshold is "
               f"{_fmt(exact_q2)} (from the linearised equation; not in the source).")
    if branches:
        out.append(f"At this accuracy a one-grammar state exists for n = {n}: the dominant grammar "
                   f"is used by a share {_fmt(branches[-1])} of the population.")
    else:
        out.append(f"At this accuracy no one-grammar state exists for n = {n}: all grammars end up "
                   "equally frequent.")
    out.append(f"Sentences needed for a coherent grammar (large n): more than "
               f"{_fmt(results.sentences_for_coherence(a, n, 'memoryless'))} for the memoryless "
               f"learner and {_fmt(results.sentences_for_coherence(a, n, 'batch'))} for the batch "
               "learner (the source's Eqs. 2 and 3).")
    return out


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the results of the sources say about the chosen parameters."""
    rule = spec.rule
    try:
        if isinstance(rule, GraphSelectionRule):
            if getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
                return []
            return _selection_hints(rule, graph, p)
        if isinstance(rule, ImageScoringRule):
            return _image_hints(rule, p)
        if _grammar(rule):
            return _grammar_hints(spec, p)
    except (ValueError, TypeError, KeyError):
        return []  # refused by the parameter check; nothing to say
    return []
