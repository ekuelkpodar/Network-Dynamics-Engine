"""Explanations for two rules of engine E1: urns pooled over neighbours
(Polya contagion) and random pairs that redistribute a conserved quantity
(kinetic wealth exchange).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import ModelSpec, PairExchangeRule, UrnContagionRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, UrnContagionRule):
        off, on = rule.states
        r, b = _sym(spec, rule.red), _sym(spec, rule.black)
        dr, db, m = _sym(spec, rule.add_red), _sym(spec, rule.add_black), _sym(spec, rule.memory)
        return [
            f"Every node owns an urn that starts with {r} red balls and {b} black balls. Red stands for "
            "infection, black for health.",
            "Time moves in steps. At each step every node draws one ball, all nodes at the same moment. "
            "A node does not draw from its own urn alone but from its own urn and the urns of all its "
            "neighbours poured together (its super urn).",
            f"A node that draws red is {on} at that step; a node that draws black is {off}. The ball "
            "goes back.",
            f"After a red draw the node's own urn gains {dr} red balls; after a black draw it gains {db} "
            "black balls. So an infected node makes later infection more likely for itself and for "
            "every neighbour, and a healthy node the opposite.",
            f"With memory {m} above 0 the balls added at a step are taken out again after {m} further "
            "steps, so only recent history counts. With memory 0 they stay for good and the urns keep "
            "growing.",
            "The chance that a node is infected at the next step is the share of red balls in its super "
            "urn. Before the first step no node has drawn yet; the picture shows them all as "
            f"{off} at time 0.",
            "A run has no end of its own: it stops at the step limit.",
        ]
    if isinstance(rule, PairExchangeRule):
        lam, n, t = _sym(spec, rule.saving), _sym(spec, rule.agents), _sym(spec, rule.mean)
        return [
            f"There are {n} agents and no network: any two agents can trade. Every agent starts with the "
            f"same amount of money, {t}.",
            "One trade: two different agents are picked at random.",
            f"Each of the two keeps the fraction {lam} of the money it holds (its saving). The rest of "
            "both agents' money is put together.",
            "That pooled money is split at random: a fraction drawn evenly between 0 and 1 goes to the "
            "first agent and the remainder to the second.",
            "The two agents together hold exactly as much after the trade as before, so the total money "
            "never changes, and nobody can go below zero.",
            f"One step of the run is {n} trades, so that on average every agent trades twice per step; "
            "the time axis counts trades.",
            "A run has no end of its own: it stops at the step limit.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, UrnContagionRule):
        return [
            "The number of infected nodes at each step.",
            "The mean share of red in the nodes' own urns (the source calls it the network "
            "susceptibility) and the mean chance of a red draw at the next step.",
            "Per node, in a single run: the share of steps at which it was infected and the share of "
            "red in its urn. With memory 0 both settle to a value that differs from run to run: early "
            "luck is locked in.",
            "Across many runs look at the spread of the share of infected steps: it stays wide however "
            "long the runs are. Add more black balls per draw than red and infection fades; the "
            "reverse and it takes over.",
        ]
    if isinstance(rule, PairExchangeRule):
        return [
            "The spread of money (standard deviation divided by the mean), the Gini coefficient (0 when "
            "all hold the same, towards 1 when one agent holds everything), the share of agents with "
            "less than half the mean, and the largest holding.",
            "All start equal, inequality grows within a few trades per agent and then stays at a "
            "level set by the saving fraction alone.",
            "The holdings of all agents at the end of a single run: their histogram is the "
            "distribution of money.",
            "Vary the saving fraction: at 0 most agents hold little and a few hold much; with more "
            "saving the distribution narrows around the mean and almost nobody is left with nothing.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if isinstance(rule, PairExchangeRule):
        lam, n = float(p[rule.saving]), int(float(p[rule.agents]))
        var = analytic.wealth_stationary_variance(lam, n)
        out.append(f"With saving fraction {lam:.3g} and {n} agents the spread of money settles at "
                   f"{var ** 0.5:.3g} times the mean (exact: the stationary variance is "
                   "(N − 1)(1 − λ)/(N(1 + 2λ) + 1 − λ) times the squared mean).")
        if lam == 0.0:
            out.append("Without saving the source's result holds: money follows the exponential "
                       "(Boltzmann-Gibbs) law with the mean money per agent as its scale. The Gini "
                       "coefficient is then 1/2 and "
                       f"{100 * analytic.wealth_exponential_share_below(0.5):.0f}% of agents hold less "
                       "than half the mean.")
        else:
            out.append("With saving the source states that the distribution is no longer exponential: "
                       "it falls to zero at the low end, so the most common holding is above zero.")
    if isinstance(rule, UrnContagionRule) and getattr(graph, "kind", "none") == "static":
        n = graph.n_nodes
        red = np.broadcast_to(np.asarray(p[rule.red], np.float64), (n,))
        black = np.broadcast_to(np.asarray(p[rule.black], np.float64), (n,))
        dr, db = float(p[rule.add_red]), float(p[rule.add_black])
        rho = float(red.sum() / (red.sum() + black.sum()))
        complete = (not graph.directed) and graph.n_edges == n * (n - 1) // 2
        if dr == db and complete:
            out.append(f"On a complete network with equal numbers of red and black balls added, every "
                       f"node is infected with probability {rho:.3g} at every step (the starting share of "
                       "red among all balls; the source's Lemma 4.1). Single runs still drift away from "
                       "it and stay away.")
        elif dr == db:
            out.append(f"Red balls are {100 * rho:.3g}% of all balls at the start. With equal numbers of "
                       "red and black balls added the source proves that on a network where all nodes "
                       "have the same number of neighbours the mean share of red in the urns keeps its "
                       "expected value (Theorem 4.5); on other networks it can drift.")
        else:
            more = "red" if dr > db else "black"
            out.append(f"More {more} balls are added per draw than of the other colour, so the urns tilt "
                       f"towards {more} over time: infection {'spreads' if dr > db else 'fades'}. The "
                       "source finds the fading slower than in a comparable SIS model.")
        if float(p[rule.memory]) > 0:
            out.append("With a finite memory the process forgets: the source shows it is then a Markov "
                       "chain on the last M steps, and it settles instead of locking in early luck.")
    return out
