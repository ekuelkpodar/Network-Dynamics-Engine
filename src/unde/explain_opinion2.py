"""Plain-language explanations of three opinion models: attraction-repulsion
(PM-313), weighted-median opinion dynamics (PM-314) and argument exchange
(PM-236).  Hooked into :mod:`unde.explain`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import AgentRule, ModelSpec, OpinionUpdateRule


def _which(rule: Any) -> str | None:
    if isinstance(rule, OpinionUpdateRule):
        return rule.update
    if isinstance(rule, AgentRule) and rule.model == "argument-exchange":
        return rule.model
    return None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    which = _which(rule)
    if which == "attraction-repulsion":
        return [
            "There is no network. Every agent has a position between 0 and 1 on one issue. Positions "
            "start from a bell-shaped distribution around the middle.",
            "At each turn one agent, picked at random, picks one other agent at random. Whether the two "
            "interact depends on how far apart they are: the chance halves with every further distance "
            "E (the exposure), so agents mostly deal with others near their own position.",
            "If they interact and the other is within the tolerance T, the agent moves the fraction R of "
            "the distance towards the other. If the other is further away than T, the agent moves the "
            "same amount away from it instead, but never beyond 0 or 1. Only the agent whose turn it is "
            "moves.",
            "Being pushed away covers more ground than being drawn in, because the distance to someone "
            "outside the tolerance is larger than to someone inside it.",
            "With self-interest P above 0, a turn is with probability P not a meeting: the agent instead "
            "moves the fraction R of the way back to its own starting position.",
            "Polarization is measured as the variance of the positions: 0 when all agree, 0.25 when half "
            "sit at 0 and half at 1. One step of the run is as many turns as there are agents. The run "
            "ends at its step limit, or earlier if nothing can change any more.",
        ]
    if which == "weighted-median":
        return [
            "Every node of the network holds an opinion, a number. Opinions start at random between -1 "
            "and 1.",
            "At each turn one node, picked at random, looks at the opinions of the nodes its links point "
            "to and at its own, each with a weight: the weight of the link (1 if the network has no "
            "weights) and the self weight for its own opinion.",
            "The node takes the weighted median of these opinions: the opinion for which the opinions "
            "below it carry at most half of the total weight and the opinions above it at most half. "
            "It adopts that opinion exactly; it does not move part of the way.",
            "If two opinions qualify (the weight splits into two exact halves), the node takes the one "
            "closer to its present opinion.",
            "Unlike averaging, a far-away opinion pulls no harder than a near one, and no new opinions "
            "are ever created: every opinion held at any time is one of the starting opinions.",
            "One step of the run is as many turns as there are nodes. The run ends when every node "
            "already holds its weighted median, since nothing can change after that.",
        ]
    if which == "argument-exchange":
        return [
            "There is no network. There are P different arguments for an issue and C against it. Every "
            "agent (as many as you ask for) keeps S of them in mind, in the order in which it heard them.",
            "An agent's opinion is the balance of the arguments it has in mind: +1 if all speak for the "
            "issue, -1 if all speak against, 0 if they are evenly split.",
            "At each event one agent, picked at random, chooses a partner. The more similar the partner's "
            "opinion, the more likely the choice; the homophily h sets how strongly (h = 0: anyone "
            "equally likely; large h: almost only agents of the same opinion). Agents at +1 and -1 "
            "never choose each other when h is above 0.",
            "The partner tells one of its S arguments, picked at random. That argument becomes the "
            "agent's most recent one. If the agent did not have it in mind, it forgets the argument it "
            "heard longest ago, so it always holds S arguments.",
            "Nobody ever moves away from anybody. But partners of similar opinion mostly hold arguments "
            "of the same sign, so talking to them replaces the odd contrary argument and makes the "
            "opinion more extreme.",
            "One step of the run is as many events as there are agents. The run ends when all agents "
            "hold the same arguments, or when two camps at -1 and +1 each agree on their arguments; "
            "opinions stop changing earlier, once every agent holds arguments of one sign only.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    which = _which(rule)
    if which == "attraction-repulsion":
        return ["Polarization (the variance of positions) over time: it either climbs to about 0.25 "
                "(two camps at 0 and 1), falls to 0 (everyone at one position), or stays at a low level "
                "(a moderate majority flanked by small groups at the ends).",
                "The final positions of the agents: one cluster, two camps at the ends, or a centre "
                "with extremists on both sides.",
                "Vary the tolerance: in the source, 0.25 and below ends in two camps, 0.55 and above in "
                "agreement, and the values in between can go either way or hold a centre for a long time.",
                "With tolerance near 0.25 the climb is slow at first and then fast: small groups at the "
                "ends repel the moderates one by one until the centre is gone.",
                "Raise the self-interest a little (a few percent): it keeps polarization near its "
                "starting level."]
    if which == "weighted-median":
        return ["The number of distinct opinions: it falls quickly and then stops, usually well above 1.",
                "The final opinion of every node on the network: neighbouring nodes share opinions in "
                "patches, and the patches differ.",
                "The mean absolute opinion: extreme starting opinions are mostly given up, but not all.",
                "Across many runs: how often the whole network ends on one opinion. In the source this "
                "is rarer in larger networks and in more clustered ones.",
                "Set the self weight to 0, or above the total weight of a node's links: in the second "
                "case the node never changes its opinion."]
    if which == "argument-exchange":
        return ["The spread of pairwise opinion distances: 0 when all agree, close to 1 when the agents "
                "are split into two equal camps at -1 and +1.",
                "The shares of agents at +1 and at -1: under strong homophily both grow until nobody is "
                "left in between.",
                "The opinions at the end, and whether the run ended split or in agreement.",
                "Across many runs with different homophily: in the source, runs of 20 agents never end "
                "split for h below 3 and end split in about 7 of 10 runs for h = 8.",
                "A larger memory S makes a contrary argument stay longer and so weakens the split."]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the source or an exact calculation says about the chosen parameters."""
    which = _which(spec.rule)
    out: list[str] = []
    if which == "attraction-repulsion":
        tol, expo, selfish = float(p["tolerance"]), float(p["exposure"]), float(p["self_interest"])
        if expo <= 0.0:
            return out  # refused by the parameter check; nothing to say
        near = analytic.attraction_repulsion_interaction_probability(tol, expo)
        out.append(f"Two agents exactly one tolerance ({tol:.3g}) apart interact with probability "
                   f"(1/2)^(T/E) = {near:.3g} when one picks the other; agents twice as far apart with "
                   f"probability {near * near:.3g}. Everything further apart than the tolerance repels.")
        if selfish == 0.0:
            if tol <= 0.25:
                where = "ends in two camps at 0 and 1 (polarization near 0.25)"
            elif tol >= 0.55:
                where = "ends with everyone at one position (polarization 0)"
            else:
                where = ("is on the boundary: runs hold a moderate majority with small groups at the "
                         "ends, or slowly lose the centre")
            out.append(f"In the source's runs with 100 agents, exposure 0.1 and responsiveness 0.25, a "
                       f"tolerance of {tol:.3g} {where} (its Figs. 1 and 3; a finding of simulations, not "
                       "a proven threshold).")
        else:
            out.append(f"Self-interest {selfish:.3g}: in the source (Fig. 7, tolerance 0.25) 1% roughly "
                       "halves the final polarization and 4% or more keeps it near the starting level.")
    if which == "weighted-median" and getattr(graph, "kind", "none") == "static":
        total = np.asarray(graph.out_strength, np.float64)
        own = np.broadcast_to(np.asarray(p["self_weight"], np.float64), total.shape)
        stubborn = int(np.count_nonzero(own > total))
        isolated = int(np.count_nonzero((total == 0) & (own == 0)))
        if stubborn:
            out.append(f"{stubborn} of {graph.n_nodes} nodes give their own opinion more weight than all "
                       "their links together (self weight above half of the total): these nodes never "
                       "change their opinion (exact).")
        elif isolated:
            out.append(f"{isolated} nodes have no links to listen to and keep their opinion.")
        out.append("No opinion is ever created: at any time every node holds one of the starting "
                   "opinions, and the run ends in a state where every node holds its weighted median "
                   "(exact). Full agreement is one such state but usually not the one reached.")
    if which == "argument-exchange":
        h, s = float(p["h"]), int(float(p["memory"]))
        step = analytic.argument_exchange_similarity(0.0, 2.0 / s) ** h if h > 0 else 1.0
        out.append(f"With h = {h:.3g} and S = {s}, a partner whose opinion differs by one argument "
                   f"(2/S = {2.0 / s:.3g}) is {step:.3g} times as likely to be chosen as one of the same "
                   "opinion (Eq. 3 of the source).")
        if h == 0.0:
            out.append("Without homophily the two camps keep talking, so a split is not an end state: "
                       "every run ends in agreement.")
        else:
            out.append("In the source's runs (20 agents, 20 arguments of each sign, S = 6, 500 runs per "
                       "value) no run ended split for h below 3, one did for h = 3, and the share rose "
                       "to about 0.72 for h = 8 (its Fig. 3A).")
    return out
