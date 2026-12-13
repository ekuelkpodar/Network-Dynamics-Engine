"""Explanations for the household epidemic with two levels of mixing (PM-264),
the spatio-temporal self-exciting point process (PM-096) and the topic-aware
cascade (PM-103).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.  PM-103 shares its rule kind with the
other cascade models of engine E2 and is told apart by its topic fields.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic_points as results
from .spec import ActivationRule, ModelSpec, SpatialHawkesRule, TwoLevelMixingRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _topical(rule: Any) -> bool:
    return isinstance(rule, ActivationRule) and rule.topic_mix is not None


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TwoLevelMixingRule):
        local, wide = _sym(spec, rule.local_rate), _sym(spec, rule.global_rate)
        return [
            "Every individual is susceptible (S), infective (I) or removed (R). Removed individuals "
            "are immune and play no further part.",
            "The network says who is close to whom. On a network of groups, each group is a "
            "household and the members of a household are close to each other. On an ordinary "
            "network, the neighbours of a node are close to it.",
            f"Local infection: an infective infects each susceptible who is close to it at rate {local}.",
            f"Global infection: in addition, an infective infects each susceptible of the whole "
            f"population, close or not, at rate {wide} divided by the size of the population. {wide} "
            "is thus the rate at which one infective makes contacts in the population at large.",
            "An individual stays infective for a period whose length is drawn when it is infected "
            f"(exponential, constant, or gamma, with mean {_sym(spec, rule.period_mean)}), and is then "
            "removed.",
            "The run starts with the initial nodes infective and ends by itself when nobody is "
            "infective. Time is continuous; no time limit is needed.",
            "What the two levels do together: a case brought into a household from outside starts "
            "a small epidemic inside it, and all its cases then send the infection on to other "
            "households. A large outbreak is possible when one infected household infects more "
            "than one other household on average, even if a single person infects fewer than one "
            "person outside the household.",
        ]
    if isinstance(rule, SpatialHawkesRule):
        m, omega, sigma = (_sym(spec, x) for x in (rule.offspring, rule.decay, rule.bandwidth))
        return [
            "The model produces events, each with a place in the plane and a time (crimes, "
            "earthquakes, cases of a disease). There is no network.",
            f"Background events arise spontaneously at the rate {_sym(spec, rule.background)} per "
            "unit area and unit time, anywhere inside a rectangular region and at any time.",
            f"Every event, whatever its origin, sets off further events: {m} of them on average "
            "(the actual number is random, Poisson distributed).",
            f"An event that is set off comes after a delay that is exponentially distributed with "
            f"mean {omega}, at a place near the event that caused it: the displacement is Gaussian "
            f"with standard deviation {sigma} in each direction.",
            "The events that are set off set off events in turn, so each background event starts a "
            "cluster. Events caused by others may fall outside the region; they exist and can "
            "cause events that fall back inside.",
            "Put as a rate: at any place and time the rate of new events is the background rate "
            "plus a contribution from every earlier event, which is largest at that event's place "
            "just after it and fades with distance and with time.",
            "The process never stops by itself, so a run needs a time limit. It starts with no "
            f"events at time 0. If {m} is 1 or more, events multiply without bound and the run ends "
            "at the step limit or with 'size-limit'.",
        ]
    if _topical(rule):
        assert isinstance(rule, ActivationRule) and rule.topic_mix and rule.topic_strength
        mix, strength = _sym(spec, rule.topic_mix), _sym(spec, rule.topic_strength)
        out = [
            "One item (a film, a news story) spreads over the network. Every node is inactive or "
            "active (it has adopted the item); an active node stays active.",
            f"The item is a mix of topics: {mix} gives the share of each topic and the shares sum to 1.",
            "Every link has one value per topic, which says how strongly the node at its start "
            "influences the node at its end on that topic. On an ordinary network the value for a "
            f"topic is that topic's strength {strength} (times the link's weight, if it has one). On "
            "a network with one layer per topic it is the link's weight in that layer times the "
            "strength; a link that is missing from a layer has the value 0 there.",
            "For the item, the value of a link is the average of its topic-wise values, weighted "
            "by the item's shares of the topics.",
        ]
        if rule.mechanism == "edge-probability":
            out += [
                "The item then spreads as in the independent cascade: a node that has just become "
                "active gets one chance to activate each inactive node it points to, and succeeds "
                "with the probability given by the link's value for the item.",
                "The run starts with the initial nodes active and ends when a round activates nobody.",
            ]
        else:
            out += [
                "The item then spreads as in the linear threshold model: every node draws a "
                "threshold between 0 and 1 at the start, and becomes active once the values of the "
                "links from its active in-neighbours add up to at least its threshold.",
                "For every topic the values of the links into a node must add up to at most 1.",
                "The run starts with the initial nodes active and ends when a round activates nobody.",
            ]
        return out
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TwoLevelMixingRule):
        return [
            "The numbers of susceptible, infective and removed individuals over time.",
            "Final size: how many were ever infected, and the attack fraction, the share of those "
            "susceptible at the start who were infected.",
            "How many infections were local and how many global, and, on households, how many "
            "households had a case.",
            "On households of at most 30 people: the threshold R_*, the expected attack fraction of "
            "a global epidemic and the probability that one random case starts one, all computed "
            "for infinitely many households.",
            "Across many runs the outcome is all or nothing: either the infection dies out after a "
            "few households, or it becomes a global epidemic of nearly the same size every time.",
        ]
    if isinstance(rule, SpatialHawkesRule):
        return [
            "The number of events over time, split into background events and events set off by "
            "others, and how many lie inside the region.",
            "Rate: the expected number of events per unit time over the whole plane at this "
            "moment, given the events so far. It jumps at every event and decays in between.",
            "Events per background event: the mean size of a cluster so far. In a long run it "
            "approaches 1 / (1 - m) when m is below 1.",
            "The record of a run lists every event: its time, its place, the event that caused it "
            "(-1 for a background event) and its generation.",
        ]
    if _topical(rule):
        return [
            "Cascade size: how many nodes are active at the end, initial ones included.",
            "Duration: the number of rounds until nothing changes.",
            "Change the item's mix of topics and run again: the same network carries an item about "
            "a strong topic far and an item about a weak topic hardly at all.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if isinstance(rule, TwoLevelMixingRule):
        period, mean, shape = str(p[rule.period]), float(p[rule.period_mean]), float(p[rule.period_shape])
        local, wide = float(p[rule.local_rate]), float(p[rule.global_rate])
        if mean > 0 and shape > 0:
            out.append(f"Without local infection one infective infects {wide * mean:.4g} others on "
                       "average (R_G = λ_G E[T_I]); a large outbreak would need more than 1.")
        grouped = getattr(graph, "kind", "") == "higher-order" and graph.n_nodes and graph.is_partition()
        if grouped and mean > 0 and shape > 0:
            sizes = np.asarray(graph.sizes, np.int64)
            if int(sizes.max()) <= results.HOUSEHOLD_SIZE_LIMIT:
                shares = np.bincount(sizes, weights=sizes.astype(np.float64))[1:] / graph.n_nodes
                clump = results.two_level_mean_clump(local, shares, period, mean, shape)
                r_star = wide * mean * clump
                out.append(f"A case brought into a household leads to {clump:.4g} cases there on "
                           f"average, itself included, so one infected household infects "
                           f"R_* = {r_star:.4g} others (Ball, Mollison, Scalia-Tomba 1997, Eq. 3.31). "
                           f"The critical global rate is {1.0 / (mean * clump):.4g}.")
                if r_star > 1.0:
                    z = results.two_level_final_fraction(local, wide, shares, period, mean, shape)
                    prob = results.two_level_outbreak_probability(local, wide, shares, period, mean, shape)
                    out.append(f"Above the threshold: a global epidemic infects {100 * z:.3g}% of the "
                               f"population, and one random case starts one with probability "
                               f"{prob:.3g} (both for very many households).")
                else:
                    out.append("At or below the threshold: every outbreak stays small.")
            else:
                out.append("The households are larger than 30, so the threshold formulas of the "
                           "source are not evaluated (they lose numerical accuracy).")
    if isinstance(rule, SpatialHawkesRule):
        m, omega = float(p[rule.offspring]), float(p[rule.decay])
        rate = float(p[rule.background]) * float(p[rule.width]) * float(p[rule.height])
        if m < 1.0:
            out.append(f"Each background event starts a cluster of {results.hawkes_cluster_size(m):.4g} "
                       f"events on average, itself included (1 / (1 - m)). In the long run there are "
                       f"{rate / (1.0 - m):.4g} events per unit time, {rate:.4g} of them background "
                       "events.")
        else:
            out.append("With m at or above 1 the clusters do not die out: the number of events "
                       "grows without bound and the run ends at a limit.")
        sigma = float(p[rule.bandwidth])
        if sigma > 0 and omega > 0:
            out.append(f"Half of the events set off by an event lie within {1.1774 * sigma:.3g} of it "
                       f"and half come within {math.log(2.0) * omega:.3g} time units.")
    if _topical(rule):
        assert isinstance(rule, ActivationRule) and rule.topic_mix and rule.topic_strength
        gamma = np.atleast_1d(np.asarray(p[rule.topic_mix], np.float64))
        strength = np.atleast_1d(np.asarray(p[rule.topic_strength], np.float64))
        if gamma.size == strength.size and abs(float(gamma.sum()) - 1.0) <= 1e-9:
            value = float(results.topic_link_strength(gamma, strength))
            if getattr(graph, "kind", "") == "static" and graph.weights is None:
                out.append(f"For this item every link has the value {value:.4g} (the source's Eq. 1). "
                           f"An item wholly about one topic would have between {float(strength.min()):.4g} "
                           f"and {float(strength.max()):.4g}.")
            else:
                out.append(f"For this item a link with weight 1 in every topic has the value {value:.4g} "
                           "(the source's Eq. 1).")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """Reasons why a run cannot start, in plain sentences (empty for other models)."""
    if not _topical(rule):
        return []
    from .engines.e2_topics import mixed_graph

    try:
        mixed_graph(spec, graph, p, rule)
    except ValueError as exc:
        return [str(exc).removeprefix(f"{spec.id}: ").capitalize() + "."]
    return []
