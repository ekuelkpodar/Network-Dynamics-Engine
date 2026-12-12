"""Explanations for collective-attention competition (PM-316), the metabolic
flux cascade (PM-278) and self-organized bistability (PM-291).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic_bistable as closed
from .spec import ActivityEnergyRule, FluxCascadeRule, ModelSpec, OdeRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def _attention(rule: Any) -> bool:
    return isinstance(rule, OdeRule) and rule.system == "attention-competition"


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if _attention(rule):
        n, rp, rc, alpha, c, k = (_sym(spec, x) for x in (
            "topics", "production_rate", "consumption_rate", "memory_decay", "competition", "capacity"))
        return [
            f"There is no network to supply. The model follows {n} topics. Each has a volume: how "
            "much content is being produced on it right now.",
            f"Imitation: content breeds content. Left alone, a topic's volume would grow at rate {rp}.",
            "Boredom: every topic has a memory of its own past content. The memory is fed by the "
            f"volume and fades at rate {alpha}. The more of a topic the public remembers, the slower "
            f"the topic grows; {rc} divided by {k} sets how strongly.",
            f"Competition: the volume of every other topic slows a topic's growth as well, each with "
            f"the same strength {c}. Attention is limited: a topic can only grow when others shrink.",
            "Together: a topic rises quickly, wears out as its content piles up in memory, and "
            "falls; that frees attention and another topic rises. Once the memory of a topic has "
            "faded it can come back.",
            "A run starts with random volumes between 0 and 1 and a memory equal to the volume, "
            "unless you give starting values. The equations have no randomness: runs differ only in "
            "their starting volumes.",
            "The equations are integrated numerically to high accuracy up to the time limit you set.",
        ]
    if isinstance(rule, FluxCascadeRule):
        return [
            f"The network has two kinds of node. The first {_sym(spec, rule.metabolites)} nodes are "
            "metabolites, the others are reactions. An arrow from a metabolite to a reaction means the "
            "reaction consumes it; an arrow from a reaction to a metabolite means the reaction "
            "produces it.",
            "A metabolite can be kept at a steady level only if at least one reaction produces it and "
            "at least one consumes it. Metabolites that nothing produces, or nothing consumes, in the "
            "intact network are treated as unlimited reservoirs (nutrients, end products, gaps in the "
            "data), as are any you list; the requirement does not apply to them.",
            "The run removes one reaction (or the ones you list) and then repeats two stages.",
            "Stage 1: every metabolite that has lost its last producer or its last consumer is deleted.",
            "Stage 2: every reaction that uses or makes a deleted metabolite is deleted, because a "
            "reaction can only run steadily if all its inputs and outputs can.",
            "The run ends when a round changes nothing. The damage is the number of reactions lost, "
            "the removed one included.",
            "Reversible reactions: two reaction nodes whose arrows are exact mirror images are the "
            "two directions of one reaction. If one direction is the only producer, or the only "
            "consumer, of some metabolite, the reaction has to run that way and the other direction "
            "is deleted. This is applied to the intact network before the removal as well, so a "
            "metabolite fed and drained only by the two directions of one reaction counts as "
            "inoperative from the start.",
            "Nothing is random except the choice of the reaction to remove.",
        ]
    if isinstance(rule, ActivityEnergyRule):
        return [
            "There is no network to supply: the model lives on a square grid of L × L sites, which "
            "it builds itself.",
            "Every site carries two numbers: an activity, which is never negative, and an energy.",
            "Activity grows where there is enough energy and dies where there is not. With a "
            "negative b, activity also helps itself: where there is already much of it, it grows "
            "faster. A cubic term keeps it from growing without bound.",
            "Activity spreads to the four neighbouring sites, and wherever activity moves, the same "
            "amount of energy moves with it. Apart from that the energy of a site does not change: "
            "energy is only moved around, never made or used up inside the grid.",
            "Activity is noisy, the more so the more of it there is. Where there is none, there is "
            "no noise either: a grid without any activity stays quiet for ever.",
            "Self-organized ensemble: whenever the grid has become quiet, one site chosen at random "
            "is given a little activity and the same amount of energy. The burst that follows, "
            "until the grid is quiet again, is one avalanche, and one step of the run. Activity "
            "that reaches the edge of the grid leaves it and takes its energy along. Driving thus "
            "adds energy and avalanches remove it, and the two balance on their own.",
            "Fixed-energy ensemble: the grid is closed on itself (opposite edges joined), nothing is "
            "added, and the total energy stays what it was at the start. One step is one unit of "
            "time. This shows which states exist at a given energy.",
            "The equations are integrated in small steps of length Δt. Each step first draws every "
            "site's new activity exactly from the linear and noisy part of the equation, then "
            "applies the nonlinear terms. Runs with different seeds differ.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if _attention(rule):
        return [
            "Total volume: the volumes of all topics added up.",
            "Largest volume: the volume of the topic that leads at that moment.",
            "Mean memory: the average over topics of the remembered content.",
            "Peaks: every time a topic's volume passes through a maximum after the transient, its "
            "height, time and topic are kept. The run reports their number, their mean and largest "
            "height, and the number of peaks per topic per unit of time.",
            "Per topic at the end: its volume and its memory.",
        ]
    if isinstance(rule, FluxCascadeRule):
        return [
            "Damage: the number of reactions lost, the removed ones included, and the same as a "
            "share of the reactions that could run before the removal.",
            "Metabolites lost: how many metabolites can no longer be kept at a steady level.",
            "Rounds: how many rounds the cascade took.",
            "Per node: whether it is present, removed, lost, a deleted direction of a reversible "
            "reaction, or inoperative from the start, and the round in which it went.",
            "Across many runs with a random removed reaction: the distribution of the damage. In "
            "the source most removals cost a few reactions and a few cost very many.",
        ]
    if isinstance(rule, ActivityEnergyRule):
        return [
            "Self-organized ensemble, per avalanche: its size (the activity added up over all sites "
            "and over its duration), its duration, and the mean energy per site when it started.",
            "Mean energy: the energy per site after each avalanche. With a strongly negative b it "
            "follows a sawtooth: a slow rise while small avalanches come and go, then a sudden drop "
            "when one avalanche sweeps the whole grid.",
            "Largest and mean size, longest duration, and the lowest, highest and mean energy over "
            "the second half of the run.",
            "Fixed-energy ensemble: the mean activity per site over time and over the second half of "
            "the run, and the mean energy, which must not move.",
            "At the end: the activity and the energy of every site, row by row.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """What the sources' own analysis says about the chosen parameters."""
    rule: Any = spec.rule
    out: list[str] = []
    if _attention(rule):
        rp, rc, k = float(p["production_rate"]), float(p["consumption_rate"]), float(p["capacity"])
        if rp > 0 and rc > 0:
            out.append(f"A single topic with an audience that never forgets rises and falls once, "
                       f"with a largest volume of K r_p / (2 r_c) = "
                       f"{closed.attention_peak_height(rp, rc, k):.4g} and a rise and fall that both take "
                       f"a time of about 1 / r_p = {1.0 / rp:.3g}. Raising both rates together leaves "
                       "the height unchanged and makes the peak shorter (the source's Eq. 12).")
        alpha, c, n = float(p["memory_decay"]), float(p["competition"]), int(p["topics"])
        if alpha > 0 and rc > 0:
            out.append(f"If all {n} topics had the same volume and nothing changed, that volume would be "
                       f"{closed.attention_equal_state(n, rc, alpha, c, k):.3g} each (from the equations; "
                       "the source does not discuss this state, and with its parameters the topics do "
                       "not stay there).")
        return out
    if isinstance(rule, ActivityEnergyRule):
        a, b, c, w = (float(p[x]) for x in ("a", "b", "c", "omega"))
        if c > 0 and w > 0:
            lower, upper = closed.sob_mean_field_bistable_range(a, b, c, w)
            if b < 0:
                out.append(f"Without noise and without space, a quiet and an active state would both be "
                           f"stable for energies between {lower:.3g} and {upper:.3g} per site. Noise "
                           "narrows this range and moves it; for small |b| it removes it altogether and "
                           "the transition becomes gradual. The source finds, for a = −1.3 and "
                           "ω = c = D = σ = 1: a range of about 0.53 to 0.73 for b = −2, about 1.13 to "
                           "1.17 for b = −1, and a gradual transition near 1.4 for b = −0.1.")
            else:
                out.append(f"With b not negative there is no facilitation: without noise the transition "
                           f"is gradual and sits at an energy of {upper:.3g} per site; noise moves it up.")
        dt = float(p["dt"])
        if dt > 0.02:
            out.append(f"The step Δt = {dt:g} is coarse: results depend on it in the first order. At "
                       "b = −2 the active state came out 4% too dense with Δt = 0.02 and 19% with 0.1.")
        if p[rule.ensemble] == "self-organized":
            out.append("One step is one avalanche. Most take a moment; one that sweeps the whole grid "
                       "takes far longer, and its cost grows with the number of sites.")
        return out
    if isinstance(rule, FluxCascadeRule) and getattr(graph, "kind", "none") == "static" and graph.directed:
        m = float(p[rule.metabolites])
        if m == int(m) and 1 <= m < graph.n_nodes:
            src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
            if np.any((src < m) == (graph.indices < m)):
                out.append(f"With {int(m)} metabolites this network has arrows between two metabolites or "
                           "two reactions, so a run will be refused. Metabolites must be the first "
                           "nodes, and every arrow must join a metabolite and a reaction.")
                return out
            classes = closed.flux_metabolite_classes(graph, int(m))
            out.append(
                f"Of the {int(m)} metabolites, {classes['reservoir']} have no producer or no consumer "
                f"and count as reservoirs. {classes['UU']} have exactly one producer and one consumer: "
                "removing either reaction takes the other with it. "
                f"{classes['BS']} have one producer and several consumers, or the reverse: losing the "
                "single one takes all the others. "
                f"{classes['BN']} have several of both and do not pass a single failure on. (Each "
                "direction of a reversible reaction is counted as a reaction here.)")
    return out
