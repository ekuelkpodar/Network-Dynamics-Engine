"""Explanations for the models of batch B07 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b06`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    AdaptiveContactRule,
    ChemotaxisAggregationRule,
    CollectiveMemoryRule,
    CrossDiffusionRule,
    ModelSpec,
    TargetCellViralRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TargetCellViralRule):
        return [
            "Before treatment the patient is at a steady state: free virus infects target cells, and infected "
            "cells release new virus and die.",
            f"From time 0 the drug makes a share {_sym(spec, rule.eta_param)} of the new virus noninfectious; "
            f"free virus is cleared at rate {_sym(spec, rule.c_param)} and infected cells die at rate "
            f"{_sym(spec, rule.delta_param)}.",
            "Infectious virus made before the drug still infects cells for one more round, so the total viral "
            "load first holds level for a short while and then falls.",
        ]
    if isinstance(rule, CollectiveMemoryRule):
        p, q, r = _sym(spec, rule.p_param), _sym(spec, rule.q_param), _sym(spec, rule.r_param)
        return [
            f"A new cultural product starts with all its attention in communicative memory (people talking "
            f"about it), which fades at rate {p}.",
            f"At rate {r} that memory passes into cultural memory (records, archives), which fades only at "
            f"rate {q}.",
            "The attention it receives is the sum of the two, so it falls fast at first and slowly later."
            + (" Time moves in whole steps." if rule.discrete else ""),
        ]
    if isinstance(rule, AdaptiveContactRule):
        tau = _sym(spec, rule.horizon_param)
        if rule.ex_ante:
            return [
                "Everyone keeps meeting as many people as they did before the epidemic.",
                "Each day susceptibles catch the disease in proportion to how many of their contacts are "
                "with infected people, and the infected recover at a fixed daily rate.",
            ]
        return [
            "Meeting people is valuable, so before the epidemic everyone makes the number of contacts "
            "that suits them best.",
            f"Each day healthy people look {tau} days ahead, assume the disease will stay as common as it "
            "is today, and cut back their contacts until the value of one more meeting equals the "
            "added risk of falling ill.",
            "Sick people also meet fewer people, because being ill makes contacts less valuable.",
            "The population then moves: some susceptibles are infected, and some infected recover.",
        ]
    if isinstance(rule, ChemotaxisAggregationRule):
        d = _sym(spec, rule.delta_param)
        return [
            "Amoebae on a ring release a chemical attractant (acrasin), which spreads out and is broken "
            "down by an enzyme.",
            "The amoebae wander at random but also crawl up the relative attractant gradient, with "
            f"strength {d}.",
            "Where amoebae gather they make more attractant, which pulls in more amoebae. When this pull "
            "beats the random spreading and the attractant's own spreading, the even layer breaks up "
            "into clumps.",
        ]
    if isinstance(rule, CrossDiffusionRule):
        lines = [
            "Two species live along a habitat whose potential U is lowest in a valley, so both drift "
            "towards the valley floor.",
            "Each species also spreads out at random and away from crowding; with cross-diffusion, "
            "species 2 moves away from places where species 1 is dense.",
            "Species 2 is pushed out of species 1's range and settles where species 1 is scarce.",
        ]
        if rule.competition:
            lines.append("Both species also grow and compete (Lotka-Volterra terms); living apart lets "
                         "them coexist where they could not in one place.")
        return lines
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TargetCellViralRule):
        return [
            "the plasma virus holding level for about a day and then falling; the results give the half-lives "
            "of free virus and infected cells, the generation time, and c and delta as Eq. 6 recovers them "
            "from the source's sampling schedule.",
        ]
    if isinstance(rule, CollectiveMemoryRule):
        return [
            "the attention bending from a steep to a shallow fall as cultural memory takes over; the results "
            "give the critical age of Eq. 7 and the exact age at which the decay rate falls to 2q.",
        ]
    if isinstance(rule, AdaptiveContactRule):
        if rule.ex_ante:
            return ["the infected share rising to a tall peak, since nobody changes behaviour."]
        return [
            "the susceptible contacts dipping as the infected share rises and recovering as it falls; "
            "compared with the ex-ante variant, fewer people are ever infected and the peak is lower.",
        ]
    if isinstance(rule, ChemotaxisAggregationRule):
        return [
            "the peak amoeba density over the mean: it stays near 1 below the onset and rises steeply "
            "once the uniform layer is unstable; the results give the growth rates from Eq. 4.11.",
        ]
    if isinstance(rule, CrossDiffusionRule):
        return [
            "the peak positions moving apart and the overlap falling as the stationary pattern forms; "
            "the final profiles are in the run's events.",
        ]
    return None
