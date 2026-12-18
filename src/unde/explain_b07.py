"""Explanations for the models of batch B07 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b06`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    CollectiveMemoryRule,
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
    return None
