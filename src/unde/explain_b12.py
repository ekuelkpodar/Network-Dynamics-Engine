"""Explanations for the models of batch B12 (engine E6, branching).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b11`; each
function returns ``None`` for every other model.  Each model's sentences
are kept in :data:`HOW` and :data:`WATCH`, keyed by the rule's kind, as
functions of the spec and the rule.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .spec import ModelSpec

Lines = Callable[[ModelSpec, Any], list[str]]
HOW: dict[str, Lines] = {}
WATCH: dict[str, Lines] = {}


def sym(spec: ModelSpec, name: str) -> str:
    """The symbol of parameter ``name``."""
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    f = HOW.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    f = WATCH.get(getattr(rule, "kind", ""))
    return None if f is None else f(spec, rule)


# ------------------------------------------------------------------ PM-400 urn with triggering
def _urn_how(spec: ModelSpec, rule: Any) -> list[str]:
    rho, nu = sym(spec, rule.rho_param), sym(spec, rule.nu_param)
    n0, n = sym(spec, rule.initial_param), sym(spec, rule.draws_param)
    out = [
        f"An urn starts with {n0} balls, all of different colours.",
        f"Each turn one ball is drawn, written down and put back with {rho} extra copies "
        "of itself, so colours drawn before become likelier.",
        f"If the colour had never been drawn before, {nu} + 1 balls of brand-new colours "
        "are also put in: each novelty opens up new possibilities.",
    ]
    if rule.semantic:
        eta = sym(spec, rule.eta_param)
        out += [
            "Every colour belongs to a group: the starting balls are split into groups, and "
            "the new balls brought in by one novelty form a new group of their own.",
            "The next draw favours colours related to the last one drawn (its own group, the "
            "colour that brought that group in, and the colours the last one brought in); "
            f"every other ball counts only {eta} as much.",
        ]
    out.append(f"This is repeated {n} times.")
    return out


def _urn_watch(spec: ModelSpec, rule: Any) -> list[str]:
    out = [
        "distinct elements drawn against draws, on log scales: a straight line whose slope "
        "is the Heaps exponent, nu/rho while triggering is weaker than reinforcement, and a "
        "slope of 1 when it is stronger.",
        "share of draws that were new: falls as the urn fills with familiar colours.",
        "elements in the urn: the space of possibilities, which grows with every novelty.",
    ]
    if rule.semantic:
        out.append("The recorded sequence of groups: draws of the same group come in bursts, "
                   "which a reshuffled sequence does not show.")
    return out


HOW["urn-triggering"] = _urn_how
WATCH["urn-triggering"] = _urn_watch
