"""Explanations for the models of batch B05 on engine E3.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b04`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    HubsAuthoritiesRule,
    ModelSpec,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HubsAuthoritiesRule):
        return [
            "Every page has an authority weight and a hub weight, both 1 at the start.",
            "Each step a page's authority weight becomes the sum of the hub weights of the pages linking to "
            "it; then its hub weight becomes the sum of the new authority weights of the pages it links to.",
            "Both lists of weights are rescaled to unit length, and the steps repeat until nothing changes.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, HubsAuthoritiesRule):
        return [
            "which pages end with the largest authority and hub weights, and how fast the weights settle.",
            "The node values give both weights; the scalars name the top authority and the top hub.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    return []
