"""Explanations for the models of batch B06 on engine E5.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b05`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import ModelSpec, OnOffAggregationRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, OnOffAggregationRule):
        m, a, b = _sym(spec, rule.sources_param), _sym(spec, rule.alpha_param), _sym(spec, rule.block_param)
        order = ("ON and OFF periods take turns" if rule.alternating
                 else "each new period is ON or OFF with probability 1/2, independently")
        return [
            f"Each of {m} sources sends one packet per time slot while ON and nothing while OFF; {order}.",
            f"Period lengths have a heavy tail with index {a}: the chance a period lasts longer than u slots "
            f"falls only like u^-{a}, so very long periods keep turning up.",
            f"The packets of all sources are added up over blocks of {b} slots; each step is one block.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, OnOffAggregationRule):
        return [
            "the block load wandering around its mean for long stretches instead of averaging out; the "
            "results compare the Hurst exponent read from the trace with H = (3 - alpha)/2.",
        ]
    return None
