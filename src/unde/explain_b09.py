"""Explanations for the models of batch B09 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b08`; each
function returns ``None`` for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    LeakyAccumulatorRule,
    ModelSpec,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, LeakyAccumulatorRule):
        k, beta = _sym(spec, rule.leak_param), _sym(spec, rule.inhibition_param)
        lines = [
            f"Every alternative has an accumulator. On each step it takes in its own evidence, loses a "
            f"share {k} of what it already holds, and is pushed down by {beta} times the total held by "
            "all the others.",
            "Noise is added to each accumulator on every step, so two alternatives with almost the same "
            "evidence can come out either way.",
        ]
        if not rule.linear:
            lines.append("An accumulator that falls to zero is held there, so a unit that has lost the "
                         "race cannot push its rivals up.")
        if rule.difference_criterion:
            lines.append("The choice is made when the leading accumulator is ahead of the next one by "
                         "the threshold, not when it reaches the threshold itself.")
        else:
            lines.append("The choice is made when an accumulator reaches the threshold; with a "
                         "threshold of zero the run lasts its whole length and the most active "
                         "accumulator wins.")
        return lines
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to read in the results, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, LeakyAccumulatorRule):
        return [
            "chose_correct and decision_steps are the two halves of the answer: whether the right "
            "alternative won and how long it took, which is the speed-accuracy trade-off the "
            "threshold sets.",
            "net_leak is k - beta, the one number that decides the shape of the time-accuracy curve: "
            "zero makes the run a plain diffusion whose accuracy keeps improving, positive makes it "
            "level off.",
            "difference is how far the correct accumulator is ahead of the best of the others, and "
            "most_minus_next the same gap for whichever unit happens to lead.",
            "reached_threshold says whether the run ended on the criterion or simply ran out of "
            "steps, which is what tells a decision apart from a time-controlled response.",
        ]
    return None
