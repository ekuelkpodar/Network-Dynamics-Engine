"""Explanations for the models of batch B07 on engine E4.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b06`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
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
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TargetCellViralRule):
        return [
            "the plasma virus holding level for about a day and then falling; the results give the half-lives "
            "of free virus and infected cells, the generation time, and c and delta as Eq. 6 recovers them "
            "from the source's sampling schedule.",
        ]
    return None
