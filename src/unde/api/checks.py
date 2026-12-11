"""Experiment Builder checks: validate a configuration and explain where it sits.

Hints compare the chosen parameters with known thresholds.  Each says which
approximation it rests on; none of them changes the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import models
from ..explain import threshold_hints
from ..spec import LinearRule
from ..substrates import StaticGraph


def check(model: str, graph: StaticGraph, params: dict[str, Any], variant: str | None,
          max_time: float | None, max_steps: int | None) -> dict[str, Any]:
    errors: list[str] = []
    hints: list[dict[str, str]] = []

    def hint(level: str, text: str) -> None:
        hints.append({"level": level, "text": text})

    try:
        spec = models.get(model)
    except KeyError as exc:
        return {"ok": False, "errors": [str(exc).strip("'\"")], "hints": []}
    try:
        p = spec.resolve_params(dict(params))
        rule = spec.rule_for(variant)
    except (ValueError, KeyError) as exc:
        return {"ok": False, "errors": [str(exc).strip("'\"")], "hints": []}

    if isinstance(rule, LinearRule):
        if rule.mode == "flow" and max_time is None:
            errors.append("This model runs in continuous time with no end state: set a time limit.")
        if rule.mode != "flow" and np.any(graph.out_degree == 0) and rule.operator != "L-left":
            errors.append("Some nodes have no links, so a walk from them is undefined. "
                          "Use a connected network.")
    recurrent = spec.id in {"PM-002", "PM-004", "PM-006"}
    if recurrent and max_time is None and max_steps is None:
        hint("warn", "This model can stay active indefinitely. Without a time limit it runs until "
             "it dies out or reaches the default limit of 50 million events.")

    hints.extend(threshold_hints(spec, graph, p))
    if spec.source.substitute:
        hint("info", "Implemented from a substitute source: the registry's own source could not "
             "be read or does not define this process. See the model's details.")
    return {"ok": not errors, "errors": errors, "hints": hints}
