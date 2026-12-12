"""Experiment Builder checks: validate a configuration and explain where it sits.

Hints compare the chosen parameters with known thresholds.  Each says which
approximation it rests on; none of them changes the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import models
from ..engines import engine_for
from ..engines.e7_sandpile import lattice_sides
from ..engines.stepped import SteppedEngine
from ..explain import threshold_hints
from ..spec import LinearRule, SandpileRule


def check(model: str, graph: Any, params: dict[str, Any], variant: str | None,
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

    if graph.kind not in spec.substrates:
        need = {"none": "no network", "static": "an ordinary (single-layer) network",
                "multilayer": "a network with two layers (build 'Two interdependent random graphs')",
                "adaptive": "a network that changes during the run (build 'Activity-driven network')",
                "higher-order": "a network of groups (build 'Gatherings' or 'Groups of equal size')"}
        wanted = " or ".join(need.get(k, k) for k in spec.substrates)
        return {"ok": False, "errors": [f"{spec.name} runs on {wanted}."], "hints": []}
    engine = engine_for(spec.engine, rule)
    needs_time = (engine.requires_max_time(rule) if isinstance(engine, SteppedEngine)
                  else getattr(engine, "needs_max_time", False))
    if needs_time and max_time is None:
        errors.append("This model has no natural end: set a time limit.")
    if (graph.kind == "static" and graph.directed and isinstance(engine, SteppedEngine)
            and not engine.allow_directed):
        errors.append(f"{spec.name} is defined for undirected networks.")
    if isinstance(engine, SteppedEngine):
        try:
            engine.check_params(spec, p, rule)
        except ValueError as exc:
            errors.append(str(exc).removeprefix(f"{spec.id}: ").capitalize() + ".")
    if isinstance(rule, SandpileRule) and graph.kind == "static":
        try:
            lattice_sides(graph)
        except ValueError:
            # the engine's own message names the Python call; this one names the interface's fields
            errors.append(f"{spec.name} runs on a two-dimensional lattice with open edges, where units "
                          "leave the system: build 'Lattice' with two side lengths of at least 2 and "
                          "turn off 'Wrap around edges'.")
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
