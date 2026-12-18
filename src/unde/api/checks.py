"""Experiment Builder checks: validate a configuration and explain where it sits.

Hints compare the chosen parameters with known thresholds.  Each says which
approximation it rests on; none of them changes the run.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import (
    explain_banking,
    explain_consensus,
    explain_fronts,
    explain_games2,
    explain_markets,
    explain_points,
    models,
)
from ..engines import engine_for
from ..engines.e7_sandpile import lattice_sides
from ..engines.stepped import SteppedEngine
from ..explain import threshold_hints
from ..spec import LinearRule, SandpileRule
from ..substrates import metrics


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
            and not engine.allows_directed(rule)):
        errors.append(f"{spec.name} is defined for undirected networks.")
    if (graph.kind == "static" and not graph.directed and isinstance(engine, SteppedEngine)
            and engine.needs_directed):
        errors.append(f"{spec.name} is defined for directed networks.")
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
        if rule.mode == "flow" and max_time is None and rule.horizon is None:
            errors.append("This model runs in continuous time with no end state: set a time limit.")
        if (rule.mode != "flow" and np.any(graph.out_degree == 0)
                and rule.operator not in ("L-left", "holdings")):
            errors.append("Some nodes have no links, so a walk from them is undefined. "
                          "Use a connected network.")
        if rule.operator == "holdings" and rule.leverage is not None and rule.impact is not None:
            from ..engines.e3_linear import holdings_operator

            try:
                holdings_operator(graph, p[rule.leverage], p[rule.impact])
            except ValueError as exc:
                errors.append(str(exc).capitalize() + ".")
        if (rule.no_return and not graph.directed and graph.n_nodes
                and 0 < int(graph.out_degree.min()) < 2):
            errors.append(f"{spec.name} needs every node to have at least two neighbours.")
        if rule.nonnegative_weights and graph.weights is not None and graph.weights.min(initial=0.0) < 0:
            errors.append(f"{spec.name} needs link weights that are not negative.")
        if rule.simple_graph and (graph.directed or graph.weights is not None):
            errors.append(f"{spec.name} is defined for undirected networks without link weights.")
        elif rule.reweight != "none" and not graph.directed and not metrics.is_connected(graph):
            errors.append(f"{spec.name} needs a connected network: every node must be reachable "
                          "from every other.")
    from .. import explain_b01  # here, so that the shared import line stays as it is
    errors.extend(explain_b01.blocking(spec, rule, graph, p, max_time))
    from .. import explain_b02  # here, so that the shared import line stays as it is
    errors.extend(explain_b02.blocking(spec, rule, graph, p, max_time))
    from .. import explain_b03  # here, so that the shared import line stays as it is
    errors.extend(explain_b03.blocking(spec, rule, graph, p, max_time))
    from .. import explain_b04  # here, so that the shared import line stays as it is
    errors.extend(explain_b04.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_markets.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_banking.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_fronts.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_games2.blocking(spec, rule, graph, p, max_time))
    from .. import explain_economy  # here, so that the shared import line stays as it is
    errors.extend(explain_economy.blocking(spec, rule, graph, p, max_time))
    from .. import explain_markets2  # here, for the same reason
    errors.extend(explain_markets2.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_points.blocking(spec, rule, graph, p, max_time))
    from .. import explain_points2  # here, so that the shared import line stays as it is
    errors.extend(explain_points2.blocking(spec, rule, graph, p, max_time))
    errors.extend(explain_consensus.blocking(spec, rule, graph, p, max_time))
    from .. import explain_protocols  # here, so that the shared import line stays as it is
    errors.extend(explain_protocols.blocking(spec, rule, graph, p, max_time))
    from .. import explain_control  # here, so that the shared import line stays as it is
    errors.extend(explain_control.blocking(spec, rule, graph, p, max_time))
    from .. import explain_swarms  # here, so that the shared import line stays as it is
    errors.extend(explain_swarms.blocking(spec, rule, graph, p, max_time))
    from .. import explain_navigation  # here, so that the shared import line stays as it is
    errors.extend(explain_navigation.blocking(spec, rule, graph, p, max_time))
    from .. import explain_ecology  # here, for the same reason
    errors.extend(explain_ecology.blocking(spec, rule, graph, p, max_time))
    from .. import explain_automata  # here, for the same reason
    errors.extend(explain_automata.blocking(spec, rule, graph, p, max_time))
    from .. import explain_foodwebs  # here, for the same reason
    errors.extend(explain_foodwebs.blocking(spec, rule, graph, p, max_time))
    from .. import explain_criticality  # here, for the same reason
    errors.extend(explain_criticality.blocking(spec, rule, graph, p, max_time))
    from .. import explain_markets3  # here, for the same reason
    errors.extend(explain_markets3.blocking(spec, rule, graph, p, max_time))
    from .. import explain_wireless  # here, for the same reason
    errors.extend(explain_wireless.blocking(spec, rule, graph, p, max_time))
    recurrent = spec.id in {"PM-002", "PM-004", "PM-006"}
    if recurrent and max_time is None and max_steps is None:
        hint("warn", "This model can stay active indefinitely. Without a time limit it runs until "
             "it dies out or reaches the default limit of 50 million events.")

    hints.extend(threshold_hints(spec, graph, p))
    if spec.source.substitute:
        hint("info", "Implemented from a substitute source: the registry's own source could not "
             "be read or does not define this process. See the model's details.")
    return {"ok": not errors, "errors": errors, "hints": hints}
