"""Explanations for the models of batch B04 on engine E2.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b03`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    ArgumentationRule,
    GraphBurningRule,
    ModelSpec,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, GraphBurningRule):
        choose = {"random": "one unburned node, picked at random, is set on fire as a new source",
                  "center-first": "a new source is set on fire: a central node first (one closest to "
                                  "every other node), then unburned nodes at random",
                  "farthest": "the unburned node farthest from the fire is set on fire as a new source",
                  "sequence": "the node given for that round in the initial values is set on fire as a "
                              "new source (nodes are given the round number, 0 for none)"}[rule.strategy]
        return [
            "Every node is unburned at the start, and a burned node stays burned.",
            "In each round, every node burned in an earlier round sets all its neighbours on fire.",
            f"Then, if unburned nodes remain, {choose}.",
            "The run ends when every node is burned; the number of rounds is the length of the burning "
            "sequence, and the fewest possible rounds is the graph's burning number.",
        ]
    if isinstance(rule, ArgumentationRule):
        if rule.semantics == "pollock":
            return [
                "Each node is an argument and each link an attack from one argument to another.",
                "Level 0 holds every argument; each next level holds the arguments that nothing in the "
                "previous level attacks (Pollock's levels).",
                "Even levels shrink and odd levels grow until they repeat; the odd levels end at the "
                "grounded extension: the arguments a sceptical reasoner accepts.",
            ]
        return [
            "Each node is an argument and each link an attack from one argument to another.",
            "Nothing is accepted at the start.",
            "In each round, an argument is accepted when every argument attacking it is attacked by an "
            "accepted argument (it is defended); unattacked arguments are accepted in the first round.",
            "The accepted set only grows; when it stops changing it is the grounded extension. Arguments "
            "attacked by it are defeated, and the rest stay undecided.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What to look at in a run, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, GraphBurningRule):
        return [
            "the burned nodes, which grow both by spreading and by one new source per round.",
            "The scalars give the rounds taken; the events list the sources in order, and each node "
            "records the round it caught fire.",
        ]
    if isinstance(rule, ArgumentationRule):
        return [
            "the accepted arguments grow round by round, and with them the defeated ones.",
            "The scalars count the arguments in, out and undecided at the end; each node records its "
            "label (1 in, -1 out, 0 undecided).",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    return []


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    return []
