"""Explanations for the models of batch B03 on engine E1.

:mod:`unde.explain` asks this module after :mod:`unde.explain_b02`; each
function returns ``None`` (or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

from .spec import (
    ModelSpec,
    TokenRingRule,
)


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, TokenRingRule):
        n = _sym(spec, rule.machines_param)
        kinds = {"k-state": f"Each machine holds a number from 0 to K - 1 ({_sym(spec, rule.states_param)} "
                            "states). The bottom machine is privileged when its left neighbour (the top "
                            "machine) has the same number, and then adds 1 modulo K; any other machine is "
                            "privileged when its left neighbour differs, and then copies it.",
                 "three-state": "Each machine holds 0, 1 or 2. The bottom machine, the top machine and "
                                "the others each have their own privileges, which compare a machine with "
                                "its left and right neighbours (Dijkstra's third solution).",
                 "four-state": "Each machine holds two booleans, x and up (up is fixed true at the bottom "
                               "and false at the top). Privileges pass up the line and back down "
                               "(Dijkstra's second solution); bottom and top are not linked."}
        return [
            f"There is no given network: machines 0 to {n} sit on a ring, each seeing only its own state "
            "and its two neighbours'.",
            kinds[rule.machine],
            "At every move a daemon picks one of the privileges present, here at random, and that "
            "machine makes the move.",
            "Whatever the starting state, the ring ends up with exactly one privilege, which then "
            "travels round for ever: the system stabilizes itself.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The quantities a run reports, in words, or ``None``."""
    if isinstance(rule, TokenRingRule):
        return [
            "privileges: how many privileges (tokens) are present before each move; it falls to 1 and "
            "stays there.",
            "machine that moved: which machine the daemon chose; in the stable regime it walks round "
            "the ring.",
            "The scalars give the number of moves until the state became legitimate (exactly one "
            "privilege) for good.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, params: dict[str, Any]) -> list[str]:
    """Remarks on particular parameter values."""
    out: list[str] = []
    rule = spec.rule
    if isinstance(rule, TokenRingRule) and rule.machine == "k-state":
        n, k = float(params[rule.machines_param]), float(params[rule.states_param])
        if k < n:
            out.append("The source needs K >= N (Note 1); with fewer states the ring may never "
                       "stabilize.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, params: dict[str, Any],
             max_time: float | None) -> list[str]:
    """Reasons a run cannot start, in words."""
    return []
