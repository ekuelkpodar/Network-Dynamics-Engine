"""Explanations for the models of batch B15 (engine E9, queueing and particles).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b14`; each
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


# ------------------------------------------------------------------ PM-565 SSR process
def _ssr_how(spec: ModelSpec, rule: Any) -> list[str]:
    n, lam, m = (sym(spec, k) for k in (rule.states_param, rule.mixing_param, rule.restarts_param))
    return [
        f"There are {n} states, numbered 1 to {n}, like the steps of a staircase.",
        f"From a state above 1, with probability {lam} the next state is drawn evenly from the "
        f"states below the current one; otherwise it is drawn evenly from all {n} states.",
        f"From state 1 the process restarts on a state drawn evenly from all {n}.",
        f"The run counts how often each state is visited, over {m} restarts.",
    ]


def _ssr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    lam = sym(spec, rule.mixing_param)
    return [
        "With only downward jumps, state i is visited in proportion to 1/i: Zipf's law.",
        f"With noise, the visits fall off as i to the power -{lam}; the fitted rank exponent "
        f"in the series settles on {lam}.",
        "Low states take most of the visits: state 1 is reached once per restart.",
    ]


HOW["sample-space-reducing"] = _ssr_how
WATCH["sample-space-reducing"] = _ssr_watch
