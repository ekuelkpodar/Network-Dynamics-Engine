"""Explanations for the models of batch B14 (engines E8 and E11, clearing and
flow optimisation).

:mod:`unde.explain` asks this module after :mod:`unde.explain_b13`; each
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


# ------------------------------------------------------------------ PM-536 push-relabel flow
def _pr_how(spec: ModelSpec, rule: Any) -> list[str]:
    s, t, u = (sym(spec, n) for n in (rule.source_param, rule.sink_param, rule.max_capacity_param))
    order = {"fifo": "Junctions holding overflow wait in a queue; the one at the front pushes "
                     "until it is empty or has to be raised, and junctions that start to "
                     "overflow join the back.",
             "highest": "The overflowing junction with the highest label always goes next.",
             "generic": "An overflowing junction is picked at random each time."}[rule.selection]
    out = [
        f"Each link is a pipe with a capacity: its weight, or a whole number from 1 to {u} "
        "drawn at random when the network has no weights.",
        f"At the start every pipe out of the source {s} is filled to capacity, so the junctions "
        "next to it overflow. Each junction carries a height label: the source sits at the "
        f"number of junctions, everything else at {'its distance to the sink' if rule.labels == 'exact' else 'zero'}.",
        "An overflowing junction pushes as much of its overflow as fits through a pipe with "
        "spare room to a neighbour exactly one level lower. If no such neighbour exists, the "
        "junction is raised to one above its lowest neighbour that it can still send to.",
        order,
        f"Overflow that cannot reach the sink {t} keeps being raised until it is high enough to "
        "flow back towards the source.",
    ]
    if rule.min_cut_only:
        out.append("Junctions raised to the source's height or above stop working: the run then "
                   "finds the largest flow's value and a narrowest cut, but not the flow itself.")
    out.append("The run ends when no junction overflows.")
    return out


def _pr_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "excess at the sink: climbs to the largest flow the pipes can carry.",
        "active vertices: the number of overflowing junctions, zero at the end.",
        "largest label: never above twice the number of junctions, however long the run.",
        "At the end, the junctions that can no longer reach the sink through pipes with spare "
        "room are cut off from it by full pipes whose total capacity equals the flow.",
    ]


HOW["push-relabel"] = _pr_how
WATCH["push-relabel"] = _pr_watch
