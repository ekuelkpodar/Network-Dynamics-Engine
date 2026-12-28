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


# ------------------------------------------------------------------ PM-502 graph pebbling
def _peb_how(spec: ModelSpec, rule: Any) -> list[str]:
    p, v, k, w = (sym(spec, n) for n in (rule.pebbles_param, rule.target_param,
                                         rule.request_param, rule.cost_param))
    lay = ("all on one node as far as possible from the target" if rule.distribution == "farthest"
           else "each on a node picked at random" + ("" if rule.allow_target
                                                    else ", never the target itself"))
    out = [
        f"{p} pebbles are laid on the network, {lay}.",
        f"A move takes {w} pebbles off one node and puts one pebble on a neighbouring node; "
        "the rest are lost.",
        f"The goal is to get {k} pebble(s) onto node {v}.",
    ]
    if rule.solver == "chung":
        out.append("The moves follow the recipe in the proof of Chung's theorem: split the cube "
                   "into the half containing the target and the other half, then either solve "
                   "the target's half directly, or first bring two pebbles to the target's "
                   "neighbour in the other half and step one across, or ferry pebbles across in "
                   "pairs, depending on how many pebbles each half holds and how many nodes hold "
                   "an odd number.")
    else:
        out.append("The moves are found by trying every possible sequence"
                   + (" of moves towards the target" if rule.toward_only else "")
                   + ", so if none is found, none exists.")
    out.append("The moves are then played one at a time.")
    return out


def _peb_watch(spec: ModelSpec, rule: Any) -> list[str]:
    return [
        "pebbles at the target: reaches the number asked for when the distribution can do it.",
        "pebbles on the graph: every move loses pebbles, so the total only falls.",
        "On the n-cube, 2^n pebbles always suffice, but 2^n - 1 all on the far corner do not.",
    ]


HOW["graph-pebbling"] = _peb_how
WATCH["graph-pebbling"] = _peb_watch
