"""Explanations for the two local-field models of engine E1: random-field
spins under a slowly changing external field, and threshold units with stored
states.

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import analytic
from .spec import FieldSweepRule, ModelSpec, ThresholdUnitRule


def _sym(spec: ModelSpec, name: str) -> str:
    return spec.param(name).symbol or name


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, FieldSweepRule):
        lo, hi = rule.states
        j, r = _sym(spec, rule.coupling), _sym(spec, rule.disorder)
        return [
            f"Every node is a spin that points {lo} or {hi}. There is no thermal noise: nothing "
            "happens by chance once the run has started.",
            f"Each node feels a local field made of three parts: {j} for every neighbour pointing {hi} "
            f"and −{j} for every neighbour pointing {lo} (times the link weight on a weighted network); "
            f"its own random field, drawn at the start of the run from a normal distribution with mean "
            f"0 and standard deviation {r}; and the external field, the same for all nodes.",
            f"A node points {hi} when its local field is positive and {lo} when it is negative. It "
            "flips when the sign of its local field changes.",
            f"The run starts with every node {lo} and the external field so low that this is stable. "
            "The field is then raised just far enough for one node to flip. That flip raises the local "
            "field of its neighbours, some of which may flip too, and so on: an avalanche. The "
            "external field stands still while an avalanche runs.",
            "One step of the run is one avalanche. Its size is the number of nodes that flipped; its "
            "duration counts the rounds of flips, each round being the nodes destabilised by the round "
            "before.",
            f"With sweep 'up' the run ends when every node is {hi}. With 'loop' the field is then "
            f"lowered in the same way until every node is {lo} again, which traces a hysteresis loop. "
            "With 'path' the field visits the listed turning fields in order and the run ends at the "
            "last one.",
            "A property proved in the source: if the field goes back to a value where it turned round "
            "before, without having left the range in between, every node is back in exactly the state "
            "it had there (return-point memory).",
        ]
    if isinstance(rule, ThresholdUnitRule):
        off, on = rule.states
        u, w, n = _sym(spec, rule.threshold), _sym(spec, rule.rate), _sym(spec, rule.memories)
        return [
            f"Every node is a unit that is either {off} (0) or {on} (1). Every link has a strength, "
            "which may be positive or negative.",
            f"The input of a unit is the sum of the strengths of its links to the units that are {on}.",
            f"Each unit is re-examined at random moments, on average {w} times per unit of time, "
            f"independently of the others. When examined it becomes {on} if its input is above the "
            f"threshold {u} and {off} if its input is below; if the input equals the threshold exactly "
            "the unit is left as it is. Units are never updated together.",
            f"With {n} > 0 stored states the strengths are built from them: the link between two units "
            "gets +1 for every stored state in which the two units are in the same state and −1 for "
            "every stored state in which they differ. The stored states are random on/off patterns, "
            "the same in every run. With no stored states the link weights of the network are the "
            "strengths; on a directed network a link from j to i is the strength with which j acts on i.",
            "The run starts at one of the stored states, picked at random, with a chosen number of "
            "units inverted; or with every unit on or off at random.",
            "The run ends when no unit would change if examined: a stable state. With symmetric "
            "strengths and threshold 0 every change lowers the energy, so the run must end; with "
            "strengths that differ in the two directions it may not, and stops at the step limit.",
            "One step of the run is one unit of time divided by the attempt rate: on average every "
            "unit is examined once per step.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, FieldSweepRule):
        return [
            "The magnetization (the share of nodes up minus the share down) against the external "
            "field: a smooth curve when the disorder is large, a curve with a jump when it is small.",
            "The avalanches: how many there were, the size of the largest as a number and as a share "
            "of the network, and the field at which it happened. A single run keeps every avalanche "
            "(field, size, duration) as events.",
            "Vary the disorder: below a critical value one avalanche flips a large part of the "
            "network at once; above it avalanches stay small; near it avalanches of all sizes occur "
            "and their sizes follow a power law over a wide range.",
            "With sweep 'loop', the rising and the falling branch differ (hysteresis). Across many "
            "runs the largest avalanche varies because the random fields are drawn afresh.",
        ]
    if isinstance(rule, ThresholdUnitRule):
        return [
            "Errors: the number of units that differ from the stored state the run is compared with "
            "(the one it started from or, with a random start, the stored state nearest to the "
            "start). 0 at the end means that state was recalled exactly.",
            "The energy over time: with symmetric strengths and threshold 0 it never rises.",
            "How long the run took to become stable, and how many units changed.",
            "The distance of the final state from the nearest stored state, also counting the "
            "inverses of the stored states, which are stable whenever the stored states are.",
            "Vary the number of stored states: recall is nearly perfect while it is small compared "
            "with the number of units and breaks down beyond about 0.15 times that number. Across "
            "many runs look at the distribution of errors: runs either end near the stored state or "
            "far from it.",
        ]
    return None


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if getattr(graph, "kind", "none") != "static":
        return out
    if isinstance(rule, FieldSweepRule):
        j, r = float(p[rule.coupling]), float(p[rule.disorder])
        total = j * float(np.mean(graph.out_strength)) if graph.n_nodes else 0.0
        out.append("On a cubic lattice with J = 1 the source estimates the critical disorder at "
                   "R = 2.21 (a preliminary value there): below it one avalanche flips a finite share "
                   "of the lattice, above it avalanches stay small.")
        if total > 0:
            rc = analytic.rfim_mean_field_critical_disorder(total)
            out.append(f"Here an average node is coupled to its neighbours with a total of {total:.3g}. "
                       f"The source's mean-field theory, exact when every node is coupled equally to "
                       f"every other, puts the critical disorder at (2/π)^½ times that total: {rc:.3g}. "
                       f"R = {r:.3g} is {'below' if r < rc else 'above'} it. On sparse networks the true "
                       "value is lower: for the cubic lattice the formula gives 4.79 against the measured 2.21.")
        else:
            out.append("With no coupling every node flips on its own when the external field passes "
                       "minus its random field: every avalanche has size 1.")
    if isinstance(rule, ThresholdUnitRule):
        n_mem = int(float(p[rule.memories]))
        n = graph.n_nodes
        if n_mem == 0:
            out.append("No stored states: the link weights are the connection strengths. The run is "
                       "sure to end in a stable state only if the strengths are the same in both "
                       "directions (an undirected network) and the threshold is 0.")
        else:
            complete = (not graph.directed) and graph.n_edges == n * (n - 1) // 2
            out.append(f"{n_mem} stored states on {n} units: the source finds that about 0.15 N = "
                       f"{0.15 * n:.3g} states can be stored before errors in recall become severe.")
            if complete and n_mem > 1:
                bit = analytic.hopfield_bit_error_probability(n, n_mem)
                out.append(f"The source's estimate (its Eq. 10) of the chance that a given unit of a "
                           f"stored state is unstable is {bit:.2g}, which makes a stored state entirely "
                           f"stable with probability about {math.exp(-n * bit):.2g}. The estimate is rough: "
                           "for N = 100 and n = 10 it gives 0.40 where the source's own simulation, and "
                           "this one, give about 0.6.")
            elif not complete:
                out.append("The source's simulations connect every pair of units (a complete network). "
                           "On this network only linked pairs carry a strength, so fewer states can be stored.")
    return out
