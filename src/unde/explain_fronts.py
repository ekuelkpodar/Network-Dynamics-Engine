"""Explanations for the reinforced random walk (PM-322, engine E1), the wave
equations on a graph (PM-041, engine E4) and the arrival time of a front
(PM-043, engine E10).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import analytic
from .spec import FastMarchingRule, GraphWaveRule, ModelSpec, ReinforcedWalkRule
from .substrates import metrics

#: above this size the hints skip anything that needs a full eigendecomposition
_HINT_NODES = 600

_MINE = (ReinforcedWalkRule, GraphWaveRule, FastMarchingRule)


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ReinforcedWalkRule):
        gain = ("Every time the walker crosses a link, in either direction, the weight of that link "
                "grows by the increment c." if rule.scheme == "every" else
                "The first time the walker crosses a link, the weight of that link grows by the "
                "increment; later crossings leave it as it is.")
        return [
            "Every link has a weight. At the start all weights are 1 (on a network with link "
            "weights, the link's own weight).",
            "A single walker sits on one node. At every step it moves to one of the neighbours, "
            "chosen with probability proportional to the weight of the link that leads there.",
            gain,
            "So the walk is drawn back to where it has been: the links it has used are heavier "
            "than those it has not. With increment 0 it is the ordinary random walk.",
            "The walk has no end of its own: the run stops at the step limit.",
        ]
    if isinstance(rule, GraphWaveRule):
        if rule.form == "vertex":
            return [
                "Every node has a displacement u. The nodes are masses and the links are springs: "
                "a node is pulled towards each neighbour with a force proportional to the "
                "difference of their displacements (times the link's weight, if the network has "
                "weights).",
                "The acceleration of a node is c² times the sum of those differences: "
                "d²u/dt² = −c² Δu, with Δ the network's Laplacian matrix.",
                "The run starts at rest, with displacement 1 on the initial nodes (or the values "
                "given) and 0 elsewhere.",
                "Every node feels the disturbance at once, however far away it is: this equation "
                "has no finite speed of propagation. The 'edge' variant has one.",
                "Nothing is random except a start node drawn at random. The motion never stops: "
                "give a time limit (max_time).",
            ]
        return [
            "Every link is a taut string of length 1, and the strings are joined at the nodes. "
            "Along a string the displacement obeys the ordinary wave equation with speed c.",
            "At a node the strings meet: the displacement is the same on all of them and their "
            "slopes there (weighted by the link weights, if any) add up to zero. A wave that "
            "arrives at a node with d links is passed on with the fraction 2/d into every link and "
            "reflected with the fraction 2/d − 1.",
            "The run starts at rest, with displacement 1 on the initial nodes (or the values "
            "given), and follows the displacements of the nodes at the times 1/c, 2/c, 3/c, ... "
            "(one per step). At those times they are given exactly by a simple rule: the new "
            "value at a node is twice the weighted average over its neighbours now, minus its own "
            "value one step earlier.",
            "A wave needs the time 1/c to travel one link, so a node k links away from the start "
            "stays exactly at rest until the time k/c.",
            "Nothing is random except a start node drawn at random. The run stops at the step "
            "limit, or at the time limit if one is given.",
        ]
    if isinstance(rule, FastMarchingRule):
        start = ("The front starts on the first row of the lattice (all points whose last "
                 "coordinate is 0), which it leaves at time 0." if rule.front == "row" else
                 "The front starts on the initial nodes, which it leaves at time 0.")
        return [
            "A front moves over a square or cubic lattice. At every point it advances with that "
            "point's speed F, at right angles to itself. The model computes the time T at which "
            "the front first reaches each point.",
            start,
            "Every point is 'alive' (its arrival time is final), in the 'narrow band' (next to an "
            "alive point, with a provisional time) or 'far away' (not reached by the computation).",
            "At every step the narrow-band point with the smallest provisional time becomes "
            "alive. Its neighbours that are not alive join the narrow band and their times are "
            "recomputed from the neighbours' times, the spacing h and the speed: the differences "
            "of T towards the earlier neighbour along each axis, squared and added, must equal "
            "(h/F)².",
            "Because information only travels from earlier to later points, every point is "
            "accepted once and its time is never revised. The run ends when no narrow-band point "
            "is left; with a time limit it stops before the first point that would arrive later.",
        ]
    return None


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` if the rule is not one of this module's."""
    if isinstance(rule, ReinforcedWalkRule):
        return [
            "Nodes visited and links crossed so far: with strong reinforcement the walker keeps "
            "to a small part of the network for a long time.",
            "The largest share of all crossings that fell on one link. For the ordinary random "
            "walk it shrinks towards the reciprocal of the number of links; reinforcement keeps "
            "it larger, and it differs from run to run.",
            "Per link (the list of events of a single run): how often it was crossed and its "
            "weight at the end. Per node: the number of visits.",
        ]
    if isinstance(rule, GraphWaveRule):
        out = [
            "The number of nodes above, below and exactly at zero displacement.",
            "The farthest node (in links from the start) that has moved: in the 'edge' variant it "
            "grows by one link per time unit 1/c; in the vertex-based equation it jumps to the "
            "far end of the network at once.",
            "The largest displacement over time.",
        ]
        if rule.form == "vertex":
            out.append("The sum of the displacements and the energy (squared velocities plus c² "
                       "times the squared differences along the links): both stay constant.")
        else:
            out.append("The sum of the displacements, each weighted by the node's number of links "
                       "(its total link weight): it stays constant.")
        return out
    if isinstance(rule, FastMarchingRule):
        return [
            "The number of points far away, in the narrow band and alive. The time axis is the "
            "arrival time of the point accepted last, so the curve of alive points shows how much "
            "of the lattice the front has covered by each time.",
            "Per point: its arrival time, and the order in which the points were accepted.",
            "The largest and the mean arrival time.",
        ]
    return None


def _is_tree(graph: Any) -> bool:
    return bool(graph.n_edges == graph.n_nodes - 1 and metrics.is_connected(graph))


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Where the chosen parameters sit relative to known results (empty for other models)."""
    rule = spec.rule
    out: list[str] = []
    if not isinstance(rule, _MINE) or getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return out
    if graph.directed:
        return out
    if isinstance(rule, ReinforcedWalkRule):
        c = float(p[rule.increment])
        degree = np.asarray(graph.out_degree)
        if int(degree.min()) < 1:
            return out
        if c == 0:
            out.append("With increment 0 the weights never change: this is the ordinary random walk.")
            return out
        if graph.weights is None:
            lo, hi = int(degree.min()), int(degree.max())
            back = (f"{(1 + c) / (lo + c):.3g}" if lo == hi else
                    f"between {(1 + c) / (hi + c):.3g} and {(1 + c) / (lo + c):.3g}")
            out.append(f"When the walker reaches a node with k links for the first time, it goes "
                       f"straight back with probability (1 + c)/(k + c): {back} on this network, "
                       f"against 1/k for the ordinary random walk (exact).")
            if _is_tree(graph):
                out.append(f"This network is a tree: the departures from each node are a Pólya urn, "
                           f"and the long-run shares of its links are random, with a Dirichlet "
                           f"distribution of parameters {(1 + c) / (2 * c):.3g} for the link towards "
                           f"the start and {1 / (2 * c):.3g} for every other link (the source's "
                           "Sec. 5.1; main rule; exact).")
        else:
            out.append("The link weights of this network are the weights at the start; a larger "
                       "increment relative to them means stronger reinforcement.")
        return out
    if isinstance(rule, GraphWaveRule):
        c = float(p[rule.speed])
        if c <= 0:
            return out
        if graph.weights is not None and not np.all(np.asarray(graph.weights) > 0):
            return out
        if graph.n_nodes <= _HINT_NODES:
            adj = np.asarray(graph.to_scipy().todense(), np.float64)
            top = float(np.linalg.eigvalsh(np.diag(adj.sum(axis=1)) - adj)[-1])
            if top > 0:
                out.append(f"Vertex-based equation on this network: the fastest oscillation has the "
                           f"period 2π/(c√λ) = {2 * np.pi / (c * np.sqrt(top)):.3g}, λ = {top:.4g} "
                           "being the largest eigenvalue of the Laplacian matrix (exact). Choose the "
                           "time limit as a multiple of it.")
        out.append(f"'edge' variant: one step is the time 1/c = {1 / c:.3g}, and a node k links from "
                   "the start stays exactly at rest for the first k steps (the source's "
                   "Proposition 4.3: finite speed of propagation).")
        return out
    assert isinstance(rule, FastMarchingRule)
    from .engines.e10_marching import lattice_neighbours  # here: the engines import this package

    try:
        shape, _lower, _upper = lattice_neighbours(graph)
    except ValueError:
        return out
    speed = np.asarray(p[rule.speed], np.float64)
    h = float(p[rule.spacing])
    if speed.size == 1 and float(speed.ravel()[0]) > 0 and h > 0:
        f = float(speed.ravel()[0])
        wraps = bool(graph.spec.args.get("periodic", True))
        rows = shape[-1] // 2 if wraps else shape[-1] - 1
        out.append(f"With the same speed everywhere the front from the first row reaches row r at "
                   f"the time r·h/F exactly, and the farthest row ({rows} rows away"
                   f"{', since the lattice wraps around' if wraps else ''}) at "
                   f"{analytic.eikonal_flat_front_time(rows, h, f):.4g}.")
    out.append("From a single point ('sources' variant) the computed times lie between the "
               "straight-line distance and the distance along the lattice lines, both divided by "
               "the speed; the difference from the straight-line value shrinks as the lattice is "
               "refined.")
    return out


def blocking(spec: ModelSpec, rule: Any, graph: Any, p: dict[str, Any], max_time: float | None) -> list[str]:
    """Reasons the run cannot start on this network (for the check before a run)."""
    out: list[str] = []
    if not isinstance(rule, _MINE) or getattr(graph, "kind", "none") != "static" or graph.directed:
        return out
    if isinstance(rule, FastMarchingRule):
        from .engines.e10_marching import lattice_neighbours

        try:
            lattice_neighbours(graph)
        except ValueError as exc:
            out.append(str(exc).capitalize() + ".")
        return out
    needs_links = isinstance(rule, ReinforcedWalkRule) or rule.form == "edge"
    if needs_links and graph.n_nodes and int(graph.out_degree.min()) < 1:
        out.append(f"{spec.name} needs every node to have at least one link.")
    if graph.weights is not None and not np.all(np.asarray(graph.weights) > 0):
        out.append(f"{spec.name} needs link weights greater than 0.")
    return out
