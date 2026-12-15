"""Explanations for advection on a directed network (PM-034, engine E3).

:mod:`unde.explain` asks this module first; each function returns ``None``
(or nothing) for every other model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import analytic
from .spec import ModelSpec

MODEL = "PM-034"
#: above this size the hints skip the equilibrium, which needs a dense decomposition
_HINT_NODES = 600


def how(spec: ModelSpec, rule: Any) -> list[str] | None:
    """The rule in plain sentences, or ``None`` for any other model."""
    if spec.id != MODEL:
        return None
    return [
        "Every node holds an amount of some content (a concentration, a load, a position). "
        "Every link is a one-way channel with a flow weight.",
        "Content leaves a node along each of its outgoing links at a rate equal to the link's "
        "weight times the amount the node holds, and arrives at the node the link points to. "
        "So a node's amount falls by its total outgoing weight times its own amount and rises by "
        "what its incoming links bring: weight times the amount at the node the link comes from.",
        "Without link weights every link has weight 1. An undirected link counts as one channel "
        "in each direction.",
        "Nothing is created or lost: the total over all nodes stays what it was at the start. "
        "Amounts that start non-negative stay non-negative.",
        "This differs from consensus on a directed network, where a node moves towards the "
        "values of the nodes it listens to and the total is not kept. When every node's outgoing "
        "weight equals its incoming weight the two are the same, and both are ordinary diffusion.",
        "There is no randomness: the same start always gives the same result. The solution is "
        "computed exactly at the requested times, not by small time steps.",
        "A run has no end of its own: set a time limit (max_time).",
    ]


def watch(spec: ModelSpec, rule: Any) -> list[str] | None:
    """What a run reports, or ``None`` for any other model."""
    if spec.id != MODEL:
        return None
    return [
        "The total over all nodes, which should not change.",
        "Smallest, largest and spread (standard deviation) of the node amounts over time. Unlike "
        "diffusion on an undirected network the amounts need not become equal: content collects "
        "where much flows in and little flows out.",
        "The final amount of every node. On a closed loop of one-way links each node ends with "
        "an amount inversely proportional to the weight of its outgoing link.",
        "A node with no outgoing link keeps everything that reaches it.",
    ]


def hints(spec: ModelSpec, graph: Any, p: dict[str, Any]) -> list[str]:
    """Statements about the chosen network from the source's propositions (empty for other models)."""
    out: list[str] = []
    if spec.id != MODEL or getattr(graph, "kind", "none") != "static" or graph.n_nodes < 2:
        return out
    if graph.weights is not None and float(np.min(graph.weights, initial=0.0)) < 0:
        return out
    n = int(graph.n_nodes)
    adj = graph.to_scipy()
    out_w = np.asarray(adj.sum(axis=1), np.float64).ravel()
    in_w = np.asarray(adj.sum(axis=0), np.float64).ravel()
    balanced = bool(np.all(np.abs(out_w - in_w) <= 1e-12 * max(1.0, float(out_w.max()))))
    strong = int(connected_components(adj, directed=True, connection="strong")[0]) == 1
    if balanced:
        out.append("Every node's outgoing weight equals its incoming weight"
                   + ("" if graph.directed else " (the network is undirected)")
                   + ": advection is then the same as consensus and as ordinary diffusion "
                     "(the source's Proposition 2)."
                   + (" All nodes tend to the same amount, the total divided by the number of nodes "
                      "(Proposition 11)." if strong else ""))
    else:
        out.append("Outgoing and incoming weights differ at some nodes, so this is not diffusion: "
                   "the total is kept but the amounts do not level out (the source's Propositions "
                   "1 and 2).")
    if not strong:
        sinks = int(np.sum(out_w == 0))
        out.append("Not every node can be reached from every other along the links. Content that "
                   "leaves a part of the network it cannot return to is gone from that part for "
                   "good, and parts with no link between them keep their own totals, so the end "
                   "state depends on where the content starts."
                   + (f" {sinks} node(s) have no outgoing link and keep all that reaches them."
                      if sinks else ""))
    elif not balanced and n <= _HINT_NODES:
        share = analytic.advection_equilibrium(graph, 1.0)
        out.append("Every node can be reached from every other, so every node ends with a positive "
                   "share of the total, whatever the start (the source's Proposition 10). On this "
                   f"network the shares run from {float(share.min()):.3g} (node {int(share.argmin())}) "
                   f"to {float(share.max()):.3g} (node {int(share.argmax())}); equal shares would be "
                   f"{1 / n:.3g}.")
    elif not balanced:
        out.append("Every node can be reached from every other, so every node ends with a positive "
                   "share of the total, whatever the start (the source's Proposition 10).")
    return out

