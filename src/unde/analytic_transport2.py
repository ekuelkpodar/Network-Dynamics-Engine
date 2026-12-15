"""Closed-form results for advection on a directed network (PM-034).  The
functions are re-exported by :mod:`unde.analytic`.

Source: Chapman, Mesbahi, "Advection on graphs", 50th IEEE Conference on
Decision and Control and European Control Conference (2011), pp. 1461-1466.
Each function states the assumption under which its result holds.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = [
    "advection_cycle_equilibrium", "advection_equilibrium", "advection_generator",
    "advection_is_balanced",
]


def _flows(graph: StaticGraph) -> Floats:
    """Dense matrix F with F[i, j] the flow weight of the link i -> j (1 without weights)."""
    flows = np.asarray(graph.to_scipy().todense(), np.float64)
    if flows.size and float(flows.min()) < 0:
        raise ValueError("flow weights must not be negative")
    return flows


def advection_generator(graph: StaticGraph) -> Floats:
    """The out-degree Laplacian L_out of the source (below its Eq. 2), as a dense matrix.

    Entry (i, i) is the summed weight of the links leaving node i; entry (i, j),
    i != j, is minus the weight of the link j -> i.  The advection dynamics are
    dx/dt = -L_out x (Eq. 3).  Every column sums to zero.
    """
    flows = _flows(graph)
    return np.asarray(np.diag(flows.sum(axis=1)) - flows.T, np.float64)


def advection_is_balanced(graph: StaticGraph, tol: float = 1e-12) -> bool:
    """Whether every node's outgoing weight equals its incoming weight.

    Proposition 2 of the source: advection and consensus (dx/dt = -L_in x) are
    the same dynamics for every start exactly when this holds.  ``tol`` is
    relative to the largest weighted degree.
    """
    flows = _flows(graph)
    out, into = flows.sum(axis=1), flows.sum(axis=0)
    scale = max(1.0, float(out.max(initial=0.0)))
    return bool(np.all(np.abs(out - into) <= tol * scale))


def advection_equilibrium(graph: StaticGraph, total: float = 1.0) -> Floats:
    """The state the advection dynamics tend to, for a start whose values sum to ``total``.

    It is the vector v with L_out v = 0 (Eq. 6: at every node the flow out
    equals the flow in), scaled so that its entries sum to ``total``
    (Proposition 1: the sum never changes).  Assumes that L_out has rank
    n - 1, which the source's Corollary 5 gives for a graph that contains a
    rooted in-branching (one node that every other node reaches); otherwise
    the limit depends on more than the sum and a ``ValueError`` is raised.

    The source's Proposition 10 prints the limit as (1/sqrt(n)) (1^T x0) v
    with v of unit length; that has the sum 1^T x0 only when the entries of v
    add up to sqrt(n), so the scaling used here is the one that keeps the sum.
    """
    gen = advection_generator(graph)
    n = gen.shape[0]
    if n == 0:
        raise ValueError("the network has no nodes")
    _, sing, vt = np.linalg.svd(gen)
    scale = max(1.0, float(sing[0]))
    if int(np.sum(sing <= 1e-10 * scale * n)) != 1:
        raise ValueError("no single equilibrium: the network has no node that every other node reaches")
    v = np.asarray(vt[-1], np.float64)
    return np.asarray(v * (float(total) / float(v.sum())), np.float64)


def advection_cycle_equilibrium(weights: Any, total: float) -> Floats:
    """Equilibrium on a directed cycle (the source's Example 1, Sec. IV.A).

    ``weights[i]`` is the positive weight of the one link that leaves node i.
    The equilibrium is alpha / weights[i] with alpha = total / sum(1 / weights):
    each node's value is inversely proportional to the weight of its outgoing
    link, and the values sum to ``total``.
    """
    w = np.asarray(weights, np.float64).ravel()
    if w.size < 2 or np.any(w <= 0):
        raise ValueError("a directed cycle needs at least two links, all with positive weight")
    alpha = float(total) / float((1.0 / w).sum())
    return np.asarray(alpha / w, np.float64)
