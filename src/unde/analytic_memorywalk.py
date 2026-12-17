"""Exact results for two walks with memory: the node2vec walk (PM-389) and
the elephant random walk (PM-390).  Re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from .substrates.static import StaticGraph

Floats = NDArray[np.float64]

__all__ = ["elephant_distribution", "elephant_mean", "elephant_second_moment", "elephant_second_moment_eq15",
           "node2vec_stationary", "node2vec_transition"]


# ------------------------------------------------------------ node2vec
def node2vec_transition(graph: StaticGraph, p: float, q: float) -> tuple[NDArray[np.int64], Floats]:
    """The node2vec walk as a first-order chain on arcs (t, v), 'having come
    from t, now on v' (Grover and Leskovec 2016, Sec. 3.2.2).  Returns the
    arcs (an array of pairs) and the transition matrix between them: from
    (t, v) to (v, x) with probability alpha_pq(t, x) w_vx / Z.  Exact, for an
    undirected graph with positive weights and no node without links."""
    n = graph.n_nodes
    indptr, indices = graph.indptr, graph.indices
    w = np.ones(indices.size) if graph.weights is None else np.asarray(graph.weights, float)
    nbrs = [set(indices[indptr[u]:indptr[u + 1]].tolist()) for u in range(n)]
    arcs = np.array([(u, int(indices[j])) for u in range(n) for j in range(indptr[u], indptr[u + 1])],
                    np.int64).reshape(-1, 2)
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(arcs)}
    m = np.zeros((len(arcs), len(arcs)))
    for i, (t, v) in enumerate(arcs):
        row = []
        for j in range(indptr[v], indptr[v + 1]):
            x = int(indices[j])
            a = 1.0 / p if x == t else (1.0 if x in nbrs[t] else 1.0 / q)
            row.append((index[(int(v), x)], a * w[j]))
        z = sum(val for _, val in row)
        for k, val in row:
            m[i, k] += val / z
    return arcs, m


def node2vec_stationary(graph: StaticGraph, p: float, q: float) -> Floats:
    """Long-run share of time the node2vec walk spends on each node: the
    stationary law of the arc chain of :func:`node2vec_transition`, summed
    over the arcs that end at each node.  Exact for a connected undirected
    graph on which that chain is irreducible (then it does not depend on the
    start).  With p = q = 1 it is the simple walk's degree / 2E."""
    arcs, m = node2vec_transition(graph, p, q)
    vals, vecs = np.linalg.eig(m.T)
    k = int(np.argmin(np.abs(vals - 1.0)))
    pi = np.real(vecs[:, k])
    pi = pi / pi.sum()
    out = np.zeros(graph.n_nodes)
    np.add.at(out, arcs[:, 1], pi)
    return out


# ------------------------------------------------------- elephant walk
def elephant_mean(t: int, p: float, q: float) -> float:
    """<x_t>, the mean displacement after t >= 1 steps: <x_1> = 2q - 1 and
    <x_{t+1}> = (1 + alpha/t) <x_t> with alpha = 2p - 1 (Schuetz and Trimper
    2004, Eq. 10, 11).  Exact."""
    alpha, x = 2.0 * p - 1.0, 2.0 * q - 1.0
    for s in range(1, int(t)):
        x *= 1.0 + alpha / s
    return x


def elephant_second_moment(t: int, p: float) -> float:
    """<x_t^2> after t >= 1 steps: <x_1^2> = 1 and <x_{t+1}^2> = 1 + (1 +
    2 alpha / t) <x_t^2> (Eq. 14), which does not depend on q.  Exact; for
    2 alpha != 1 it equals Eq. (15)."""
    alpha, m = 2.0 * p - 1.0, 1.0
    for s in range(1, int(t)):
        m = 1.0 + (1.0 + 2.0 * alpha / s) * m
    return m


def elephant_second_moment_eq15(t: int, p: float) -> float:
    """Eq. (15): t / (2 alpha - 1) [Gamma(t + 2 alpha) / (Gamma(t + 1)
    Gamma(2 alpha)) - 1], for 2 alpha not 1 and t + 2 alpha > 0."""
    a2 = 2.0 * (2.0 * p - 1.0)
    lg = math.lgamma(t + a2) - math.lgamma(t + 1) - math.lgamma(a2) if a2 > 0 else None
    if lg is not None:
        return t / (a2 - 1.0) * (math.exp(lg) - 1.0)
    return t / (a2 - 1.0) * (math.gamma(t + a2) / (math.gamma(t + 1) * math.gamma(a2)) - 1.0)


def elephant_distribution(t: int, p: float, q: float) -> dict[int, float]:
    """P(x_t = x) for t >= 1, from the hopping form of Eq. (18): after the
    first step (right with probability q), a walker displaced by x at time s
    steps right with probability (1 + alpha x / s) / 2.  Exact."""
    alpha = 2.0 * p - 1.0
    dist = {1: q, -1: 1.0 - q}
    for s in range(1, int(t)):
        nxt: dict[int, float] = {}
        for x, pr in dist.items():
            up = 0.5 * (1.0 + alpha * x / s)
            nxt[x + 1] = nxt.get(x + 1, 0.0) + pr * up
            nxt[x - 1] = nxt.get(x - 1, 0.0) + pr * (1.0 - up)
        dist = {x: v for x, v in nxt.items() if v > 0.0}
    return dist
