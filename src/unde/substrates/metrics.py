"""Structural quantities that matter for propagation."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from .static import StaticGraph


def degree_moments(g: StaticGraph) -> tuple[float, float]:
    """Mean degree and mean squared degree (out-degree for directed graphs)."""
    k = g.out_degree.astype(np.float64)
    return float(k.mean()), float((k**2).mean())


def degree_distribution(g: StaticGraph) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Degrees present and the fraction of nodes with each."""
    k, counts = np.unique(g.out_degree, return_counts=True)
    return k.astype(np.int64), counts / g.n_nodes


def components(g: StaticGraph) -> NDArray[np.int64]:
    """Sizes of (weakly) connected components, largest first."""
    _, labels = csgraph.connected_components(g.to_scipy(), directed=True, connection="weak")
    return np.sort(np.bincount(labels))[::-1].astype(np.int64)


def is_connected(g: StaticGraph) -> bool:
    return bool(components(g)[0] == g.n_nodes)


def spectral_radius(g: StaticGraph) -> float:
    """Largest eigenvalue (in modulus) of the adjacency matrix."""
    a = g.to_scipy()
    n = g.n_nodes
    if n <= 3 or a.nnz == 0:
        return float(np.max(np.abs(np.linalg.eigvals(a.toarray())))) if n else 0.0
    v0 = np.ones(n) / np.sqrt(n)
    if not g.directed:
        vals = spla.eigsh(a, k=1, which="LA", v0=v0, return_eigenvectors=False)
    else:
        vals = spla.eigs(a, k=1, which="LM", v0=v0, return_eigenvectors=False)
    return float(np.max(np.abs(vals)))


def laplacian(g: StaticGraph) -> sp.csr_array:
    """Combinatorial Laplacian L = D - A, with D the diagonal of out-strengths."""
    a = g.to_scipy()
    return sp.csr_array(sp.diags_array(g.out_strength) - a)


def transition_matrix(g: StaticGraph) -> sp.csr_array:
    """Random-walk transition matrix T = D^-1 A (row-stochastic).

    Raises if any node has no out-edges, because the walk is undefined there.
    """
    s = g.out_strength
    if np.any(s == 0):
        raise ValueError("random walk undefined: some nodes have no out-edges")
    return sp.csr_array(sp.diags_array(1.0 / s) @ g.to_scipy())


def summary(g: StaticGraph) -> dict[str, Any]:
    """Size, degree moments, components and spectral radius in one dictionary."""
    k1, k2 = degree_moments(g)
    comp = components(g)
    return {
        "n_nodes": g.n_nodes,
        "n_edges": g.n_edges,
        "directed": g.directed,
        "weighted": g.weights is not None,
        "mean_degree": k1,
        "mean_squared_degree": k2,
        "max_degree": int(g.out_degree.max()) if g.n_nodes else 0,
        "n_components": int(comp.size),
        "largest_component": int(comp[0]) if comp.size else 0,
        "spectral_radius": spectral_radius(g),
    }
