"""Hubs and authorities (J. M. Kleinberg, 'Authoritative sources in a
hyperlinked environment', J. ACM 46 (1999); results for PM-526).

A is the adjacency matrix of the link graph (A[i, j] = 1 for a link from i to
j).  The I operation sets x <- A^T y (authority weights), the O operation
y <- A x (hub weights); both are normalised to unit length (Sec. 3).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["hits_eigenvectors", "hits_iterate", "hits_principal"]

Floats = NDArray[np.float64]


def hits_iterate(a: Floats, k: int) -> tuple[Floats, Floats]:
    """The Iterate(G, k) procedure: k rounds from x0 = y0 = (1, ..., 1); in
    each the I operation uses the old hub weights and the O operation the new
    authority weights, then both are normalised."""
    n = a.shape[0]
    x = np.ones(n)
    y = np.ones(n)
    for _ in range(k):
        x = a.T @ y
        y = a @ x
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        x = x / nx if nx > 0 else x
        y = y / ny if ny > 0 else y
    return x, y


def hits_eigenvectors(a: Floats, m: int = 2) -> tuple[Floats, Floats, Floats]:
    """The m eigenvalues of A^T A of largest absolute value (in decreasing
    order) with their authority eigenvectors (columns) and the matching hub
    vectors A w / |A w| (Sec. 5, non-principal eigenvectors).  Signs are fixed
    so that the largest-magnitude entry of each vector is positive."""
    vals, vecs = np.linalg.eigh(a.T @ a)
    order = np.argsort(-np.abs(vals))[:m]
    vals, vecs = vals[order], vecs[:, order]
    hubs = a @ vecs
    for j in range(vecs.shape[1]):
        i = int(np.argmax(np.abs(vecs[:, j])))
        if vecs[i, j] < 0:
            vecs[:, j] *= -1
        nh = np.linalg.norm(hubs[:, j])
        hubs[:, j] = hubs[:, j] / nh if nh > 0 else hubs[:, j]
        i = int(np.argmax(np.abs(hubs[:, j])))
        if hubs[i, j] < 0:
            hubs[:, j] *= -1
    return vals, vecs, hubs


def hits_principal(a: Floats) -> tuple[Floats, Floats]:
    """Theorem 3.2: the limits x* and y* are the principal eigenvectors of
    A^T A and A A^T (non-negative, unit length)."""
    _, auth, hub = hits_eigenvectors(a, 1)
    return np.abs(auth[:, 0]), np.abs(hub[:, 0])
