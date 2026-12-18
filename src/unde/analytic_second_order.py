"""Second-order consensus (W. Ren and E. Atkins, 'Distributed multi-vehicle
coordinated control via local information exchange', Int. J. Robust
Nonlinear Control 17 (2007); results for PM-431).

Vehicle i has position x_i and velocity z_i, x_i' = z_i.  Protocol (4):
u_i = -sum_j a_ij [(x_i - x_j) + gamma (z_i - z_j)], with a_ij > 0 when i
receives information from j.  In matrix form [x; z]' = G [x; z] with
G = [[0, I], [L, gamma L]] (Eq. 5), where L = -(D - A) has non-positive
diagonal.  Protocol (12) adds -alpha z_i: S = [[0, I], [L, -alpha I + gamma L]].
"""

from __future__ import annotations

import cmath
import math

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ra_eigenvalues",
    "ra_gamma_bound",
    "ra_left_vector",
    "ra_limit",
    "ra_matrix_g",
    "ra_matrix_l",
    "ra_reaches_consensus",
]

Floats = NDArray[np.float64]


def ra_matrix_l(a: Floats) -> Floats:
    """L of the paper: l_ij = a_ij off the diagonal, l_ii = -sum_j a_ij."""
    out: Floats = a - np.diag(a.sum(axis=1))
    return out


def ra_matrix_g(l_mat: Floats, gamma: float, alpha: float = 0.0) -> Floats:
    """G of Eq. (5) (alpha = 0) or S of Eq. (13) (alpha > 0)."""
    n = l_mat.shape[0]
    out: Floats = np.block([[np.zeros((n, n)), np.eye(n)], [l_mat, gamma * l_mat - alpha * np.eye(n)]])
    return out


def ra_eigenvalues(mu: complex, gamma: float) -> tuple[complex, complex]:
    """Eq. (8): the two eigenvalues of G for an eigenvalue mu of L,
    (gamma mu +- sqrt(gamma^2 mu^2 + 4 mu)) / 2."""
    root = cmath.sqrt(gamma * gamma * mu * mu + 4 * mu)
    return (gamma * mu + root) / 2, (gamma * mu - root) / 2


def ra_gamma_bound(l_mat: Floats) -> float:
    """Right-hand side of Eq. (11): above it protocol (4) reaches consensus on
    a graph with a spanning tree (Theorem 4.2); 0 when L has only real
    eigenvalues (Lemma 4.2)."""
    best = 0.0
    for mu in np.linalg.eigvals(l_mat):
        if abs(mu) < 1e-9 or abs(mu.imag) < 1e-12:
            continue
        angle = math.pi / 2 - math.atan(-mu.real / abs(mu.imag))
        best = max(best, math.sqrt(2.0 / (abs(mu) * math.cos(angle))))
    return best


def ra_left_vector(l_mat: Floats) -> Floats:
    """The non-negative left eigenvector p of L for eigenvalue 0 with
    p^T 1 = 1 (graphs with a spanning tree)."""
    vals, vecs = np.linalg.eig(l_mat.T)
    k = int(np.argmin(np.abs(vals)))
    p = np.real(vecs[:, k])
    out: Floats = p / p.sum()
    return out


def ra_reaches_consensus(l_mat: Floats, gamma: float, alpha: float = 0.0) -> bool:
    """Lemma 4.1 (alpha = 0: exactly two zero eigenvalues of G, the rest with
    negative real parts) or Lemma 4.6 (alpha > 0: one zero eigenvalue of S)."""
    vals = np.linalg.eigvals(ra_matrix_g(l_mat, gamma, alpha))
    zero = np.abs(vals) < 1e-7
    return int(zero.sum()) == (1 if alpha > 0 else 2) and bool(np.all(vals[~zero].real < -1e-9))


def ra_limit(l_mat: Floats, x0: Floats, z0: Floats, t: float, alpha: float = 0.0) -> tuple[Floats, Floats]:
    """Consensus values: x -> 1 p^T x(0) + t 1 p^T z(0), z -> 1 p^T z(0)
    (Lemma 4.1), or x -> 1 p^T x(0) + (1 / alpha) 1 p^T z(0), z -> 0
    (Lemma 4.6)."""
    p = ra_left_vector(l_mat)
    n = len(x0)
    if alpha > 0:
        return np.full(n, p @ x0 + (p @ z0) / alpha), np.zeros(n)
    return np.full(n, p @ x0 + t * (p @ z0)), np.full(n, p @ z0)
