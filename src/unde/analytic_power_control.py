"""Distributed autonomous power control (G. J. Foschini and Z. Miljanic, 'A
simple distributed autonomous power control algorithm and its convergence',
IEEE Trans. Veh. Technol. 42 (1993); results for PM-558).

A[i, j] is the gain from the base of link j to the user of link i; nu the
receiver noise; rho the required signal-to-interference ratio.  With
B[i, j] = 1 for i = j and -rho a_ij / a_ii otherwise and eta_i = rho nu /
a_ii, the target powers solve B p* = eta (Eq. 6), and the iteration (13a)
P(k + 1) = (1 - beta) P(k) + beta (rho / rho_i(k)) P(k) is
P(k + 1) = C P(k) + beta eta with C = I - beta B (Eq. 13).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["fm_matrices", "fm_rate", "fm_sir", "fm_step", "fm_target", "fm_two_user_eigenvalues"]

Floats = NDArray[np.float64]


def fm_matrices(a: Floats, rho: float, nu: float) -> tuple[Floats, Floats, Floats]:
    """(B, eta, R0) of Sec. III; R0 = I - B holds rho a_ij / a_ii off the
    diagonal and zeros on it."""
    d = np.diag(a)
    r0 = rho * a / d[:, None]
    np.fill_diagonal(r0, 0.0)
    return np.eye(a.shape[0]) - r0, rho * nu / d, r0


def fm_target(a: Floats, rho: float, nu: float) -> Floats | None:
    """p* = B^-1 eta if the 'genie' has a solution (all powers positive,
    which holds exactly when the spectral radius of R0 is below one), else
    ``None``."""
    b, eta, r0 = fm_matrices(a, rho, nu)
    if float(np.max(np.abs(np.linalg.eigvals(r0)))) >= 1.0:
        return None
    p = np.linalg.solve(b, eta)
    return p if bool(np.all(p > 0)) else None


def fm_sir(a: Floats, p: Floats, nu: float) -> Floats:
    """Signal-to-interference ratio rho_i = a_ii p_i / (sum_{j != i} a_ij p_j + nu)."""
    total = a @ p
    sig = np.diag(a) * p
    out: Floats = sig / (total - sig + nu)
    return out


def fm_step(a: Floats, p: Floats, rho: float, nu: float, beta: float) -> Floats:
    """One step of Eq. (13a), from local measurements only: each user's new
    power is (1 - beta) P_i + beta (rho / rho_i) P_i, that is (1 - beta) P_i
    + beta rho I_i / a_ii with I_i its interference plus noise."""
    total = a @ p
    d = np.diag(a)
    interference = total - d * p + nu
    out: Floats = (1.0 - beta) * p + beta * rho * interference / d
    return out


def fm_rate(a: Floats, rho: float, nu: float, beta: float) -> float:
    """Largest modulus of the eigenvalues of C = I - beta B: the factor by
    which the error shrinks per step in the long run (Eq. 14)."""
    b, _, _ = fm_matrices(a, rho, nu)
    return float(np.max(np.abs(np.linalg.eigvals(np.eye(a.shape[0]) - beta * b))))


def fm_two_user_eigenvalues(alpha: float, rho: float, beta: float) -> tuple[float, float]:
    """Sec. III.B, two isolated users: lambda_+- = (1 - beta) +- beta alpha
    rho, with alpha = (a12 a21 / (a11 a22))^(1/2)."""
    return (1 - beta) + beta * alpha * rho, (1 - beta) - beta * alpha * rho
