"""Quantum stochastic walks (J. D. Whitfield, C. A. Rodriguez-Rosario and A.
Aspuru-Guzik, 'Quantum stochastic walks: a generalization of classical random
walks and quantum walks', Phys. Rev. A 81 (2010); arXiv 0905.2942; results
for PM-436).

M is the graph's generator: M_ba = -gamma for linked a, b, M_aa = d_a gamma.
The walk evolves a density matrix by L_omega[rho] = -(1 - omega) i [H, rho] +
omega sum_k (L_k rho L_k^+ - (L_k^+ L_k rho + rho L_k^+ L_k) / 2), H = M.
The classical choice uses one L_(k, k') = M_kk' |k><k'| per non-zero entry
of M; the 'single' choice uses one operator L = sum M_kk' |k><k'| = M.
"""

from __future__ import annotations

import numpy as np
import scipy.special as sps
from numpy.typing import NDArray

__all__ = ["qsw_evolve", "qsw_generator", "qsw_line_classical", "qsw_line_quantum", "qsw_rhs"]

Floats = NDArray[np.float64]
Complexes = NDArray[np.complex128]


def qsw_generator(adj: Floats, gamma: float) -> Floats:
    """M of the source: -gamma on links, d_a gamma on the diagonal."""
    out: Floats = gamma * (np.diag(adj.sum(axis=1)) - adj)
    return out


def qsw_rhs(rho: Complexes, m: Floats, omega: float, jumps: str) -> Complexes:
    """L_omega[rho] for ``jumps`` 'classical' (the L_(k, k')) or 'single' (L = M)."""
    out: Complexes = -(1.0 - omega) * 1j * (m @ rho - rho @ m)
    if omega == 0.0:
        return out
    if jumps == "single":
        mm = m @ m  # M is real symmetric: L^+ L = M^2
        out = out + omega * (m @ rho @ m - 0.5 * (mm @ rho + rho @ mm))
        return out
    # classical: L = c |k><k'| gives c^2 (rho_k'k' |k><k| - (|k'><k'| rho + rho |k'><k'|) / 2)
    c2 = m * m  # c2[k, k'] = M_kk'^2
    pop = np.real(np.diag(rho))
    gain = np.diag((c2 @ pop).astype(np.complex128))
    loss = c2.sum(axis=0)  # sum over k of M_kk'^2, for each k'
    out = out + omega * (gain - 0.5 * (loss[:, None] + loss[None, :]) * rho)
    return out


def qsw_evolve(rho: Complexes, m: Floats, omega: float, jumps: str, t: float, h: float) -> Complexes:
    """Classical fourth-order Runge-Kutta over time t in steps of at most h."""
    n_sub = max(1, int(np.ceil(t / h)))
    dt = t / n_sub
    for _ in range(n_sub):
        k1 = qsw_rhs(rho, m, omega, jumps)
        k2 = qsw_rhs(rho + 0.5 * dt * k1, m, omega, jumps)
        k3 = qsw_rhs(rho + 0.5 * dt * k2, m, omega, jumps)
        k4 = qsw_rhs(rho + dt * k3, m, omega, jumps)
        rho = rho + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


def qsw_line_quantum(j: NDArray[np.int64], gamma: float, t: float) -> Floats:
    """Quantum walk on the infinite line from vertex 0: p_j = J_j(2 gamma t)^2."""
    out: Floats = np.asarray(sps.jv(j, 2 * gamma * t), np.float64) ** 2
    return out


def qsw_line_classical(j: NDArray[np.int64], gamma: float, t: float) -> Floats:
    """Classical walk of the L_(k, k') choice on the infinite line: each link
    is crossed at rate gamma^2 each way, so p_j = e^(-2 r t) I_j(2 r t), r =
    gamma^2."""
    r = gamma * gamma
    out: Floats = np.asarray(sps.ive(j, 2 * r * t), np.float64)
    return out
