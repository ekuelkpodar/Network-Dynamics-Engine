"""Results for the mean field game on a graph (PM-438).  The functions are
re-exported by :mod:`unde.analytic`.

They follow O. Guéant, 'Existence and uniqueness result for mean field games
with congestion effect on graphs' (arXiv:1110.3442v4; Appl. Math. Optim. 72
(2015) 291-303) for the cost L(i, lambda, m) = (1 + kappa m_i)/2 |lambda|^2,
running payoff f(i, m) = -c m_i and terminal payoff g(i, m) = G_i - c_T m_i
used by engine E13 (see :mod:`unde.engines.e13_graph_mfg`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = ["mfg_a_priori_bound", "mfg_deviation_value", "mfg_uniqueness_matrix"]


def mfg_a_priori_bound(prize: float, terminal_aversion: float, horizon: float,
                       aversion: float) -> float:
    """sup |u| <= sup |g| + T sup |H(i, 0, m)| + T sup |f| (proof of Theorem 1, from the
    comparison principle of Lemma 1); H(i, 0, m) = 0 for this cost, |g| <= G + c_T and
    |f| <= c on the simplex."""
    return float(prize + terminal_aversion + horizon * aversion)


def mfg_uniqueness_matrix(q: list[Any], mu: Any, kappa: float) -> Floats:
    """The matrix M of Theorem 2 at the point (q_1, ..., q_N, mu), q_i being the vector of
    differences (u_j - u_i) over the out-neighbours of node i: blocks A (N x N),
    B^i (N x d_i), C^i (d_i x N) and D^i (d_i x d_i) built from the derivatives of
    H(i, p, mu) = sum_j (p_j^+)^2 / (2 (1 + kappa mu_i)).  Theorem 2 asks for M >= 0."""
    mu = np.asarray(mu, dtype=np.float64)
    n = mu.size
    sizes = [len(qi) for qi in q]
    tot = n + sum(sizes)
    out = np.zeros((tot, tot))
    off = n
    for i, qi in enumerate(q):
        qp = np.maximum(np.asarray(qi, dtype=np.float64), 0.0)
        den = 1.0 + kappa * mu[i]
        # alpha_ii = -dH/dmu_i
        out[i, i] = kappa * float(qp @ qp) / (2 * den ** 2)
        d = len(qp)
        # beta^i_{jk} = mu_i/2 d2H/(dmu_j dq_ik): nonzero only for j = i
        b = -mu[i] / 2 * kappa * qp / den ** 2
        out[i, off:off + d] = b
        out[off:off + d, i] = b               # gamma^i is the transpose here
        # delta^i_{jk} = mu_i d2H/(dq_ij dq_ik)
        out[off:off + d, off:off + d] = np.diag(mu[i] * (qp > 0) / den)
        off += d
    return out


def mfg_deviation_value(src: Any, dst: Any, lam: Any, m: Any, t: Any, kappa: float,
                        aversion: float, terminal: Any, terminal_aversion: float) -> Floats:
    """Expected payoff J(i, 0, lambda) of one player using the jump rates ``lam`` (one row per
    time point, one column per directed edge) while the crowd follows ``m``: the backward
    equation dv_i/dt + sum_j lambda_ij (v_j - v_i) - L(i, lambda, m) + f(i, m) = 0 with
    v_i(T) = G_i - c_T m_i(T), on the same explicit time grid as the engine."""
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    lam = np.asarray(lam, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    n = m.shape[1]
    v = np.asarray(terminal, dtype=np.float64) - terminal_aversion * m[-1]
    for s in range(t.size - 1, 0, -1):
        dt = t[s] - t[s - 1]
        le = lam[s]
        gain = np.bincount(src, le * (v[dst] - v[src]), minlength=n)
        cost = (1 + kappa * m[s]) / 2 * np.bincount(src, le * le, minlength=n)
        v = v + dt * (gain - cost - aversion * m[s])
    return np.asarray(v, dtype=np.float64)
