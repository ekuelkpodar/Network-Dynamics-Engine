"""Results for the growing tree model of discussion threads (PM-388; Gomez,
Kappen, Litvak and Kaltenbrunner, World Wide Web 16 (2013) 645)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

__all__ = ["fit_thread_model", "thread_negative_log_likelihood", "thread_normaliser"]


def thread_normaliser(t: int, alpha: float, beta: float, tau: float) -> float:
    """Eq. 5: Z_t = 2 alpha (t - 1) + beta + tau (tau^t - 1)/(tau - 1)."""
    geo = float(t) if tau == 1.0 else tau * (tau ** t - 1) / (tau - 1)
    return 2 * alpha * (t - 1) + beta + geo


def _terms(parents: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each observed reply t >= 2: the chosen node's degree, whether it is the root, the
    age t - k + 1 and t."""
    deg_list, root, age, ts = [], [], [], []
    for pi in parents:
        pi = np.asarray(pi, dtype=np.int64)
        deg = np.zeros(pi.size + 2)
        if pi.size:
            deg[1] = deg[2] = 1.0
        for t in range(2, pi.size + 1):
            k = int(pi[t - 1])
            deg_list.append(deg[k])
            root.append(k == 1)
            age.append(t - k + 1)
            ts.append(t)
            deg[k] += 1.0
            deg[t + 1] = 1.0
    return (np.asarray(deg_list), np.asarray(root, float), np.asarray(age, float),
            np.asarray(ts, float))


def thread_negative_log_likelihood(theta: Any, parents: Any) -> float:
    """Eq. 8 for the full model, theta = (alpha, log beta, tau): minus the sum over replies of
    log phi(pi_t) - log Z_t (the source prints phi rather than log phi)."""
    d, r, a, t = _terms(parents)
    alpha, beta, tau = float(theta[0]), float(np.exp(theta[1])), float(theta[2])
    phi = np.maximum(alpha * d + beta * r + tau ** a, 1e-300)
    geo = t if tau == 1.0 else tau * (tau ** t - 1) / (tau - 1)
    z = 2 * alpha * (t - 1) + beta + geo
    return float(-(np.log(phi) - np.log(z)).sum())


def fit_thread_model(parents: Any, start: tuple[float, float, float] = (0.1, 0.0, 0.8)
                     ) -> tuple[float, float, float]:
    """Maximum-likelihood (alpha, log beta, tau) of the full model."""
    d, r, a, t = _terms(parents)

    def nll(x: np.ndarray) -> float:
        alpha, beta, tau = x[0], np.exp(x[1]), x[2]
        phi = np.maximum(alpha * d + beta * r + tau ** a, 1e-300)
        geo = t if tau == 1.0 else tau * (tau ** t - 1) / (tau - 1)
        z = 2 * alpha * (t - 1) + beta + geo
        return float(-(np.log(phi) - np.log(z)).sum())

    res = minimize(nll, np.asarray(start, float), method="L-BFGS-B",
                   bounds=[(0.0, 10.0), (-8.0, 8.0), (1e-6, 1.0 - 1e-9)])
    return float(res.x[0]), float(res.x[1]), float(res.x[2])
