"""Viral load after a protease inhibitor (A. S. Perelson, A. U. Neumann,
M. Markowitz, J. M. Leonard and D. D. Ho, 'HIV-1 dynamics in vivo: virion
clearance rate, infected cell life-span, and viral generation time',
Science 271 (1996); results for PM-504).

Before treatment, dT*/dt = k V T - delta T* and dV/dt = N delta T* - c V
(Eqs. 1-2) are at quasi steady state, so N k T0 = c (note 10).  After the
drug takes effect (t = 0) with efficacy eta (note 9), with T held at T0:
dT*/dt = k T0 V_I - delta T*, dV_I/dt = (1 - eta) N delta T* - c V_I,
dV_NI/dt = eta N delta T* - c V_NI (Eqs. 3-5).  In units of the
pre-treatment values (T*/T0*, V/V0) this is a linear system with rates c
and delta only.  For eta = 1: Eq. 6 for V = V_I + V_NI and note 15
(Eq. 7) for T*.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm
from scipy.optimize import least_squares

__all__ = [
    "viral_fit_eq6",
    "viral_generation_time",
    "viral_infected_eq7",
    "viral_load_eq6",
    "viral_matrix",
    "viral_sampling_days",
    "viral_trajectory",
]

Floats = NDArray[np.float64]


def viral_matrix(c: float, delta: float, eta: float) -> Floats:
    """d/dt (y, v_I, v_NI) = A (y, v_I, v_NI), with y = T*/T0*, v = V/V0 (Eqs. 3-5, note 9)."""
    return np.array([[-delta, delta, 0.0],
                     [(1.0 - eta) * c, -c, 0.0],
                     [eta * c, 0.0, -c]])


def viral_trajectory(times: Floats, c: float, delta: float, eta: float = 1.0) -> Floats:
    """(y, v_I, v_NI) at the given times (days after the drug takes effect), from the
    steady state (1, 1, 0), by the matrix exponential."""
    a = viral_matrix(c, delta, eta)
    x0 = np.array([1.0, 1.0, 0.0])
    return np.array([expm(a * float(t)) @ x0 for t in np.asarray(times, float)])


def viral_load_eq6(t: Floats | float, c: float, delta: float, v0: float = 1.0) -> Floats:
    """Eq. 6: V(t) = V0 e^(-ct) + c V0/(c - delta) {c/(c - delta) [e^(-delta t) - e^(-ct)] - delta t e^(-ct)}."""
    t = np.asarray(t, float)
    g = c - delta
    return np.asarray(v0 * np.exp(-c * t) + c * v0 / g * (c / g * (np.exp(-delta * t) - np.exp(-c * t))
                                                           - delta * t * np.exp(-c * t)))


def viral_infected_eq7(t: Floats | float, c: float, delta: float) -> Floats:
    """Note 15, Eq. 7: T*(t)/T0* = [c e^(-delta t) - delta e^(-ct)]/(c - delta)."""
    t = np.asarray(t, float)
    return np.asarray((c * np.exp(-delta * t) - delta * np.exp(-c * t)) / (c - delta))


def viral_generation_time(c: float, delta: float) -> float:
    """tau = 1/c + 1/delta, the average viral generation time (Table 2)."""
    return 1.0 / c + 1.0 / delta


def viral_sampling_days() -> Floats:
    """The source's sampling after treatment: every 2 h to 6 h, every 6 h to day 2, daily to day 7."""
    hours = [0, 2, 4, 6, *range(12, 49, 6), *range(72, 169, 24)]
    return np.array(hours, float) / 24.0


def viral_fit_eq6(t: Floats, v: Floats, start: tuple[float, float, float] = (2.5, 0.4, 1.0)) -> tuple[float, float, float]:
    """Fit log V of Eq. 6 to log v by nonlinear least squares (Fig. 1 legend): (c, delta, V0)."""
    def resid(p: Floats) -> Floats:
        model = viral_load_eq6(t, p[0], p[1], p[2])
        return np.log(np.maximum(model, 1e-300)) - np.log(v)
    r = least_squares(resid, np.array(start), bounds=([1e-6, 1e-6, 1e-12], [np.inf, np.inf, np.inf]))
    return float(r.x[0]), float(r.x[1]), float(r.x[2])
