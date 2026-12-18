"""Communicative and cultural memory (C. Candia, C. Jara-Figueroa,
C. Rodriguez-Sickert, A.-L. Barabasi and C. A. Hidalgo, 'The universal
decay of collective memory and attention', Nature Human Behaviour 3 (2019);
results for PM-359).

Eqs. 2-3: du/dt = -(p + r) u, dv/dt = -q v + r u, with u(0) = N, v(0) = 0.
Eqs. 4-6: u = N e^(-(p+r)t), v = N r/(p + r - q) (e^(-qt) - e^(-(p+r)t)),
S = u + v = N/(p + r - q) [(p - q) e^(-(p+r)t) + r e^(-qt)].
Eq. 7 (Eq. 23 with delta = 1): t_c = log[(p + r)(p - q)/(r q)]/(p + r - q),
an approximation (Methods, Eq. 20) to the time when the decay rate of S
equals (1 + delta) q.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

__all__ = [
    "memory_attention",
    "memory_communicative",
    "memory_critical_time",
    "memory_cultural",
    "memory_decay_rate",
    "memory_exact_critical_time",
]

Floats = NDArray[np.float64]


def memory_communicative(t: Floats | float, p: float, q: float, r: float, n: float = 1.0) -> Floats:
    """Eq. 4: u(t) = N e^(-(p+r)t)."""
    return np.asarray(n * np.exp(-(p + r) * np.asarray(t, float)))


def memory_cultural(t: Floats | float, p: float, q: float, r: float, n: float = 1.0) -> Floats:
    """Eq. 5: v(t) = N r/(p + r - q) (e^(-qt) - e^(-(p+r)t))."""
    t = np.asarray(t, float)
    return np.asarray(n * r / (p + r - q) * (np.exp(-q * t) - np.exp(-(p + r) * t)))


def memory_attention(t: Floats | float, p: float, q: float, r: float, n: float = 1.0) -> Floats:
    """Eq. 6: S(t) = N/(p + r - q) [(p - q) e^(-(p+r)t) + r e^(-qt)]."""
    t = np.asarray(t, float)
    return np.asarray(n / (p + r - q) * ((p - q) * np.exp(-(p + r) * t) + r * np.exp(-q * t)))


def memory_decay_rate(t: Floats | float, p: float, q: float, r: float) -> Floats:
    """-d log S/dt."""
    t = np.asarray(t, float)
    a, b = (p - q) * np.exp(-(p + r) * t), r * np.exp(-q * t)
    return np.asarray(((p + r) * a + q * b) / (a + b))


def memory_critical_time(p: float, q: float, r: float, delta: float = 1.0) -> float:
    """Eq. 23: t_c(delta) = [log((p + r)(p - q)/(r q)) - log delta]/(p + r - q); Eq. 7 is delta = 1."""
    return float((np.log((p + r) * (p - q) / (r * q)) - np.log(delta)) / (p + r - q))


def memory_exact_critical_time(p: float, q: float, r: float, delta: float = 1.0) -> float:
    """The time at which -d log S/dt equals (1 + delta) q exactly (Eq. 17), by root finding."""
    target = (1.0 + delta) * q
    hi = 1.0
    while memory_decay_rate(hi, p, q, r) > target:
        hi *= 2.0
    return float(brentq(lambda t: float(memory_decay_rate(t, p, q, r)) - target, 0.0, hi, xtol=1e-12))
