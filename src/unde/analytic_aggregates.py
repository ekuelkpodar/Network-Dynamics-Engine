"""Closed-form results for the growth of a collection by proportional
recurrence (PM-259; Simon 1955, 'On a class of skew distribution functions').

Equation numbers are those of the source.  ``alpha`` is the probability that
the next unit founds a new class (the source's α); f(i, k) is the number of
classes that hold exactly i of the first k units.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["yule_simon_expected_counts", "yule_simon_rho", "yule_simon_shares"]


def _check(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be at least 0 and below 1")
    return alpha


def yule_simon_rho(alpha: float) -> float:
    """The parameter ρ = 1 / (1 - α) of the limiting distribution (Eq. 2.12).

    In the tail the number of classes of size i falls as i to the power
    -(ρ + 1) (Eq. 1.5).
    """
    return 1.0 / (1.0 - _check(alpha))


def yule_simon_shares(alpha: float, i_max: int) -> NDArray[np.float64]:
    """The steady-state shares f*(i) / n_k of classes of size i = 1 ... ``i_max``.

    f*(1) / n_k = 1 / (2 - α) (Eq. 2.21) and
    f*(i) / f*(i-1) = (1 - α)(i - 1) / (1 + (1 - α) i) (Eq. 2.11); together they
    are ρ B(i, ρ + 1) with B the Beta function (Eq. 2.13).  α = 0 is the
    limiting case 1 / (i (i + 1)) (Eq. 1.6).  The values of the source's
    Table 1 are the first three entries.
    """
    alpha = _check(alpha)
    if i_max < 1:
        raise ValueError("i_max must be at least 1")
    out = np.empty(int(i_max), np.float64)
    out[0] = 1.0 / (2.0 - alpha)
    for i in range(2, int(i_max) + 1):
        out[i - 1] = out[i - 2] * (1.0 - alpha) * (i - 1) / (1.0 + (1.0 - alpha) * i)
    return out


def yule_simon_expected_counts(alpha: float, k: int, i_max: int | None = None) -> NDArray[np.float64]:
    """The expected numbers of classes of size i = 1 ... ``i_max`` after ``k`` units.

    Iterates the source's equations for the expected values, Eqs. 2.1 and 2.2
    with K(k) = (1 - α) / k (Eq. 2.7), from the first unit, which is alone in
    its class (f(1, 1) = 1).  The equations are linear in the counts, so the
    result is exact when every class is chosen with probability proportional
    to its own size (the source's assumption I').  Entry i - 1 is E f(i, k).
    ``i_max`` defaults to ``k``, the largest size possible; a smaller value
    shortens the work and leaves the entries kept exact, because a count
    depends only on the counts of smaller sizes.
    """
    alpha = _check(alpha)
    k = int(k)
    top = k if i_max is None else int(i_max)
    if k < 1 or top < 1:
        raise ValueError("k and i_max must be at least 1")
    sizes = np.arange(1, top + 1, dtype=np.float64)
    f = np.zeros(top, np.float64)  # f[i - 1] = E f(i, units)
    f[0] = 1.0
    for units in range(1, k):
        leaving = (1.0 - alpha) / units * sizes * f  # expected classes that grow out of size i
        f -= leaving
        f[1:] += leaving[:-1]
        f[0] += alpha
    return f
