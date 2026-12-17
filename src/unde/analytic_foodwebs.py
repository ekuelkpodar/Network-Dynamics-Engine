"""Closed forms for the random community of May (1972, PM-161).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

__all__ = ["may_complexity", "may_critical_strength", "may_equivalent_strength"]


def _count(n: float, connectance: float) -> float:
    if not n >= 1:
        raise ValueError("the number of species must be at least 1")
    if not 0.0 < connectance <= 1.0:
        raise ValueError("the connectance must be above 0 and at most 1")
    return float(n) * float(connectance)


def may_critical_strength(n: float, connectance: float = 1.0) -> float:
    """The interaction strength at which a large random community changes from
    almost certainly stable to almost certainly unstable (May 1972, Eqs. 5 and
    6; Eqs. 3 and 4 for connectance 1):

        alpha_c = (n C)^(-1/2)

    ``n`` is the number of species, ``connectance`` the probability C that an
    element of the interaction matrix is not zero, and alpha the root mean
    square of the elements that are not zero.  The result holds for large n;
    for a finite community the change is spread over a range of alpha.
    """
    return 1.0 / math.sqrt(_count(n, connectance))


def may_complexity(strength: float, n: float, connectance: float = 1.0) -> float:
    """alpha (n C)^(1/2): below 1 a large random community is almost certainly
    stable, above 1 almost certainly unstable (May 1972, Eqs. 5 and 6)."""
    if strength < 0:
        raise ValueError("the strength must not be negative")
    return float(strength) * math.sqrt(_count(n, connectance))


def may_equivalent_strength(strength: float, connectance: float, other_connectance: float) -> float:
    """The interaction strength alpha_2 with which a community of connectance
    C_2 has the same stability character as one of strength alpha_1 and
    connectance C_1 and the same number of species (May 1972, Eq. 7):

        alpha_1^2 C_1 = alpha_2^2 C_2
    """
    if strength < 0:
        raise ValueError("the strength must not be negative")
    _count(1, connectance)
    _count(1, other_connectance)
    return float(strength) * math.sqrt(connectance / other_connectance)
