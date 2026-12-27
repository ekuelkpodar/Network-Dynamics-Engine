"""Results for entanglement percolation in quantum networks (PM-435).

A. Acin, J. I. Cirac and M. Lewenstein, 'Entanglement percolation in
quantum networks', Nature Physics 3 (2007) 256, preprint
quant-ph/0612167v1.  Schmidt coefficients are the squared amplitudes,
|phi> = sum_i sqrt(lambda_i) |ii>, lambda_1 >= lambda_2.
"""

from __future__ import annotations

import math

__all__ = [
    "chain_concurrence",
    "honeycomb_bond_threshold",
    "one_repeater_concurrence",
    "singlet_conversion_probability",
    "square_diagonal_classical",
    "square_diagonal_repeater",
    "swapping_window",
    "triangular_bond_threshold",
]


def singlet_conversion_probability(lambda_1: float, copies: int = 1) -> float:
    """p_ok = min(1, 2 (1 - lambda_1^copies)): the chance of turning ``copies`` copies of a
    two-qubit pure state into a singlet (the largest Schmidt coefficient of the copies is
    lambda_1^copies)."""
    if not 0.5 <= lambda_1 <= 1.0:
        raise ValueError("the largest Schmidt coefficient of a qubit pair lies in [1/2, 1]")
    return min(1.0, 2.0 * (1.0 - lambda_1**copies))


def triangular_bond_threshold() -> float:
    """Table I: 2 sin(pi/18), about 0.3473."""
    return 2.0 * math.sin(math.pi / 18.0)


def honeycomb_bond_threshold() -> float:
    """Table I: 1 - 2 sin(pi/18), about 0.6527."""
    return 1.0 - 2.0 * math.sin(math.pi / 18.0)


def swapping_window() -> tuple[float, float]:
    """The lambda_1 range where classical percolation of the doubled honeycomb fails but
    the swapping strategy percolates: from Eq. 2, lambda_1 = sqrt(1/2 + sin(pi/18)), to
    2 (1 - lambda_1) = 2 sin(pi/18) (Eq. 3)."""
    s = math.sin(math.pi / 18.0)
    return math.sqrt(0.5 + s), 1.0 - s


def square_diagonal_classical(p: float) -> float:
    """The 2 x 2 square, opposite corners, classical percolation: 1 - (1 - p^2)^2."""
    return 1.0 - (1.0 - p * p) ** 2


def square_diagonal_repeater(p: float) -> float:
    """The same corners joined through the optimal one-repeater measurement on each of
    the two paths: 1 - (1 - p)^2."""
    return 1.0 - (1.0 - p) ** 2


def one_repeater_concurrence(det_first: float, p_ok: float) -> float:
    """Eq. 9: C_1 = 2 |det(phi_1)| sqrt(p_ok (2 - p_ok))."""
    return 2.0 * abs(det_first) * math.sqrt(p_ok * (2.0 - p_ok))


def chain_concurrence(lambda_1: float, repeaters: int) -> float:
    """Eq. 11 for a chain of identical qubit links: 2 |det(phi_1)| times
    prod_{j=2}^{N+1} sqrt(p_ok (2 - p_ok)), with 2 |det(phi)| = 2 sqrt(lambda_1 lambda_2)."""
    p = singlet_conversion_probability(lambda_1)
    first = 2.0 * math.sqrt(lambda_1 * (1.0 - lambda_1))
    return first * math.sqrt(p * (2.0 - p)) ** repeaters
