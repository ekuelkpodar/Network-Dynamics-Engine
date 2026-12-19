"""Closed forms for the kinetic-proofreading scheme of J. J. Hopfield,
"Kinetic proofreading: a new mechanism for reducing errors in
biosynthetic processes requiring high specificity", Proc. Nat. Acad.
Sci. USA 71 (1974) 4135-4139.

Equation numbers are the paper's.  The substrates are the correct one,
C, and the wrong one, D; the discrimination the binding energy alone
affords is ``f0 = k_C / k_D``.
"""

from __future__ import annotations

import numpy as np


def michaelis_error(product_rate: float, off_correct: float, off_wrong: float) -> float:
    """Eq. 3: the error fraction of the one-intermediate scheme,
    f = (W + k_C) / (W + k_D)."""
    return float((product_rate + off_correct) / (product_rate + off_wrong))


def two_stage_error(product_rate: float, off_correct: float, off_wrong: float,
                    back: float, forward: float, star_off_correct: float,
                    star_off_wrong: float, star_on_correct: float, star_on_wrong: float,
                    on_correct: float, on_wrong: float) -> float:
    """Eq. 5: the error fraction of the two-intermediate scheme.

    With N_X = l'_X (k_X + m') + m' k'_X and
    M_X = (k_X + m')(W + l_X) + k_X m, the error fraction is
    f = N_D M_C / (M_D N_C).
    """

    def enter(star_on: float, off: float, on: float) -> float:
        return star_on * (off + forward) + forward * on

    def leave(off: float, star_off: float) -> float:
        return (off + forward) * (product_rate + star_off) + off * back

    numerator = enter(star_on_wrong, off_wrong, on_wrong) * leave(off_correct, star_off_correct)
    denominator = leave(off_wrong, star_off_wrong) * enter(star_on_correct, off_correct,
                                                           on_correct)
    return float(numerator / denominator)


def equilibrium_ratio(off: float, star_off: float, star_on: float, on: float) -> float:
    """Eq. 6: (m'/m) at equilibrium, l'_X k_X / (l_X k'_X).

    The same value follows from either substrate, which is what ties the
    two intermediates together when the step is not driven.
    """
    return float(star_on * off / (star_off * on))


def driving_needed(f0: float, equilibrium: float) -> float:
    """Eq. 10: the smallest m'/m that reaches an error fraction near
    f0^2, the equilibrium ratio raised by a factor 1 / f0."""
    if not 0 < f0 < 1:
        raise ValueError("f0 is the discrimination of one reading, between 0 and 1")
    return float(equilibrium / f0)


def stacked_limit(f0: float, stages: int) -> float:
    """The discrimination f0^(n+1) of n driven stages stacked in series."""
    if stages < 1:
        raise ValueError("there is at least one driven stage")
    return float(f0 ** (stages + 1))


def intermediate_steady_state(product_rate: float, off: float, back: float, forward: float,
                              star_off: float, star_on: float, on: float,
                              substrate: float = 1.0, enzyme: float = 1.0) -> tuple[float, float]:
    """The steady state of scheme [8] for one substrate: the amounts of
    the Michaelis complex Xc and of the driven intermediate Xc*."""
    matrix = np.array([[-(off + forward), back],
                       [forward, -(back + star_off + product_rate)]], dtype=np.float64)
    right = np.array([-on * substrate * enzyme, -star_on * substrate * enzyme],
                     dtype=np.float64)
    solution = np.linalg.solve(matrix, right)
    return float(solution[0]), float(solution[1])
