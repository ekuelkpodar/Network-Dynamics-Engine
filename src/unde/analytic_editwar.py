"""Exact results for the collaborative edit-conflict model (PM-315).  The
functions are re-exported by :mod:`unde.analytic`.

Each function states the assumption under which its result holds.
"""

from __future__ import annotations

import math

__all__ = ["medium_moves_to_tolerance", "medium_oscillation_limit", "medium_regime3_boundary"]


def medium_oscillation_limit(mu_a: float) -> float:
    """The tolerance of the medium at and above which it cannot oscillate:
    1/(2 - mu_A) (Török et al. 2013, text above Fig. 2).

    Holds for agents at the two ends of the opinion range, 0 and 1.  The
    medium at A just above the tolerance eps_A does not tolerate an agent at 0
    and jumps to (1 - mu_A) A; with eps_A >= 1/(2 - mu_A) it lands at or above
    1 - eps_A, where it tolerates both ends, and it can never jump across that
    interval.  Below the limit it can jump past it and is then pulled back
    from the other end.
    """
    if not 0.0 <= mu_a <= 1.0:
        raise ValueError("mu_A must lie between 0 and 1")
    return 1.0 / (2.0 - mu_a)


def medium_regime3_boundary(eps_a: float) -> float:
    """The convergence parameter of the medium at and above which one jump
    from the edge of the mainstream's tolerance brings an extremist group
    within the medium's tolerance: mu_A = 1 - eps_A/(1/2 - eps_A) (Török et
    al. 2013, the boundary of regime III).

    Holds for a mainstream group at distance 1/2 from the extremist group and
    the medium at distance eps_A from the mainstream, on the extremists'
    side; needs eps_A < 1/2.  The value is negative for eps_A > 1/4: every
    jump then suffices.
    """
    if not 0.0 <= eps_a < 0.5:
        raise ValueError("eps_A must be at least 0 and below 1/2")
    return 1.0 - eps_a / (0.5 - eps_a)


def medium_moves_to_tolerance(distance: float, eps_a: float, mu_a: float) -> tuple[int, float]:
    """(number of moves, total distance moved) of a medium that starts at
    ``distance`` from a group of agents who all hold one opinion, until it
    tolerates them.

    Exact when all agents hold the same opinion: every meeting of an agent
    with the medium then multiplies the distance by 1 - mu_A, whoever the
    agent is, until the distance is at most eps_A.  The number of moves is
    the smallest m with (1 - mu_A)^m distance <= eps_A, and the medium has
    moved distance (1 - (1 - mu_A)^m) in all.  Needs 0 < mu_A <= 1 and
    eps_A > 0 unless no move is needed.
    """
    if distance < 0.0 or eps_a < 0.0 or not 0.0 <= mu_a <= 1.0:
        raise ValueError("distance and eps_A must not be negative, mu_A must lie between 0 and 1")
    if distance <= eps_a:
        return 0, 0.0
    if mu_a == 0.0 or (eps_a == 0.0 and mu_a < 1.0):
        raise ValueError("the medium never comes within the tolerance")
    moves, left = 0, distance
    while left > eps_a:
        left *= 1.0 - mu_a
        moves += 1
    return moves, distance * (1.0 - math.pow(1.0 - mu_a, moves))
