"""Exact results for the second-order traffic flow model of Aw and Rascle
(PM-280).

The model (Aw and Rascle 2000, Eqs. 2.1 and 2.10) for the density rho(x, t)
and the velocity v(x, t) of the cars on a road, with the 'pressure'
p(rho) = rho^gamma (Eq. 2.2):

    d rho / dt + d (rho v) / dx = 0,
    d y / dt + d (y v) / dx = 0,        y = rho (v + p(rho)).

Its eigenvalues are lambda_1 = v - rho p'(rho) <= lambda_2 = v (Eq. 2.7) and
its Riemann invariants w = v + p(rho) and z = v (Eq. 2.14).

The Riemann problem (Sec. 3): at time 0 the road holds the state
(rho_left, v_left) at x < 0 and (rho_right, v_right) at x > 0.  The solution
depends on x / t only.  With w_left = v_left + p(rho_left):

* Case 1, v_right <= v_left (the cars ahead are slower): a shock from the
  left state to the middle state (p(rho_0) = w_left - v_right, v_0 =
  v_right), then a contact discontinuity that travels with the cars at
  v_right.  The shock speed is the slope of the chord in the (rho, rho v)
  plane (Eq. 2.24).
* Case 2, v_left <= v_right <= w_left: a rarefaction fan from the left state
  to the same middle state, then the contact discontinuity.  In the fan
  w = w_left and x / t = lambda_1 = w_left - (1 + gamma) rho^gamma.
* Case 3, w_left < v_right: the fan reaches the vacuum at x / t = w_left; the
  road is empty up to the contact discontinuity at v_right.
* Case 4, an empty road ahead: the fan to the vacuum alone.
* Case 5, an empty road behind: the contact discontinuity alone.

:func:`aw_rascle_riemann` evaluates this solution, :func:`aw_rascle_case`
names the case, :func:`aw_rascle_middle_state` and :func:`aw_rascle_waves`
give the middle state and the wave speeds.  The velocity of an empty stretch
of road is not defined (the source's Sec. 3) and is returned as NaN.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]


def _check(rho_left: float, v_left: float, rho_right: float, v_right: float, gamma: float) -> None:
    if not gamma > 0.0:
        raise ValueError("gamma must be above 0")
    if rho_left < 0.0 or rho_right < 0.0:
        raise ValueError("densities must be 0 or more")
    if (rho_left > 0.0 and v_left < 0.0) or (rho_right > 0.0 and v_right < 0.0):
        raise ValueError("velocities must be 0 or more")


def aw_rascle_pressure(rho: ArrayLike, gamma: float) -> Floats:
    """The 'pressure' p(rho) = rho^gamma of the source's Eq. 2.2."""
    out: Floats = np.power(np.asarray(rho, np.float64), gamma)
    return out


def aw_rascle_eigenvalues(rho: float, v: float, gamma: float) -> tuple[float, float]:
    """(lambda_1, lambda_2) = (v - rho p'(rho), v), Eq. 2.7."""
    return float(v - gamma * rho ** gamma), float(v)


def aw_rascle_case(rho_left: float, v_left: float, rho_right: float, v_right: float,
                   gamma: float) -> int:
    """Which of the source's five cases (Sec. 3) the Riemann data fall in; 0
    if the road is empty on both sides.  Data with equal velocities count as
    Case 1 (the first wave has no strength)."""
    _check(rho_left, v_left, rho_right, v_right, gamma)
    if rho_left == 0.0:
        return 5 if rho_right > 0.0 else 0
    if rho_right == 0.0:
        return 4
    if v_right <= v_left:
        return 1
    return 2 if v_right <= v_left + rho_left ** gamma else 3


def aw_rascle_middle_state(rho_left: float, v_left: float, rho_right: float, v_right: float,
                           gamma: float) -> tuple[float, float]:
    """Density and velocity of the state between the two waves: the point
    where the curve w = w(left) meets the line v = v_right (Sec. 3, Cases 1
    and 2).  The density is 0 and the velocity NaN where that state is the
    vacuum (Cases 3 and 4, and Case 5, where there is no first wave)."""
    case = aw_rascle_case(rho_left, v_left, rho_right, v_right, gamma)
    if case not in (1, 2):
        return 0.0, math.nan
    w_left = v_left + rho_left ** gamma
    return float((w_left - v_right) ** (1.0 / gamma)), float(v_right)


def aw_rascle_waves(rho_left: float, v_left: float, rho_right: float, v_right: float,
                    gamma: float) -> dict[str, float]:
    """Speeds of the waves of the Riemann problem.

    ``shock``: speed of the shock of the first family (Eq. 2.24: the jump of
    rho v over the jump of rho), NaN if there is none.  ``fan_tail`` and
    ``fan_head``: the slowest and the fastest speed of the rarefaction fan
    (lambda_1 of the left state and of the middle state; the head is
    w(left) where the fan reaches the vacuum), NaN if there is none.
    ``contact``: speed of the contact discontinuity (v_right), NaN if the road
    ahead is empty.
    """
    case = aw_rascle_case(rho_left, v_left, rho_right, v_right, gamma)
    out = {"shock": math.nan, "fan_tail": math.nan, "fan_head": math.nan,
           "contact": float(v_right) if rho_right > 0.0 else math.nan}
    if case in (0, 5):
        return out
    w_left = v_left + rho_left ** gamma
    rho_0, v_0 = aw_rascle_middle_state(rho_left, v_left, rho_right, v_right, gamma)
    if case == 1:
        if rho_0 > rho_left:
            out["shock"] = float((rho_0 * v_0 - rho_left * v_left) / (rho_0 - rho_left))
        return out
    out["fan_tail"] = float(v_left - gamma * rho_left ** gamma)
    out["fan_head"] = float(v_0 - gamma * rho_0 ** gamma) if case == 2 else float(w_left)
    return out


def aw_rascle_riemann(rho_left: ArrayLike, v_left: ArrayLike, rho_right: ArrayLike,
                      v_right: ArrayLike, gamma: float, xi: ArrayLike) -> tuple[Floats, Floats]:
    """Density and velocity of the solution of the Riemann problem at
    x / t = ``xi`` (the source's Sec. 3, all five cases).

    All arguments but ``gamma`` may be arrays and are broadcast against each
    other: one Riemann problem sampled at many points, or many Riemann
    problems sampled at one point each.  A density of 0 marks an empty road
    on that side (its velocity is ignored).  Where the solution is the vacuum
    the velocity is NaN.  At the position of a discontinuity the state ahead
    of it is returned.
    """
    if not gamma > 0.0:
        raise ValueError("gamma must be above 0")
    rl, vl, rr, vr, x = np.broadcast_arrays(*(np.asarray(a, np.float64)
                                              for a in (rho_left, v_left, rho_right, v_right, xi)))
    if rl.size and (min(float(rl.min()), float(rr.min())) < 0.0):
        raise ValueError("densities must be 0 or more")
    with np.errstate(invalid="ignore", divide="ignore"):
        p_left = np.power(rl, gamma)
        w_left = vl + p_left
        ahead = np.where(rr > 0.0, vr, np.inf)          # speed of the contact discontinuity
        p_0 = np.clip(w_left - ahead, 0.0, None)         # pressure of the middle state
        rho_0 = np.power(p_0, 1.0 / gamma)
        shock = ahead < vl
        speed = np.where(shock, (rho_0 * ahead - rl * vl) / np.where(shock, rho_0 - rl, 1.0), 0.0)
        tail = vl - gamma * p_left
        head = np.where(rho_0 > 0.0, ahead - gamma * p_0, w_left)
        rho_fan = np.power(np.clip(w_left - x, 0.0, None) / (1.0 + gamma), 1.0 / gamma)
        v_fan = w_left - np.power(rho_fan, gamma)

        in_left = np.where(shock, x < speed, x <= tail)
        in_fan = ~shock & (x > tail) & (x < head)
        rho: Floats = np.where(in_left, rl, np.where(in_fan, rho_fan, rho_0))
        v: Floats = np.where(in_left, vl, np.where(in_fan, v_fan, ahead))
        # behind an empty road there is no first wave
        rho = np.where(rl > 0.0, rho, 0.0)
        # ahead of the contact discontinuity: the right state
        rho = np.where(x >= ahead, rr, rho)
        v = np.where(x >= ahead, vr, v)
        v = np.where(rho > 0.0, v, np.nan)
    return rho, v


def aw_rascle_invariant_region(rho_left: float, v_left: float, rho_right: float, v_right: float,
                               gamma: float) -> dict[str, float]:
    """The bounds of the source's Eq. 4.4 for the given Riemann data: with
    v_m the larger of the two values of w = v + p(rho), the solution keeps
    0 <= v <= v_m and 0 <= rho <= p^-1(v_m) for all time."""
    _check(rho_left, v_left, rho_right, v_right, gamma)
    w = [v + rho ** gamma for rho, v in ((rho_left, v_left), (rho_right, v_right)) if rho > 0.0]
    v_m = max(w, default=0.0)
    return {"largest_velocity": float(v_m), "largest_density": float(v_m ** (1.0 / gamma))}


def aw_rascle_godunov_flux(rho_left: ArrayLike, v_left: ArrayLike, rho_right: ArrayLike,
                           v_right: ArrayLike, gamma: float) -> tuple[Floats, Floats]:
    """Flux (rho v, y v) through the point x = 0 of the solution of the
    Riemann problem: what the Godunov scheme moves between two neighbouring
    cells per unit of time.

    All waves of the second family travel at v >= 0 (Principle C of the
    source), so the state at x = 0 lies on the curve w = w(left), and the flux
    of y = rho w is w(left) times the flux of cars.
    """
    rho, v = aw_rascle_riemann(rho_left, v_left, rho_right, v_right, gamma, 0.0)
    rl = np.asarray(rho_left, np.float64)
    w_left = np.asarray(v_left, np.float64) + np.power(rl, gamma)
    # behind an empty road, and at a contact discontinuity of speed 0, no car crosses
    cars: Floats = np.where((rho > 0.0) & (rl > 0.0), rho * np.nan_to_num(v), 0.0)
    momentum: Floats = cars * np.where(rl > 0.0, w_left, 0.0)
    return cars, momentum


__all__ = [
    "aw_rascle_case",
    "aw_rascle_eigenvalues",
    "aw_rascle_godunov_flux",
    "aw_rascle_invariant_region",
    "aw_rascle_middle_state",
    "aw_rascle_pressure",
    "aw_rascle_riemann",
    "aw_rascle_waves",
]
