"""Closed forms for the Epileptor (PM-221; own calculations from the equations
of Jirsa et al. 2014) and for the integrodifference model of an invasion
(PM-323; equation numbers of Kot, Lewis, van den Driessche 1996).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

__all__ = ["allee_critical_range", "allee_laplace_next_range", "allee_spread_per_generation",
           "epileptor_critical_excitability", "epileptor_resting_state",
           "invasion_extent_cauchy", "invasion_extent_root_exponential", "invasion_speed",
           "kernel_cdf"]


# ---------------------------------------------------------------- PM-221
def epileptor_resting_state(x0: float, y0: float = 1.0, i_rest1: float = 3.1
                            ) -> tuple[float, float, float]:
    """The equilibrium (x1, y1, z) of the Epileptor's first subsystem and slow
    variable at x1 < 0: the root of x1^3 + 2 x1^2 + 4 x1 = 4 x0 + y0 + I_rest1,
    with y1 = y0 - 5 x1^2 and z = 4 (x1 - x0).  Raises ``ValueError`` when the
    root is not negative.  It is stable when x0 is below
    :func:`epileptor_critical_excitability`."""
    from .engines.e4_seizure import resting_state

    return resting_state(x0, y0, i_rest1)


def epileptor_critical_excitability(y0: float = 1.0, i_rest1: float = 3.1) -> float:
    """The excitability x0 above which the Epileptor's resting state is unstable
    and seizures recur: the resting state then lies beyond the fold of the fast
    subsystem at x1 = -4/3.  x0c = -4/3 - (y0 + I_rest1 - 32/27) / 4, about
    -2.062 with the source's values; exact in the limit of an infinitely slow
    z (own calculation, not a number of the source)."""
    from .engines.e4_seizure import critical_excitability

    return critical_excitability(y0, i_rest1)


# ---------------------------------------------------------------- PM-323
def invasion_speed(kernel: str, r0: float, scale: float) -> float:
    """Speed (distance per generation) of the travelling wave of an invasion
    without an Allee effect, Eqs. 9a-b: c = M'(s)/M(s) at the s that solves
    R0 = exp(s M'(s)/M(s)) / M(s), M being the moment-generating function of
    the kernel.

    ``normal`` (k = sqrt(b/pi) exp(-b x^2), b = ``scale``): M = exp(s^2 / 4b),
    which gives Eq. 13, c = sqrt(ln(R0) / b).  ``laplace`` (k = (b/2)
    exp(-b |x|)): M = b^2 / (b^2 - s^2) for |s| < b.  The other two kernels
    have no moment-generating function and no constant speed.
    """
    if not (r0 > 1.0 and scale > 0.0):
        raise ValueError("a wave of invasion needs R0 > 1 and a positive kernel constant")
    if kernel == "normal":
        return math.sqrt(math.log(r0) / scale)
    if kernel == "laplace":
        # with u = s / b: c = 2u / (b (1 - u^2)), ln R0 = 2u^2 / (1 - u^2) + ln(1 - u^2)
        def gap(u: float) -> float:
            return 2.0 * u * u / (1.0 - u * u) + math.log1p(-u * u) - math.log(r0)

        u = float(brentq(gap, 1e-12, 1.0 - 1e-12, xtol=1e-15, rtol=1e-14))
        return 2.0 * u / (scale * (1.0 - u * u))
    raise ValueError(f"the {kernel!r} kernel has no moment-generating function: the invasion "
                     "accelerates and has no constant speed")


def invasion_extent_root_exponential(generation: float, r0: float, alpha: float, strength: float,
                                     threshold: float) -> float:
    """Eq. 21: the extent after t generations for the kernel
    (alpha^2 / 4) exp(-alpha sqrt|x|), a point source of strength N0 and the
    threshold density: x_t = [t ln R0 + ln(alpha^2 N0 / (4 threshold))]^2 / alpha^2,
    or 0 when the bracket is not positive.  It comes from N_t(x) ~ N0 R0^t k(x)
    (Eq. 18), which holds far from the source and ignores the limit to growth."""
    inner = generation * math.log(r0) + math.log(alpha * alpha * strength / (4.0 * threshold))
    return inner * inner / (alpha * alpha) if inner > 0 else 0.0


def invasion_extent_cauchy(generation: float, r0: float, beta: float, strength: float,
                           threshold: float) -> float:
    """Eq. 24: the extent after t generations of linear growth with the Cauchy
    kernel, from the exact solution of Eq. 23:
    x_t = sqrt(beta t N0 R0^t / (pi threshold) - beta^2 t^2), or 0."""
    inner = (beta * generation * strength * r0 ** generation / (math.pi * threshold)
             - (beta * generation) ** 2)
    return math.sqrt(inner) if inner > 0 else 0.0


def kernel_cdf(kernel: str, x: float, scale: float) -> float:
    """F(x), the share of offspring that end up to the left of x (Eq. 26), for
    the kernels of :func:`unde.engines.e4_dispersal.dispersal_kernel`."""
    a = abs(x)
    if kernel == "normal":
        upper = 0.5 * math.erfc(math.sqrt(scale) * a)
    elif kernel == "laplace":
        upper = 0.5 * math.exp(-scale * a)
    elif kernel == "root-exponential":
        root = scale * math.sqrt(a)
        upper = 0.5 * (1.0 + root) * math.exp(-root)
    elif kernel == "cauchy":
        upper = 0.5 - math.atan(a / scale) / math.pi
    else:
        raise ValueError(f"unknown kernel {kernel!r}")
    return 1.0 - upper if x >= 0 else upper


def _distance_with_upper_share(kernel: str, share: float, scale: float) -> float:
    """The distance d >= 0 with 1 - F(d) = share, for 0 < share <= 1/2."""
    if not 0.0 < share <= 0.5:
        raise ValueError("the share must lie above 0 and not above 1/2")
    hi = 1.0
    while 1.0 - kernel_cdf(kernel, hi, scale) > share:
        hi *= 2.0
    return float(brentq(lambda d: 1.0 - kernel_cdf(kernel, d, scale) - share, 0.0, hi,
                        xtol=1e-15, rtol=1e-13))


def allee_spread_per_generation(kernel: str, threshold_share: float, scale: float) -> float:
    """Eq. 27: distance by which a wide occupied range advances per generation
    under the stepwise Allee growth: the d with F(-d) = Nc/K.  Positive (the
    range spreads) when Nc/K < 1/2, negative (it retreats) when Nc/K > 1/2."""
    if not 0.0 < threshold_share < 1.0:
        raise ValueError("Nc/K must lie between 0 and 1")
    if threshold_share <= 0.5:
        return _distance_with_upper_share(kernel, threshold_share, scale)
    return -_distance_with_upper_share(kernel, 1.0 - threshold_share, scale)


def allee_critical_range(kernel: str, threshold_share: float, scale: float) -> float:
    """Eq. 28 (B.4): the length 2 x_c of the occupied range that neither grows
    nor shrinks under the stepwise Allee growth, F(2 x_c) = F(0) + Nc/K.  A
    shorter range collapses, a longer one spreads.  Needs Nc/K < 1/2."""
    if not 0.0 < threshold_share < 0.5:
        raise ValueError("a critical range exists for Nc/K between 0 and 1/2")
    return _distance_with_upper_share(kernel, 0.5 - threshold_share, scale)


def allee_laplace_next_range(half_range: float, threshold_share: float, b: float) -> float:
    """Eqs. B.8 and B.10: the half-range x_(t+1) that follows the half-range x_t
    under the stepwise Allee growth with the Laplace kernel (b/2) exp(-b |x|).
    Growing (B.8): x_(t+1) = ln(sinh(b x_t) K / Nc) / b.  Shrinking (B.10):
    x_(t+1) = arcosh((1 - Nc/K) exp(b x_t)) / b, and 0 when even the middle of
    the range falls below the threshold."""
    if not (half_range >= 0 and 0.0 < threshold_share < 1.0 and b > 0):
        raise ValueError("needs a half-range that is not negative, 0 < Nc/K < 1 and b > 0")
    if half_range == 0.0:
        return 0.0
    grown = math.log(math.sinh(b * half_range) / threshold_share) / b
    if grown >= half_range:
        return grown
    inner = (1.0 - threshold_share) * math.exp(b * half_range)
    return math.acosh(inner) / b if inner >= 1.0 else 0.0
