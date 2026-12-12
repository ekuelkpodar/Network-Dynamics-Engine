"""Closed forms for three models: the network of tipping elements (PM-206),
the population of quadratic integrate-and-fire neurons (PM-185) and
swarmalators (PM-184).  Each function names the equation of the model's source
it comes from.  :mod:`unde.analytic` re-exports them.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["cusp_critical_control", "cusp_resting_states", "qif_fixed_points", "qif_focus_boundary",
           "qif_kuramoto_order", "qif_lorentzian_inputs", "qif_saddle_node",
           "swarmalator_disc_radius", "swarmalator_phase_wave_radii"]


# ------------------------------------------------------- tipping elements
def cusp_critical_control(a: float, b: float) -> float:
    """The control parameter at which the lower resting state of
    dx/dt = -a (x - x0)^3 + b (x - x0) + r disappears:
    r_crit = (2 b / 3) sqrt(b / (3 a)).

    Exact for Eq. 1 of Kroenke et al. (2020): the two resting states merge where
    the slope -3 a (x - x0)^2 + b is zero.  For a = 4, b = 1 it is 0.19245; the
    source quotes 0.183 (see the notes of PM-206).
    """
    return 2.0 * b / 3.0 * math.sqrt(b / (3.0 * a))


def cusp_resting_states(r: float, a: float, b: float, x0: float) -> tuple[float, ...]:
    """The real roots of -a (x - x0)^3 + b (x - x0) + r = 0, in increasing order:
    three for |r| < r_crit (lower stable, unstable, upper stable), otherwise one."""
    roots = np.roots([-a, 0.0, b, r])
    return tuple(sorted(float(z.real) + x0 for z in roots
                        if abs(z.imag) < 1e-9 * max(1.0, abs(z))))


# ------------------------------------------- quadratic integrate-and-fire
def qif_fixed_points(eta_mean: float, coupling: float, delta: float) -> list[tuple[float, float, str]]:
    """Fixed points (r, v, kind) of the firing-rate equations of Montbrio, Pazo
    and Roxin (2015), Eq. 12, without stimulus, ordered by r.

    dr/dt = 0 gives v = -delta / (2 pi r); dv/dt = 0 then gives
    pi^2 r^4 - J r^3 - eta r^2 - delta^2 / (4 pi^2) = 0, of which the positive
    real roots are taken.  ``kind`` is 'stable node', 'stable focus' or
    'saddle', from the eigenvalues 2 v +- sqrt(2 r (J - 2 pi^2 r)) of the
    Jacobian.
    """
    if delta <= 0:
        raise ValueError("delta must be positive")
    roots = np.roots([math.pi ** 2, -coupling, -eta_mean, 0.0, -delta ** 2 / (4 * math.pi ** 2)])
    out: list[tuple[float, float, str]] = []
    for z in roots:
        if abs(z.imag) > 1e-9 * max(1.0, abs(z)) or z.real <= 0:
            continue
        r = float(z.real)
        v = -delta / (2 * math.pi * r)
        disc = 2 * r * (coupling - 2 * math.pi ** 2 * r)
        if disc < 0:
            kind = "stable focus"
        else:
            kind = "saddle" if math.sqrt(disc) > -2 * v else "stable node"
        out.append((r, v, kind))
    return sorted(out)


def qif_saddle_node(r: float, delta: float) -> tuple[float, float]:
    """The point (eta_mean, J) of the saddle-node curve at which the merging
    fixed points have firing rate ``r`` (Montbrio, Pazo, Roxin 2015, caption of
    Fig. 1): eta = -pi^2 r^2 - 3 delta^2 / (2 pi r)^2,
    J = 2 pi^2 r + delta^2 / (2 pi^2 r^3)."""
    return (-math.pi ** 2 * r ** 2 - 3 * delta ** 2 / (2 * math.pi * r) ** 2,
            2 * math.pi ** 2 * r + delta ** 2 / (2 * math.pi ** 2 * r ** 3))


def qif_focus_boundary(coupling: float, delta: float) -> float:
    """eta_f = -[J / (2 pi)]^2 - (pi delta / J)^2: to the right of this line a
    stable focus exists (Montbrio, Pazo, Roxin 2015, caption of Fig. 1)."""
    return -(coupling / (2 * math.pi)) ** 2 - (math.pi * delta / coupling) ** 2


def qif_kuramoto_order(r: float, v: float) -> complex:
    """The Kuramoto order parameter Z = (1 - W*) / (1 + W*), W = pi r + i v, of
    the population written as theta-neurons (Montbrio, Pazo, Roxin 2015, Eq. 18)."""
    w = complex(math.pi * r, -v)
    return (1 - w) / (1 + w)


def qif_lorentzian_inputs(n: int, eta_mean: float, delta: float) -> np.ndarray:
    """The N input currents eta_j = eta + delta tan[(pi/2)(2j - N - 1)/(N + 1)],
    j = 1..N: the quantiles of a Lorentzian of centre ``eta_mean`` and half-width
    ``delta`` (Montbrio, Pazo, Roxin 2015, Appendix A; the preprint prints
    'arctan' where the quantile function needs 'tan')."""
    j = np.arange(1, n + 1, dtype=np.float64)
    return np.asarray(eta_mean + delta * np.tan(0.5 * math.pi * (2 * j - n - 1) / (n + 1)))


# ---------------------------------------------------------- swarmalators
def swarmalator_disc_radius(j: float, state: str) -> float:
    """Radius of the disc the swarmalators fill at rest with the linear
    attraction kernel, in two dimensions: (1 + J)^(-1/2) in the static sync
    state and 1 in the static async state (O'Keeffe, Hong, Strogatz 2017,
    Eqs. 7 and 8).  Inside the disc the density is uniform."""
    if state == "sync":
        return 1.0 / math.sqrt(1.0 + j)
    if state == "async":
        return 1.0
    raise ValueError("state must be 'sync' or 'async'")


def swarmalator_phase_wave_radii(j: float) -> tuple[float, float]:
    """Inner and outer radius (R1, R2) of the annulus of the static phase wave
    (K = 0, 0 < J <= 1) with the linear attraction kernel (O'Keeffe, Hong,
    Strogatz 2017, Eqs. 10 and 11)."""
    if not 0.0 < j <= 1.0:
        raise ValueError("the static phase wave needs 0 < J <= 1")
    root = math.sqrt(36.0 - 15.0 * j) * math.sqrt(j + 4.0)
    d = math.sqrt((3.0 * j - root - 12.0) / (j - 2.0))
    r1 = d * (-math.sqrt(3.0) * j - 3.0 * math.sqrt(12.0 - 5.0 * j) * math.sqrt(j + 4.0)
              + 12.0 * math.sqrt(3.0)) / (12.0 * j)
    return r1, d / (2.0 * math.sqrt(3.0))
