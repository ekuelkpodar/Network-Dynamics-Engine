"""Closed forms for the fire-diffuse-fire model of calcium waves (PM-241).
Equation numbers are those of Dawson, Keizer, Pearson (1999).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

__all__ = ["fdf_luther_speed", "fdf_release_ratio", "fdf_time_ratio", "fdf_wave_condition",
           "fdf_wave_speed"]

#: smallest dimensionless speed v d / D searched for by ``fdf_wave_speed``
_SLOWEST = 1e-3


def fdf_release_ratio(release: float, spacing: float, threshold: float, basal: float) -> float:
    """Gamma = (sigma / d^3) / ([Ca]_T - [Ca]_b), Eq. 1: the concentration a site
    releases into its share of the volume, over the rise needed to reach the
    threshold.  ``release`` in micromoles, ``spacing`` in micrometres, the
    concentrations in micromolar (1 um^3 = 1e-15 litre)."""
    if not (spacing > 0 and threshold > basal):
        raise ValueError("spacing must be positive and the threshold above the basal concentration")
    return release / spacing ** 3 * 1e15 / (threshold - basal)


def fdf_time_ratio(diffusion: float, open_time: float, spacing: float) -> float:
    """beta = D tau / d^2, Eq. 2: the time a site stays open over the time of
    diffusion from one site to the next."""
    if not spacing > 0:
        raise ValueError("spacing must be positive")
    return diffusion * open_time / spacing ** 2


def fdf_wave_condition(eta: float, beta: float) -> float:
    """The release ratio Gamma at which a wave travels steadily at the
    dimensionless speed eta = v d / D when sites stay open for beta (in units of
    d^2 / D): the source's Gamma = F of Eq. 3, written in terms of eta and beta.

    Own derivation from Eq. 9, not copied from the source (which gives F only
    as a contour plot and refers to another paper for its form).  In a steady
    wave site j fires a time k / eta after site j - k, for every k >= 1, and at
    that moment the level at site j equals the threshold:
    1 = Gamma sum_{k>=1} K(k, k / eta), with K the kernel of
    :func:`unde.engines.e4_transients.fdf_kernel`.  For beta = 0 this is
    1 / Gamma = sum_k sqrt(eta / (4 pi k)) exp(-k eta / 4).
    """
    from .engines.e4_transients import fdf_kernel
    if not eta > 0 or beta < 0:
        raise ValueError("eta must be positive and beta not negative")
    # terms fall off as exp(-k eta / 4) once site k has finished releasing
    k = np.arange(1.0, math.ceil(160.0 / eta + 4.0 * beta * eta) + 2.0)
    return 1.0 / float(fdf_kernel(k, k / eta, beta).sum())


def fdf_wave_speed(gamma: float, beta: float = 0.0) -> float:
    """The dimensionless speed eta = v d / D of the steady wave: the solution of
    :func:`fdf_wave_condition` (eta, beta) = gamma.  Multiply by D / d for the
    speed.  ``beta`` = 0 is the source's saltatory limit, v = (D / d) g^-1(Gamma)
    of Eq. 7.

    A ``ValueError`` is raised when there is no steady wave:

    * gamma <= 1 (the source: 'there is no solution to Eq. 3 if Gamma < 1'), or a
      solution slower than 0.001 D / d;
    * the solution of the condition is not a wave, because in it the level at
      the next site would reach the threshold before the moment the solution
      assumes, and a site fires the *first* time it reaches the threshold.  For
      beta = 0 this excludes gamma below a value between 1.75 and 1.8.

    A steady wave that exists need not be the one a run settles on: for beta = 0
    a run started on it at gamma = 1.9 alternates between short and long
    intervals, at gamma = 2.0 it stays steady (the source mentions such bifurcations near propagation
    failure).
    """
    from .engines.e4_transients import fdf_kernel
    if not gamma > 1.0:
        raise ValueError("no steady wave: the release ratio Gamma must be above 1")
    if fdf_wave_condition(_SLOWEST, beta) > gamma:
        raise ValueError("Gamma is so close to 1 that the steady wave is slower than 0.001 D / d")
    fastest = 1.0
    while fdf_wave_condition(fastest, beta) < gamma:
        fastest *= 2.0
    eta = float(brentq(lambda e: fdf_wave_condition(e, beta) - gamma, _SLOWEST, fastest, xtol=1e-13))
    # the level at the next site during one interval of the steady wave
    k = np.arange(1.0, math.ceil(160.0 / eta + 4.0 * beta * eta) + 2.0)
    since = np.linspace(0.0, 1.0 / eta, 2001)[1:]
    level = fdf_kernel(k[None, :], since[:, None] + (k[None, :] - 1.0) / eta, beta).sum(axis=1)
    if float(level[:-1].max()) > float(level[-1]) * (1.0 + 1e-9):
        raise ValueError("no steady wave: at the speed that satisfies the threshold condition the "
                         "next site would reach the threshold earlier")
    return eta


def fdf_luther_speed(gamma: float, diffusion: float, open_time: float) -> float:
    """v = sqrt(Gamma D / tau): the source's approximation for continuous waves
    (beta >> 1) at large Gamma, 'Luther's equation' with alpha = sqrt(Gamma),
    stated after Eq. 8."""
    if not open_time > 0:
        raise ValueError("the open time must be positive")
    return math.sqrt(gamma * diffusion / open_time)
