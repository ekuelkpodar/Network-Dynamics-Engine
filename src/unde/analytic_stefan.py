"""Closed-form results for the ice-growth problem of PM-538 (J. Stefan,
"Ueber die Theorie der Eisbildung, insbesondere ueber die Eisbildung im
Polarmeere", Annalen der Physik 278 (1891) 269-286).

The approximate law that comes from assuming a straight temperature
profile through the ice (Eqs. 1-3), the exact similarity solution of the
moving-boundary problem (Eqs. 5-11) and its first and second
approximations, and the conductivity Stefan reads back out of the polar
measurements.
"""

from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.special import erf

__all__ = [
    "stefan_coefficient",
    "stefan_conductivity_from_coefficient",
    "stefan_exact_thickness",
    "stefan_growth_constant",
    "stefan_residual",
    "stefan_second_approximation",
    "stefan_thickness",
]


def stefan_coefficient(conductivity: float, latent: float, density: float) -> float:
    """The factor of the cold sum in Eq. 3: 2 K / (lambda rho)."""
    if latent <= 0 or density <= 0:
        raise ValueError("the latent heat and the density must be positive")
    if conductivity < 0:
        raise ValueError("the conductivity must not be negative")
    return 2 * conductivity / (latent * density)


def stefan_thickness(cold_sum: float, conductivity: float, latent: float, density: float) -> float:
    """Thickness of Eqs. 2-3, h = sqrt(2 K T / (lambda rho)), where T is the
    cold sum: the surface temperature below freezing integrated over time.

    This is the law that follows from taking the temperature to fall in a
    straight line through the ice, so it ignores the heat stored in the ice
    itself and overstates the thickness.
    """
    if cold_sum < 0:
        raise ValueError("the cold sum is counted downwards from freezing, so it is not negative")
    return math.sqrt(stefan_coefficient(conductivity, latent, density) * cold_sum)


def stefan_conductivity_from_coefficient(coefficient: float, latent: float, density: float) -> float:
    """The conductivity Stefan reads back from the measured growth, by
    inverting Eq. 3: K = coefficient lambda rho / 2."""
    if coefficient < 0:
        raise ValueError("the measured coefficient must not be negative")
    return coefficient * latent * density / 2


def stefan_residual(root: float, cold: float, specific_heat: float, latent: float) -> float:
    """The equation of Eq. 11 for the growth constant u, written as a
    residual: u exp(u^2) erf(u) - c a / (lambda sqrt(pi)).

    The thickness then grows as h = 2 u sqrt(k t) with k the thermal
    diffusivity (Eq. 10).  The displayed formulas are lost from the text
    layer of the scan this was read from; this is the form whose first and
    second approximations are the ones the source states (see the notes in
    docs/REGISTRY_ISSUES.md).
    """
    if latent <= 0 or specific_heat <= 0:
        raise ValueError("the latent and specific heats must be positive")
    if cold < 0:
        raise ValueError("the surface cold is counted downwards from freezing")
    return root * math.exp(root**2) * erf(root) - specific_heat * cold / (latent * math.sqrt(math.pi))


def stefan_growth_constant(cold: float, specific_heat: float, latent: float) -> float:
    """The constant u of Eq. 10, the root of Eq. 11."""
    if cold == 0:
        return 0.0
    upper = 1.0
    while stefan_residual(upper, cold, specific_heat, latent) < 0:
        upper *= 2
        if upper > 1e3:
            raise ValueError("no growth constant found for these values")
    return float(brentq(stefan_residual, 1e-12, upper, args=(cold, specific_heat, latent)))


def stefan_second_approximation(cold: float, specific_heat: float, latent: float) -> float:
    """The second approximation to u that the source gives: u squared is the
    first approximation c a / (2 lambda) divided by 1 + a c / (3 lambda), so
    the exact thickness falls short of Eq. 2 in that ratio."""
    if latent <= 0 or specific_heat <= 0:
        raise ValueError("the latent and specific heats must be positive")
    first = specific_heat * cold / (2 * latent)
    return math.sqrt(first / (1 + cold * specific_heat / (3 * latent)))


def stefan_exact_thickness(time: float, cold: float, conductivity: float, specific_heat: float,
                           density: float, latent: float) -> float:
    """Thickness of Eq. 10, h = 2 u sqrt(k t), with k = K / (c rho)."""
    if time < 0:
        raise ValueError("the time must not be negative")
    if specific_heat <= 0 or density <= 0:
        raise ValueError("the specific heat and the density must be positive")
    diffusivity = conductivity / (specific_heat * density)
    return 2 * stefan_growth_constant(cold, specific_heat, latent) * math.sqrt(diffusivity * time)
