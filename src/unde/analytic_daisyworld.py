"""Closed forms for Daisyworld, PM-525 (A. J. Watson and J. E. Lovelock,
'Biological homeostasis of the global environment: the parable of
Daisyworld', Tellus 35B (1983) 284-289).

Two kinds of daisy cover the fractions a_b and a_w of a planet and
grow at

    da/dt = a (x beta - gamma),   x = p - a_b - a_w              (Eqs. 1-2)

with the parabolic growth rate beta = 1 - 0.003265 (22.5 - T)^2
(Eq. 3).  The planet radiates at sigma (T_e + 273)^4 = S L (1 - A)
(Eq. 4) with the albedo A = sum a_i A_i (Eq. 5), and each patch sits at
its own temperature, either the quartic Eq. 6 or its linear form
T_i = q' (A - A_i) + T_e (Eq. 7).

The section on the steady state gives the striking result that where
both kinds coexist their temperatures are fixed by the albedos alone,
whatever the luminosity, and that the planet then cools as the sun
brightens.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def daisy_growth(temperature: NDArray[np.float64] | float, optimum: float = 22.5,
                 curvature: float = 0.003265) -> NDArray[np.float64]:
    """beta(T) = 1 - curvature (optimum - T)^2, floored at zero (Eq. 3).

    With the source's constants it is one at 22.5 C and zero at 5 C and
    at 40 C.
    """
    t = np.asarray(temperature, dtype=np.float64)
    return np.asarray(np.maximum(1.0 - curvature * (optimum - t) ** 2, 0.0), dtype=np.float64)


def daisy_growth_limits(optimum: float = 22.5,
                        curvature: float = 0.003265) -> tuple[float, float]:
    """The two temperatures at which the growth rate vanishes."""
    half = float(np.sqrt(1.0 / curvature))
    return optimum - half, optimum + half


def daisy_planet_temperature(luminosity: float, albedo: float, solar: float = 917.0,
                             stefan: float = 5.67e-8) -> float:
    """T_e from Eq. 4: sigma (T_e + 273)^4 = S L (1 - A), in degrees Celsius."""
    return float((solar * luminosity * (1.0 - albedo) / stefan) ** 0.25 - 273.0)


def daisy_local_temperature(albedo: float, patch_albedo: NDArray[np.float64] | float,
                            planet: float, insulation: float = 20.0) -> NDArray[np.float64]:
    """T_i = q' (A - A_i) + T_e, the linear form of Eq. 7."""
    return np.asarray(insulation * (albedo - np.asarray(patch_albedo, dtype=np.float64)) + planet,
                      dtype=np.float64)


def daisy_local_temperature_quartic(albedo: float, patch_albedo: NDArray[np.float64] | float,
                                    planet: float, insulation: float = 20.0,
                                    optimum: float = 22.5) -> NDArray[np.float64]:
    """Eq. 6: (T_i + 273)^4 = q (A - A_i) + (T_e + 273)^4, with q from q'.

    The source writes q' = q / [4 (273 + 22.5)^3], so the linear form is
    this one expanded about the optimum temperature.
    """
    q = daisy_insulation_constant(insulation, optimum)
    quartic = q * (albedo - np.asarray(patch_albedo, dtype=np.float64)) + (planet + 273.0) ** 4
    return np.asarray(np.sign(quartic) * np.abs(quartic) ** 0.25 - 273.0, dtype=np.float64)


def daisy_insulation_constant(insulation: float = 20.0, optimum: float = 22.5) -> float:
    """q = 4 q' (273 + 22.5)^3, the constant of Eq. 6 behind the linear q' of Eq. 7."""
    return float(4.0 * insulation * (273.0 + optimum) ** 3)


def daisy_steady_temperatures(albedo_black: float, albedo_white: float, insulation: float = 20.0,
                              optimum: float = 22.5) -> tuple[float, float]:
    """Eq. 14: where both kinds coexist, T_b = 22.5 + q'(A_w - A_b)/2 and T_w the mirror.

    Neither depends on the luminosity, which is why the planet holds
    its temperature as the sun brightens.
    """
    half = 0.5 * insulation * (albedo_white - albedo_black)
    return optimum - half, optimum + half


def daisy_steady_bare_ground(albedo_black: float, albedo_white: float, death: float = 0.3,
                             insulation: float = 20.0, optimum: float = 22.5,
                             curvature: float = 0.003265) -> float:
    """x* = gamma / beta* of Eq. 10, the bare ground left where both kinds coexist."""
    warm = daisy_steady_temperatures(albedo_black, albedo_white, insulation, optimum)[1]
    return float(death / float(daisy_growth(warm, optimum, curvature)))


def daisy_temperature_slope(planet: float, luminosity: float, solar: float = 917.0,
                            stefan: float = 5.67e-8, insulation: float = 20.0,
                            optimum: float = 22.5) -> float:
    """dT_e*/dL = -q sigma (T_e* + 273) / [4 S L^2 (1 - q sigma / (S L))].

    The source's surprise: while both kinds coexist this is negative, so
    the planet cools as its sun brightens, provided q < S L / sigma.
    """
    q = daisy_insulation_constant(insulation, optimum)
    flux = solar * luminosity
    return float(-q * stefan * (planet + 273.0) / (4.0 * flux * luminosity
                                                   * (1.0 - q * stefan / flux)))
