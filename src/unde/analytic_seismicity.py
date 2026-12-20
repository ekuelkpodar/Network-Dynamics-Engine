"""Closed forms for the rate-and-state seismicity model of PM-378 (J.
Dieterich, 'A constitutive law for rate of earthquake production and
its application to earthquake clustering', Journal of Geophysical
Research 99 (1994) 2601-2618).

A seismically active volume holds a population of nucleation sources.
Their distribution is carried by one number, the state variable gamma,
which obeys

    d gamma = (1 / A sigma) [dt - gamma d tau
                             + gamma (tau / sigma - alpha) d sigma]   (Eq. B14)

and the rate of earthquakes the volume produces is

    R = r / (gamma tau_r)                                      (Eqs. 11, B25)

with r the rate it produces at the reference stressing rate tau_r.
Everything else in the paper follows from those two lines: the steady
state of Eq. 10, the aftershock decay of Eqs. 12-13, Omori's law of
Eqs. 15-17, the merge time of Eq. 18, the duration of Eq. 19 and the
spatial pattern of Eqs. 20-22.
"""

from __future__ import annotations

import math


def seismicity_steady_state(stressing_rate: float) -> float:
    """gamma_ss = 1 / tau_dot (Eq. 10), the state a volume settles on."""
    return float(1.0 / stressing_rate)


def seismicity_relaxation_time(friction: float, normal_stress: float,
                               stressing_rate: float) -> float:
    """t_a = A sigma / tau_dot (Eq. 14), the time an aftershock sequence lasts."""
    return float(friction * normal_stress / stressing_rate)


def seismicity_rate(state: float, background: float, reference_rate: float) -> float:
    """R = r / (gamma tau_r) (Eqs. 11 and B25), the rate for any state at all."""
    return float(background / (state * reference_rate))


def seismicity_state_after_step(state: float, shear_stress: float, shear_step: float,
                                normal_stress: float, friction: float,
                                normal_step: float = 0.0, alpha: float = 0.0) -> float:
    """gamma just after a step in shear and in normal stress (Eq. B11).

    ``shear_stress`` and ``normal_stress`` are the stresses standing
    before the step; a drop in normal stress does the same work as a
    rise in shear stress, which is how the source models pore pressure.
    """
    after_normal = normal_stress + normal_step
    if after_normal <= 0.0:
        raise ValueError("a step cannot take the effective normal stress to zero or below")
    scaled = (after_normal / normal_stress) ** (-alpha / friction)
    exponent = (shear_stress / (friction * normal_stress)
                - (shear_stress + shear_step) / (friction * after_normal))
    return float(state * scaled * math.exp(exponent))


def seismicity_state_constant_stress(state: float, time: float, friction: float,
                                     normal_stress: float) -> float:
    """gamma = gamma_0 + t / (A sigma) (Eq. B7), the fixed-stress solution."""
    return float(state + time / (friction * normal_stress))


def seismicity_state_linear_stress(state: float, time: float, friction: float,
                                   normal_stress: float, stressing_rate: float) -> float:
    """Eq. B17, the solution for stress rising at a steady rate."""
    if stressing_rate == 0.0:
        return seismicity_state_constant_stress(state, time, friction, normal_stress)
    settled = 1.0 / stressing_rate
    return float((state - settled) * math.exp(-time * stressing_rate / (friction * normal_stress))
                 + settled)


def seismicity_state_log_stress(state: float, time: float, friction: float, normal_stress: float,
                                amplitude: float, scale: float) -> float:
    """Eq. B21, the solution for tau = tau_0 + u ln(w t + 1)."""
    product = friction * normal_stress
    power = amplitude / product                                     # m of Eq. B20
    grown = scale * time + 1.0
    return float(state * grown**-power
                 + (grown - grown**-power) / (product * scale * (power + 1.0)))


def seismicity_after_step(time: float, background: float, shear_step: float, friction: float,
                          normal_stress: float, reference_rate: float,
                          stressing_rate: float) -> float:
    """R(t) after a shear step, the stressing rate going on (Eq. 12)."""
    product = friction * normal_stress
    relaxation = seismicity_relaxation_time(friction, normal_stress, stressing_rate)
    ratio = stressing_rate / reference_rate
    # written so that the two terms never cancel: close to a rupture the step is tens of
    # times A sigma and the exponential of it is far below the rounding of 1
    decayed = math.exp(-time / relaxation)
    denominator = ratio * math.exp(-shear_step / product) * decayed + (1.0 - decayed)
    if denominator <= 0.0:
        return float("inf")
    return float(background * ratio / denominator)


def seismicity_after_step_fixed(time: float, background: float, shear_step: float,
                                friction: float, normal_stress: float,
                                reference_rate: float) -> float:
    """R(t) after a shear step with the stress then held fixed (Eq. 13), Omori's law."""
    product = friction * normal_stress
    return float(background / (math.exp(-shear_step / product) + time * reference_rate / product))


def seismicity_omori_coefficients(background: float, shear_step: float, friction: float,
                                  normal_stress: float,
                                  reference_rate: float) -> tuple[float, float]:
    """(a, b) of Eq. 16, which put Eq. 13 in the form R = a / (b + t)."""
    product = friction * normal_stress / reference_rate
    return float(product * background), float(product * math.exp(-shear_step / (friction
                                                                                * normal_stress)))


def seismicity_omori(time: float, first: float, second: float) -> float:
    """R = a / (b + t) (Eq. 15), Omori's aftershock decay law."""
    return float(first / (second + time))


def seismicity_merge_time(shear_step: float, friction: float, normal_stress: float,
                          reference_rate: float) -> float:
    """t_e of Eq. 18, when the rate joins the 1/t line. It is the b of Omori's law."""
    product = friction * normal_stress
    return float(product / reference_rate * math.exp(-shear_step / product))


def seismicity_duration_from_recurrence(recurrence: float, friction: float, normal_stress: float,
                                        mainshock_drop: float) -> float:
    """t_a = t_r A sigma / (-delta tau_e) (Eq. 19), the duration against the recurrence time."""
    return float(recurrence * friction * normal_stress / -mainshock_drop)


def seismicity_crack_stress(mainshock_drop: float, crack_radius: float, distance: float) -> float:
    """The stress change around a circular crack (Eq. 20), valid outside the crack."""
    if distance <= crack_radius:
        raise ValueError("Eq. 20 holds only outside the crack")
    return float(-mainshock_drop * ((1.0 - (crack_radius / distance) ** 3) ** -0.5 - 1.0))


def seismicity_rate_at_distance(time: float, distance: float, background: float,
                                mainshock_drop: float, crack_radius: float, friction: float,
                                normal_stress: float, reference_rate: float,
                                stressing_rate: float) -> float:
    """R(t, x) around a circular crack (Eq. 21): Eq. 20 substituted into Eq. 12."""
    return seismicity_after_step(time, background,
                                 seismicity_crack_stress(mainshock_drop, crack_radius, distance),
                                 friction, normal_stress, reference_rate, stressing_rate)


def seismicity_zone_edge(time: float, relaxation: float, mainshock_drop: float,
                         friction: float, normal_stress: float,
                         crack_radius: float) -> float:
    """The apparent edge of the aftershock zone at a given time, Eq. 22 solved for x_e.

    Eq. 22 gives the time t_e at which the rate at a distance joins the
    1/t line; the edge of the visible zone at time t is the distance
    whose t_e is t.  Inverting it gives the closed form here.
    """
    if time <= 0.0 or time > relaxation:
        return float("nan")
    inner = 1.0 + math.log(time / relaxation) * friction * normal_stress / mainshock_drop
    if inner <= 0.0:
        return float("inf")
    cube = 1.0 - inner**-2.0
    if cube <= 0.0:
        return float("inf")
    return float(crack_radius / cube ** (1.0 / 3.0))
