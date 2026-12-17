"""Closed forms for the repressilator (PM-068; Elowitz and Leibler 2000, Box 1)
and for the model neuron of the synfire chain (PM-240; Diesmann, Gewaltig and
Aertsen 1999, Methods).  :mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq

__all__ = ["alpha_psp", "alpha_psp_half_width", "alpha_psp_peak", "alpha_psp_time_constant",
           "repressilator_feedback", "repressilator_hopf_frequency", "repressilator_jacobian",
           "repressilator_rates", "repressilator_steady_state", "repressilator_unstable",
           "shot_noise_mean_sd"]


# ------------------------------------------------------------ repressilator
def repressilator_rates(transcripts_repressed: float, transcripts_induced: float,
                        proteins_per_transcript: float, protein_half_life: float,
                        mrna_half_life: float, half_repression: float) -> tuple[float, float, float]:
    """(alpha, alpha0, beta) of Box 1 from the quantities its text lists for Fig. 1c.

    The promoter makes ``transcripts_repressed`` to ``transcripts_induced``
    transcripts per second, a transcript gives ``proteins_per_transcript``
    proteins in its lifetime, proteins and transcripts decay with the given
    half-lives (in seconds) and ``half_repression`` proteins per cell (K_M)
    repress a promoter to half.  Box 1 defines alpha0 and alpha + alpha0 as the
    number of proteins per cell, in units of K_M, that a fully repressed and a
    free promoter maintain.  A promoter making k transcripts per second
    maintains k * proteins_per_transcript * (protein lifetime) proteins, with
    the lifetime equal to the half-life divided by ln 2; beta is the ratio of
    the two decay rates.  (The conversion is not printed in the source; it
    follows from its definitions.)
    """
    if min(protein_half_life, mrna_half_life, half_repression) <= 0:
        raise ValueError("half-lives and the number of repressors for half repression must be positive")
    lifetime = protein_half_life / math.log(2.0)
    per_rate = proteins_per_transcript * lifetime / half_repression
    alpha0 = transcripts_repressed * per_rate
    return transcripts_induced * per_rate - alpha0, alpha0, mrna_half_life / protein_half_life


def repressilator_steady_state(alpha: float, alpha0: float, hill: float) -> float:
    """The protein level p of the one steady state, the solution of
    p = alpha / (1 + p^n) + alpha0 (Box 1); every mRNA level equals it too."""
    if alpha < 0 or alpha0 < 0 or hill <= 0:
        raise ValueError("alpha and alpha0 must not be negative and the Hill coefficient must be positive")
    if alpha == 0:
        return alpha0
    # the left side minus the right side rises with p: negative at alpha0, positive at alpha + alpha0
    return float(brentq(lambda p: p - alpha / (1.0 + p ** hill) - alpha0, alpha0, alpha + alpha0,
                        xtol=1e-15, rtol=1e-15))


def repressilator_feedback(alpha: float, alpha0: float, hill: float) -> float:
    """X = -alpha n p^(n-1) / (1 + p^n)^2 at the steady state (Box 1): the slope of
    the repression curve there.  It is never positive."""
    p = repressilator_steady_state(alpha, alpha0, hill)
    if p == 0.0:
        # p^(n-1) at p = 0: 0 for n > 1, 1 for n = 1, unbounded for n < 1
        return 0.0 if hill > 1 else (-alpha if hill == 1 else -math.inf)
    return float(-alpha * hill * p ** (hill - 1.0) / (1.0 + p ** hill) ** 2)


def repressilator_unstable(alpha: float, alpha0: float, beta: float, hill: float) -> bool:
    """Whether the steady state is unstable, so that the proteins oscillate for ever.

    Box 1: unstable when (beta + 1)^2 / beta < 3 X^2 / (4 + 2 X).  The printed
    inequality is meant for 4 + 2X > 0.  For X <= -2 the same characteristic
    equation, ((lambda + 1)(lambda + beta))^3 = (beta X)^3, has a root with a
    positive real part for every beta, so the state is unstable (the source's
    remark that for n = 2.1 no limit on beta remains at large alpha).
    """
    if beta <= 0:
        raise ValueError("beta must be positive")
    x = repressilator_feedback(alpha, alpha0, hill)
    if x <= -2.0:
        return True
    return (beta + 1.0) ** 2 / beta < 3.0 * x * x / (4.0 + 2.0 * x)


def repressilator_hopf_frequency(alpha: float, alpha0: float, beta: float, hill: float) -> float:
    """Angular frequency sqrt(beta (1 + X / 2)) of the oscillation at the boundary
    between the stable and the unstable region, in units of 1 / (mRNA lifetime)
    (from the characteristic equation of Box 1's model; not printed there).
    ``nan`` when X <= -2, where there is no boundary."""
    x = repressilator_feedback(alpha, alpha0, hill)
    return math.sqrt(beta * (1.0 + 0.5 * x)) if x > -2.0 else math.nan


def repressilator_jacobian(alpha: float, alpha0: float, beta: float, hill: float) -> NDArray[np.float64]:
    """The 6 x 6 matrix of the equations linearised at the steady state, for the
    state (m_lacI, m_tetR, m_cI, p_lacI, p_tetR, p_cI)."""
    x = repressilator_feedback(alpha, alpha0, hill)
    jac = np.zeros((6, 6))
    for i in range(3):
        jac[i, i] = -1.0
        jac[i, 3 + (i - 1) % 3] = x     # the mRNA of gene i is repressed by the protein of the gene before it
        jac[3 + i, i] = beta
        jac[3 + i, 3 + i] = -beta
    return jac


# ------------------------------------------------------------ model neuron
def alpha_psp(t: float | NDArray[np.float64], membrane_time: float, alpha_time: float) -> NDArray[np.float64]:
    """Response of a leaky membrane, tau_m dV/dt = -V + i(t), to the current
    i(t) = (t / tau_a) exp(1 - t / tau_a) (an alpha function with peak 1):

        V(t) = (e / (tau_a tau_m)) [exp(-t / tau_m) - exp(-t / tau_a) (1 + a t)] / a^2,
        a = 1 / tau_a - 1 / tau_m,

    and 0 for t < 0.  The two time constants must differ.
    """
    if not (membrane_time > 0 and alpha_time > 0) or membrane_time == alpha_time:
        raise ValueError("the two time constants must be positive and different")
    t = np.asarray(t, np.float64)
    a = 1.0 / alpha_time - 1.0 / membrane_time
    s = np.where(t > 0, t, 0.0)
    value = (math.e / (alpha_time * membrane_time)) * (
        np.exp(-s / membrane_time) - np.exp(-s / alpha_time) * (1.0 + a * s)) / (a * a)
    return np.asarray(np.where(t > 0, value, 0.0), np.float64)


def _peak_time(membrane_time: float, alpha_time: float) -> float:
    """Time of the largest value of :func:`alpha_psp`: where the current equals the potential."""
    def slope(t: float) -> float:
        return (t / alpha_time) * math.exp(1.0 - t / alpha_time) - float(alpha_psp(t, membrane_time, alpha_time))
    # the potential lags the current: rising at the peak of the current, falling long after it
    return float(brentq(slope, alpha_time, 50.0 * max(alpha_time, membrane_time), xtol=1e-14, rtol=1e-14))


def alpha_psp_peak(membrane_time: float, alpha_time: float) -> tuple[float, float]:
    """(time, height) of the peak of :func:`alpha_psp`."""
    t = _peak_time(membrane_time, alpha_time)
    return t, float(alpha_psp(t, membrane_time, alpha_time))


def alpha_psp_time_constant(membrane_time: float, time_to_peak: float) -> float:
    """The time constant of the alpha-function current for which the potential
    peaks ``time_to_peak`` after the spike (the source gives the time to peak,
    1.7 ms, not the time constant).  For a current faster than the membrane:
    the time to peak grows with the time constant and reaches two membrane
    time constants when the two are equal, so ``time_to_peak`` must be below
    1.9 membrane time constants."""
    if not 0 < time_to_peak <= 1.9 * membrane_time:
        raise ValueError("the time to peak must be positive and at most 1.9 membrane time constants")

    def miss(alpha_time: float) -> float:
        return _peak_time(membrane_time, alpha_time) - time_to_peak
    # the peak comes later than the peak of the current (at tau_a), and at tau_a = 0.99 tau_m
    # it comes after 1.99 tau_m
    return float(brentq(miss, 1e-6 * time_to_peak, min(time_to_peak, 0.99 * membrane_time), xtol=1e-14,
                        rtol=1e-13))


def alpha_psp_half_width(membrane_time: float, alpha_time: float) -> float:
    """Time for which :func:`alpha_psp` stays above half its peak."""
    t_peak, peak = alpha_psp_peak(membrane_time, alpha_time)
    def above(t: float) -> float:
        return float(alpha_psp(t, membrane_time, alpha_time)) - 0.5 * peak
    rise = float(brentq(above, 0.0, t_peak, xtol=1e-14))
    fall = float(brentq(above, t_peak, t_peak + 60.0 * max(alpha_time, membrane_time), xtol=1e-14))
    return fall - rise


def shot_noise_mean_sd(psp_amplitude: float, membrane_time: float, alpha_time: float,
                       excitatory_rate: float, inhibitory_rate: float) -> tuple[float, float]:
    """Mean and standard deviation of the membrane potential above rest when
    independent Poisson spikes arrive at the total rates ``excitatory_rate`` and
    ``inhibitory_rate`` (per unit of the time constants' unit), each causing a
    potential :func:`alpha_psp` of height ``psp_amplitude`` with the sign of its
    kind, and the neuron never fires (Campbell's theorem):

        mean = (r_e - r_i) int V dt,    sd^2 = (r_e + r_i) int V^2 dt.

    The first integral is e tau_a times the scale of the potential; the second
    is computed numerically.
    """
    _t, peak = alpha_psp_peak(membrane_time, alpha_time)
    scale = psp_amplitude / peak
    first = scale * math.e * alpha_time
    upper = 60.0 * max(alpha_time, membrane_time)
    second = scale ** 2 * quad(lambda t: float(alpha_psp(t, membrane_time, alpha_time)) ** 2, 0.0, upper,
                               epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    return (excitatory_rate - inhibitory_rate) * first, math.sqrt((excitatory_rate + inhibitory_rate) * second)
