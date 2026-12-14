"""Closed forms for the pulse-coupled oscillators of Mirollo and Strogatz
(1990, PM-062), the balanced network of van Vreeswijk and Sompolinsky (1996,
PM-219) and the network of integrate-and-fire neurons of Brunel (2000,
PM-071).  :mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve
from scipy.special import erfc, erfcx

__all__ = ["balanced_gaussian_rates", "balanced_linear_rates", "brunel_rate_estimate",
           "brunel_stationary_rates", "brunel_threshold_rate", "pulse_coupled_firing_map",
           "pulse_coupled_fixed_point", "pulse_coupled_period"]


# ------------------------------------------------- Mirollo and Strogatz 1990
def pulse_coupled_period(drive: float, leak: float) -> float:
    """The period T = ln(S0 / (S0 - gamma)) / gamma of one oscillator of
    Peskin's model dx/dt = S0 - gamma x, which fires at x = 1 and restarts
    from 0 (Mirollo and Strogatz 1990, the Example of Section 2.1)."""
    if not drive > leak > 0:
        raise ValueError("drive must be larger than leak, and leak positive")
    return math.log(drive / (drive - leak)) / leak


def pulse_coupled_firing_map(phase: float, pulse: float, dissipation: float) -> float:
    """h(phi) = g(eps + f(1 - phi)) (Mirollo and Strogatz 1990, Eq. 2.1) for the
    curve f(phi) = ln(1 + (e^b - 1) phi) / b of Eq. 2.15.

    Two oscillators, one of which has just fired (phase 0) while the other is
    at ``phase``: the value is the phase of the first one just after the
    second has fired.  1 means that the pulse brought it to the threshold: the
    two fire together from then on.
    """
    b = dissipation
    state = pulse + math.log1p(math.expm1(b) * (1.0 - phase)) / b
    return 1.0 if state >= 1.0 else math.expm1(b * state) / math.expm1(b)


def pulse_coupled_fixed_point(dissipation: float, pulse: float) -> float:
    """The phase difference phi* at which two oscillators with the curve of
    Eq. 2.15 stay apart for ever (Mirollo and Strogatz 1990, Eq. 2.17):

        phi* = (e^{b (1 + eps)} - 1) / ((e^b - 1) (e^{b eps} + 1)).

    It repels: every return multiplies the distance from it by e^{2 b eps}
    (Eq. 2.10).  It lies inside (0, 1) only for eps < 1; 1/2 as eps tends to 0.
    """
    b = dissipation
    return math.expm1(b * (1.0 + pulse)) / (math.expm1(b) * (math.exp(b * pulse) + 1.0))


# ------------------------------------------ van Vreeswijk and Sompolinsky 1996
def balanced_linear_rates(m0: float, k: float, j_e0: float, j_i0: float, j_ee: float, j_ie: float,
                          j_ei: float, j_ii: float, theta_e: float, theta_i: float) -> tuple[float, float]:
    """The activities (m_E, m_I) of the balanced state to leading order in K
    (van Vreeswijk and Sompolinsky 1996, Eq. 3 of note 10):

        m_k = - sum_l (J^-1)_kl (J_l0 m0 - theta_l / sqrt(K)),

    with J the matrix of the strengths between the two populations.  Negative
    values are set to zero, as the source says.  ``theta_e`` and ``theta_i``
    are the thresholds in units of sqrt(K); the source's Eq. 3 uses 'roughly'
    the population-averaged thresholds.
    """
    det = j_ee * j_ii - j_ei * j_ie
    if det == 0:
        raise ValueError("the matrix of strengths between the populations has no inverse")
    root = math.sqrt(k)
    a, b = j_e0 * m0 - theta_e / root, j_i0 * m0 - theta_i / root
    m_e = -(j_ii * a - j_ei * b) / det
    m_i = -(-j_ie * a + j_ee * b) / det
    return max(m_e, 0.0), max(m_i, 0.0)


def balanced_gaussian_rates(m0: float, k: float, j_e0: float, j_i0: float, j_ee: float, j_ie: float,
                            j_ei: float, j_ii: float, theta_e: float, theta_i: float,
                            threshold_spread: float) -> tuple[float, float]:
    """The stationary activities (m_E, m_I) at finite K when the input of a
    unit of population k is Gaussian with the mean and variance of the
    source's Eqs. 1-2 (note 8),

        u_k = K (J_k0 m0 + J_kE m_E + J_kI m_I),   s_k^2 = K (J_kE^2 m_E + J_kI^2 m_I),

    and its threshold is uniform between theta_k sqrt(K) and (theta_k + D) sqrt(K):
    m_k is the probability that the input exceeds the threshold.

    Own derivation from Eqs. 1-2; the source prints only the leading order
    (Eq. 3, :func:`balanced_linear_rates`).  Returns (0, 0) when no solution
    with both activities positive is found.
    """
    root = math.sqrt(k)
    grid = (np.arange(64) + 0.5) / 64.0  # thresholds across the uniform spread
    rows = ((j_e0, j_ee, j_ei, theta_e), (j_i0, j_ie, j_ii, theta_i))

    def gap(m: np.ndarray) -> list[float]:
        m_e, m_i = float(min(max(m[0], 1e-12), 1.0)), float(min(max(m[1], 1e-12), 1.0))
        out = []
        for (j0, je, ji, theta), own in zip(rows, (m[0], m[1]), strict=True):
            mean = k * (j0 * m0 + je * m_e + ji * m_i)
            sd = math.sqrt(k * (je * je * m_e + ji * ji * m_i))
            above = 0.5 * erfc(((theta + threshold_spread * grid) * root - mean) / (sd * math.sqrt(2.0)))
            out.append(float(np.mean(above)) - float(own))
        return out

    lead = balanced_linear_rates(m0, k, j_e0, j_i0, j_ee, j_ie, j_ei, j_ii,
                                 theta_e + 0.5 * threshold_spread, theta_i + 0.5 * threshold_spread)
    for start in (lead, (m0, m0), (0.5 * m0, 0.5 * m0), (2.0 * m0, 2.0 * m0), (0.3, 0.3)):
        if min(start) <= 0:
            continue
        sol, _info, status, _msg = fsolve(gap, np.asarray(start, np.float64), full_output=True)
        if status == 1 and 1e-9 < sol[0] <= 1.0 and 1e-9 < sol[1] <= 1.0 and max(map(abs, gap(sol))) < 1e-8:
            return float(sol[0]), float(sol[1])
    return 0.0, 0.0


# --------------------------------------------------------------- Brunel 2000
def brunel_threshold_rate(psp_amplitude: float, c_excitatory: float, membrane_time: float = 20.0,
                          threshold: float = 20.0) -> float:
    """nu_thr = theta / (J C_E tau) in Hz (times in ms, potentials in mV): the
    rate of each external synapse at which the mean input alone brings a
    neuron to the threshold (Brunel 2000, Section 2)."""
    return 1000.0 * threshold / (psp_amplitude * c_excitatory * membrane_time)


def _brunel_response(nu: float, nu_ext: float, g: float, j: float, ce: float, gamma: float, tau: float,
                     theta: float, reset: float, refractory: float) -> float:
    """The right-hand side of Eq. 21 as a rate (per ms) for a network firing at ``nu`` (per ms)."""
    mu = ce * j * tau * (nu_ext + nu * (1.0 - g * gamma))
    sigma = math.sqrt(ce * j * j * tau * (nu_ext + nu * (1.0 + g * g * gamma)))
    if sigma == 0:
        return 0.0
    # exp(u^2) (1 + erf u) = erfcx(-u)
    integral = quad(lambda u: float(erfcx(-u)), (reset - mu) / sigma, (theta - mu) / sigma, limit=200)[0]
    return 1.0 / (refractory + tau * math.sqrt(math.pi) * integral)


def brunel_stationary_rates(relative_inhibition: float, external_rate_ratio: float,
                            psp_amplitude: float = 0.1, c_excitatory: float = 1000.0,
                            gamma: float = 0.25, membrane_time: float = 20.0, threshold: float = 20.0,
                            reset_potential: float = 10.0, refractory_time: float = 2.0) -> tuple[float, ...]:
    """The stationary firing rates nu_0 in Hz of model A of Brunel (2000): all
    solutions of the self-consistent Eqs. 20-21,

        mu = C_E J tau (nu_ext + nu_0 (1 - g gamma)),
        sigma^2 = C_E J^2 tau (nu_ext + nu_0 (1 + g^2 gamma)),
        1 / nu_0 = tau_rp + tau sqrt(pi) int_{(V_r - mu)/sigma}^{(theta - mu)/sigma} e^{u^2} (1 + erf u) du,

    in increasing order.  ``gamma`` is C_I / C_E and ``external_rate_ratio``
    is nu_ext / nu_thr.  One solution in most of the plane; three where an
    almost quiescent, an unstable and an active state coexist (Fig. 1A).
    Rates below 0.001 Hz are not looked for.
    """
    j, ce, tau = psp_amplitude, c_excitatory, membrane_time
    nu_ext = external_rate_ratio * threshold / (j * ce * tau)
    args = (nu_ext, relative_inhibition, j, ce, gamma, tau, threshold, reset_potential, refractory_time)

    def gap(nu: float) -> float:
        return _brunel_response(nu, *args) - nu

    top = 1.0 / refractory_time if refractory_time > 0 else 10.0
    grid = np.concatenate([np.geomspace(1e-6, 1e-3, 40), np.linspace(1e-3, top, 600)[1:]])
    values = [gap(float(x)) for x in grid]
    roots = []
    for lo, hi, f_lo, f_hi in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True):
        if f_lo == 0:
            roots.append(float(lo))
        elif f_lo * f_hi < 0:
            roots.append(float(brentq(gap, float(lo), float(hi), xtol=1e-12)))
    return tuple(1000.0 * r for r in roots)


def brunel_rate_estimate(relative_inhibition: float, external_rate_ratio: float, psp_amplitude: float = 0.1,
                         c_excitatory: float = 1000.0, gamma: float = 0.25, membrane_time: float = 20.0,
                         threshold: float = 20.0, reset_potential: float = 10.0,
                         refractory_time: float = 2.0) -> float:
    """The source's simple estimates of the stationary rate for large C_E, in Hz.

    Excitation dominates (g gamma < 1): close to saturation,
    nu_0 = (1 / tau_rp) [1 - (theta - V_r) / (C_E J (1 - g gamma))]   (Eq. 23).
    Inhibition dominates (g gamma > 1): the recurrent input cancels the excess
    of the external input over the threshold,
    nu_0 = (nu_ext - nu_thr) / (g gamma - 1)   (Eq. 24), zero below nu_thr.
    """
    balance = relative_inhibition * gamma
    if balance == 1:
        raise ValueError("the estimates do not hold at the balanced point g gamma = 1")
    if balance < 1:
        return 1000.0 / refractory_time * (
            1.0 - (threshold - reset_potential) / (c_excitatory * psp_amplitude * (1.0 - balance)))
    nu_thr = brunel_threshold_rate(psp_amplitude, c_excitatory, membrane_time, threshold)
    return max(external_rate_ratio - 1.0, 0.0) * nu_thr / (balance - 1.0)
