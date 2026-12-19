"""The hipster effect: anti-conformists with delayed information (J. D.
Touboul, 'The hipster effect: when anti-conformists all look the same',
Discrete Contin. Dyn. Syst. B 24 (2019); results for PM-448).

With a share q of anti-conformists in a population whose members all feel
the same trend after a delay tau, the large-population limit of Section
2.1 is the delayed differential equation

    z'(t) = -2 [ z(t) + (2q - 1) tanh(beta J z(t - tau)) ],

for the mean choice z, and the mean choice of each type obeys
rho_eps'(t) = -2 [rho_eps(t) - eps tanh(beta J z(t - tau))], with
eps = -1 for a hipster and +1 for a mainstream individual.  The
disordered state z = 0 loses stability through the dispersion relation
of Eq. 4, lambda = -2(1 + (2q-1) beta J exp(-lambda tau)).
"""

from __future__ import annotations

import math

__all__ = [
    "hipster_critical_beta",
    "hipster_critical_delay",
    "hipster_dispersion",
    "hipster_hopf_frequency",
]


def hipster_critical_beta(q: float, j_bar: float) -> float:
    """The pitchfork of the undelayed system: beta_c(q) = 1 / (J (1 - 2q)), for a minority of
    anti-conformists (q < 1/2).  Above it the disordered state loses stability."""
    if q >= 0.5:
        raise ValueError("with a majority of anti-conformists the undelayed disordered state is "
                         "always stable, so there is no critical beta")
    return 1.0 / (j_bar * (1.0 - 2.0 * q))


def hipster_dispersion(lam: complex, q: float, beta: float, j_bar: float, tau: float) -> complex:
    """Eq. 4 as a residual: lambda + 2(1 + (2q-1) beta J exp(-lambda tau)), zero at an eigenvalue."""
    return lam + 2.0 * (1.0 + (2.0 * q - 1.0) * beta * j_bar * complex(math.e) ** (-lam * tau))


def hipster_hopf_frequency(q: float, beta: float, j_bar: float) -> float:
    """The frequency at the delay-induced Hopf bifurcation, omega = 2 sqrt(L^2 - 1) with
    L = (2q - 1) beta J; a bifurcation needs L > 1, so a majority of anti-conformists."""
    strength = (2.0 * q - 1.0) * beta * j_bar
    if strength <= 1.0:
        raise ValueError("a delay-induced Hopf bifurcation needs (2q - 1) beta J > 1")
    return 2.0 * math.sqrt(strength * strength - 1.0)


def hipster_critical_delay(q: float, beta: float, j_bar: float, k: int = 0) -> float:
    """Eq. 5: tau = (pi - arctan(sqrt(L^2 - 1)) + 2 k pi) / (2 sqrt(L^2 - 1)) with L = (2q-1) beta J.
    The smallest of these (k = 0) is the largest delay at which the disordered state is still
    stable."""
    omega = hipster_hopf_frequency(q, beta, j_bar)
    return (math.pi - math.atan(omega / 2.0) + 2.0 * k * math.pi) / omega
