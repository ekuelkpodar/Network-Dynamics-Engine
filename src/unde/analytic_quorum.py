"""Analytic results for the quorum-sensing model of PM-330
(J. D. Dockery and J. P. Keener, Bulletin of Mathematical Biology 63
(2001) 95-116).

The well-mixed model is the pair of Eqs. 20-21, or the one-variable
Eq. 22 obtained by setting R = A; both switch because the effective
decay d(rho) of Eq. 21 falls as the cells pack together.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq


def qs_decay(rho: float, delta: float, k_e: float, k_a: float) -> float:
    """Effective decay d(rho) of the autoinducer inside a cell (Eq. 21).

    d(rho) = k_A + (delta / rho) k_E (1 - rho) / (delta + k_E (1 - rho)):
    the second term is the loss to the extracellular space, and it falls
    away as the volume fraction rho rises, which is the switch.
    """
    if not 0 < rho <= 1:
        raise ValueError("the volume fraction of cells must lie in (0, 1]")
    if delta <= 0 or k_e < 0 or k_a < 0:
        raise ValueError("the conductance must be positive and the decay rates non-negative")
    outside = k_e * (1.0 - rho)
    return k_a + (delta / rho) * outside / (delta + outside)


def qs_production(autoinducer: float, v_a: float, k_half: float, a0: float) -> float:
    """Autocatalytic production F(A) = V_A A^2 / (K_A + A^2) + A_0 (Eq. 22)."""
    if k_half <= 0:
        raise ValueError("the half-saturation constant must be positive")
    return v_a * autoinducer ** 2 / (k_half + autoinducer ** 2) + a0


def qs_steady_states(v_a: float, k_half: float, a0: float, decay: float) -> list[float]:
    """Positive roots of F(A) = d A (Eq. 22), smallest first.

    One root means the switch has no second state to go to at this
    density; three mean the low and high states are both stable, with an
    unstable one between them.
    """
    if decay <= 0:
        raise ValueError("the decay rate must be positive")
    # - d A^3 + (V_A + A_0) A^2 - d K_A A + A_0 K_A = 0
    coeffs = [-decay, v_a + a0, -decay * k_half, a0 * k_half]
    roots = np.roots(coeffs)
    real = sorted(float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > 0)
    return real


def qs_is_bistable(v_a: float, k_half: float, a0: float, decay: float) -> bool:
    """Whether the well-mixed model has a low and a high state at this decay."""
    return len(qs_steady_states(v_a, k_half, a0, decay)) == 3


def qs_switch_densities(v_a: float, k_half: float, a0: float, delta: float, k_e: float,
                        k_a: float) -> tuple[float, float]:
    """The two densities between which the model is bistable.

    Returns (rho_low, rho_high): below rho_low only the low state
    exists, above rho_high only the high state does, and a colony that
    is growing switches up at rho_high while one that is thinning out
    switches back down at rho_low.
    """
    def count(rho: float) -> int:
        return len(qs_steady_states(v_a, k_half, a0, qs_decay(rho, delta, k_e, k_a)))

    grid = np.linspace(1e-4, 1.0, 2001)
    states = [count(float(r)) for r in grid]
    if 3 not in states:
        raise ValueError("these parameters are not bistable at any density")
    first = states.index(3)
    last = len(states) - 1 - states[::-1].index(3)

    def gap(rho: float) -> float:  # positive where there are three states
        return 1.0 if count(rho) == 3 else -1.0

    low = brentq(gap, float(grid[first - 1]), float(grid[first]), xtol=1e-10) if first > 0 else 0.0
    high = (brentq(gap, float(grid[last]), float(grid[last + 1]), xtol=1e-10)
            if last + 1 < len(grid) else 1.0)
    return float(low), float(high)


def qs_two_variable_steady_states(v_r: float, v_a: float, k_r: float, k_a: float, r0: float,
                                  a0: float, k_rate: float, decay: float,
                                  binding: float = 1.0) -> list[tuple[float, float]]:
    """Steady states (R, A) of the two-variable model (Eqs. 20-21).

    The complex is at quasi-steady state, P = ``binding`` R A (Eq. 17),
    so the R nullcline gives R for each A and the remaining equation is
    solved for A.
    """
    def r_of_a(a: float) -> float:
        def f(r: float) -> float:
            p = binding * r * a
            return float(v_r * p / (k_r + p) - k_rate * r + r0)
        return float(brentq(f, 1e-12, 1e6, xtol=1e-12))

    def balance(a: float) -> float:
        p = binding * r_of_a(a) * a
        return float(v_a * p / (k_a + p) + a0 - decay * a)

    grid = np.geomspace(1e-6, 500.0, 4001)
    values = [balance(float(a)) for a in grid]
    out: list[tuple[float, float]] = []
    for i in range(len(grid) - 1):
        if values[i] == 0.0 or values[i] * values[i + 1] < 0:
            root = brentq(balance, float(grid[i]), float(grid[i + 1]), xtol=1e-12)
            out.append((r_of_a(float(root)), float(root)))
    return out


def qs_external(internal: Sequence[float] | float, delta: float, k_e: float,
                rho: float) -> float:
    """Extracellular concentration a well-mixed colony settles at (Eq. 18).

    With E at quasi-steady state, (1 - rho)(k_E E) = delta (A - E), so
    E = delta A / (delta + k_E (1 - rho)), which is always below A.
    """
    a = float(np.mean(np.asarray(internal, dtype=np.float64)))
    return delta * a / (delta + k_e * (1.0 - rho))
