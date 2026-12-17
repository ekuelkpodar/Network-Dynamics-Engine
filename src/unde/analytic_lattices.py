"""Closed-form results for two morphogens that react in cells and diffuse
between them (PM-032; Turing 1952, 'The chemical basis of morphogenesis').

Section and equation numbers are those of the source.  The diffusion constants
mu and nu are per pair of neighbouring cells (the source's cell model, Sec. 6),
so lengths are in cell diameters.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["TURING_REACTIONS", "turing_case", "turing_chemical_wave", "turing_gamma",
           "turing_growth_rates", "turing_homogeneous_state", "turing_marginal_rates",
           "turing_reaction_rates", "turing_ring_rates"]

#: the reaction systems: the two numerical examples of Sec. 10 and the linear rates of Eq. 6.2
TURING_REACTIONS = ("example-1", "example-2", "linear")


def turing_gamma(t: float, gamma: float, start: float, peak: float, rate: float) -> float:
    """The evocator parameter gamma of the first example of Sec. 10 at time ``t``.

    With ``rate`` zero it is the constant ``gamma``.  Otherwise it rises from
    ``start`` at ``rate`` per unit of time until it reaches ``peak``, falls at
    the same rate to ``gamma`` and stays there (Sec. 10, (vi): 'allowed to
    increase at the rate of 2^-7 from the value -1/4 to +1/16 ... then allowed to
    decrease at the same rate to zero and then remained there').
    """
    if rate <= 0.0:
        return gamma
    t_peak = (peak - start) / rate
    if t <= t_peak:
        return start + rate * t
    return max(gamma, peak - rate * (t - t_peak))


def turing_reaction_rates(reactions: str, x: Any, y: Any, *, gamma: float = 0.0, beta: float = 12.0,
                          a: float = -2.0, b: float = -1.5625, c: float = 2.0, d: float = 1.5,
                          h: float = 1.0, k: float = 1.0) -> tuple[Any, Any]:
    """The rates f(X, Y) and g(X, Y) at which reactions produce the two morphogens.

    ``example-1``  f = (-7 X^2 - 50 X Y + 57 + 55 gamma) / 32 and
    g = (7 X^2 + 50 X Y - 2 Y - 55 - 55 gamma) / 32 (Sec. 10, p. 64).
    ``example-2``  f = (16 - X Y) / 16 and g = (X Y - Y - beta) / 16 (Sec. 10, p. 65).
    ``linear``  f = a (X - h) + b (Y - k) and g = c (X - h) + d (Y - k) (Eq. 6.2).

    The rule that keeps a concentration from becoming negative is not part of
    these functions.
    """
    if reactions == "example-1":
        return ((-7.0 * x * x - 50.0 * x * y + 57.0 + 55.0 * gamma) / 32.0,
                (7.0 * x * x + 50.0 * x * y - 2.0 * y - 55.0 - 55.0 * gamma) / 32.0)
    if reactions == "example-2":
        return (16.0 - x * y) / 16.0, (x * y - y - beta) / 16.0
    if reactions == "linear":
        return a * (x - h) + b * (y - k), c * (x - h) + d * (y - k)
    raise ValueError(f"reactions must be one of {TURING_REACTIONS}")


def turing_homogeneous_state(reactions: str, *, gamma: float = 0.0, beta: float = 12.0,
                             h: float = 1.0, k: float = 1.0) -> tuple[float, float]:
    """The concentrations (h, k) with f(h, k) = g(h, k) = 0: every cell alike, nothing changing.

    ``example-1``: adding f and g gives 2 - 2 Y = 0, so k = 1, and h is the
    positive root of 7 h^2 + 50 h = 57 + 55 gamma (h = 1 for gamma = 0, as on
    p. 64).  ``example-2``: h k = 16 and k = 16 - beta (p. 65).
    """
    if reactions == "example-1":
        inside = 2500.0 + 28.0 * (57.0 + 55.0 * gamma)
        root = (-50.0 + math.sqrt(inside)) / 14.0 if inside >= 0 else -1.0
        if root <= 0:
            raise ValueError("example-1 has no homogeneous state with positive concentrations for "
                             "gamma at or below -57/55")
        return root, 1.0
    if reactions == "example-2":
        if not beta < 16.0:
            raise ValueError("example-2 has a homogeneous state with positive concentrations only "
                             "for beta below 16")
        return 16.0 / (16.0 - beta), 16.0 - beta
    if reactions == "linear":
        return h, k
    raise ValueError(f"reactions must be one of {TURING_REACTIONS}")


def turing_marginal_rates(reactions: str, *, gamma: float = 0.0, beta: float = 12.0,
                          a: float = -2.0, b: float = -1.5625, c: float = 2.0,
                          d: float = 1.5) -> tuple[float, float, float, float]:
    """The marginal reaction rates (a, b, c, d) of Sec. 6: the derivatives of f
    and g with respect to X and Y at the homogeneous state.

    For ``example-1`` with gamma = 0 they are -2, -1.5625, 2 and 1.5 (p. 64).
    """
    if reactions == "linear":
        return a, b, c, d
    h, k = turing_homogeneous_state(reactions, gamma=gamma, beta=beta)
    if reactions == "example-1":
        return (-(14.0 * h + 50.0 * k) / 32.0, -50.0 * h / 32.0, (14.0 * h + 50.0 * k) / 32.0,
                (50.0 * h - 2.0) / 32.0)
    return -k / 16.0, -h / 16.0, k / 16.0, (h - 1.0) / 16.0


def turing_growth_rates(a: float, b: float, c: float, d: float, mu: float, nu: float,
                        eigenvalue: Any) -> NDArray[np.complex128]:
    """The two roots p, p' of (p - a + mu L)(p - d + nu L) = b c for every value
    L in ``eigenvalue``, as an array of shape (..., 2) with the root of larger
    real part first.

    A small departure from the homogeneous state that has the shape of an
    eigenvector of the network's Laplacian (degree matrix minus adjacency
    matrix) with eigenvalue L grows as exp(p t).  On a ring of N cells
    L = 4 sin^2(pi s / N) and this is Eq. 6.8.
    """
    lam = np.asarray(eigenvalue, np.float64)
    a1, d1 = a - mu * lam, d - nu * lam
    half = 0.5 * (a1 + d1)
    root = np.sqrt((0.25 * (a1 - d1) ** 2 + b * c).astype(np.complex128))
    return np.stack([half + root, half - root], axis=-1)


def turing_ring_rates(a: float, b: float, c: float, d: float, mu: float, nu: float,
                      cells: int) -> NDArray[np.complex128]:
    """The root p_s of Eq. 6.8 with the larger real part, for s = 0 .. cells - 1
    lobes on a ring of ``cells`` cells."""
    s = np.arange(cells)
    return np.asarray(turing_growth_rates(a, b, c, d, mu, nu,
                                          4.0 * np.sin(np.pi * s / cells) ** 2)[:, 0])


def turing_chemical_wave(a: float, b: float, c: float, d: float, mu: float,
                         nu: float) -> tuple[float, float, float]:
    """(I, U, wave-length) of the fastest-growing stationary wave in continuous
    tissue, Eq. 9.3: the instability I (its growth rate), the value U of
    (2 pi / wave-length)^2 and the 'chemical wave-length' 2 pi / sqrt(U).

    Needs b c < 0 and unequal diffusion constants (the source writes the
    formula for the first morphogen the faster one; with the second faster the
    two are interchanged); the result describes the waves only where the
    source's case (d) applies (:func:`turing_case`).  A
    ring of N cells has s lobes where 4 sin^2(pi s / N) is nearest U in growth
    rate, about N / wave-length for long waves.
    """
    if not b * c < 0:
        raise ValueError("Eq. 9.3 needs b c < 0")
    if mu == nu or mu < 0 or nu < 0 or mu * nu == 0:
        raise ValueError("Eq. 9.3 needs two positive, unequal diffusion constants")
    if mu < nu:  # the source assumes the first morphogen the faster: interchange the two
        a, d, mu, nu = d, a, nu, mu
    gm, bc = math.sqrt(mu * nu), math.sqrt(-b * c)
    instability = (d * mu - a * nu - 2.0 * gm * bc) / (mu - nu)
    u = (a - d + (mu + nu) / gm * bc) / (mu - nu)
    return instability, u, (2.0 * math.pi / math.sqrt(u) if u > 0 else math.inf)


def turing_case(a: float, b: float, c: float, d: float, mu: float, nu: float) -> tuple[str, float]:
    """Which of the source's cases (a) to (d) holds for two morphogens in
    continuous tissue (Secs. 8 and 9), and the largest growth rate.

    The growth rate of a wave with U = (2 pi / wave-length)^2 is the real part
    of Eq. 9.2.  Its largest value is found at U = 0, where the whole tissue
    moves together by drifting (case ``a``) or by oscillating (case ``b``), in
    the limit of large U, where neighbouring cells go opposite ways (case
    ``c``; only when one morphogen does not diffuse), or at the U of Eq. 9.3 in
    between (case ``d``: stationary waves of finite wave-length).  Returns the
    letter and that largest rate; the homogeneous state is unstable when the
    rate is positive.  This is computed from Eq. 9.2 itself, not from the
    inequalities printed in Sec. 9; for two diffusing morphogens it agrees with
    them (cases (a), (b) and Eqs. 9.4a, 9.4b).
    """
    if mu < 0 or nu < 0 or (mu == 0 and nu == 0):
        raise ValueError("needs diffusion constants that are not negative and not both zero")
    at_zero = turing_growth_rates(a, b, c, d, mu, nu, 0.0)[0]
    best, rate = ("a" if abs(at_zero.imag) == 0 else "b"), float(at_zero.real)
    if mu * nu == 0:
        far = d if nu == 0 else a  # the rate of the morphogen that stays in its cell
        if far > rate:
            best, rate = "c", float(far)
    elif b * c < 0 and mu != nu:
        instability, u, _ = turing_chemical_wave(a, b, c, d, mu, nu)
        if u > 0 and instability > rate:
            best, rate = "d", instability
    return best, rate
