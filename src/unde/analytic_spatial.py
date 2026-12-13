"""Closed forms for the metapopulation reaction-diffusion process (PM-159;
equation numbers of Colizza, Pastor-Satorras, Vespignani 2007) and for lateral
inhibition by Delta-Notch signalling (PM-311; equation numbers of Collier,
Monk, Maini, Lewis 1996).  :mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq

__all__ = ["lateral_inhibition_feedback", "lateral_inhibition_growth_rate",
           "lateral_inhibition_homogeneous_state", "lateral_inhibition_network_mode",
           "lateral_inhibition_two_cell_states", "metapopulation_critical_density",
           "metapopulation_mean_field_active_share"]


# ---------------------------------------------------------------- PM-159
def metapopulation_critical_density(mu: float, beta: float, mean_degree: float | None = None,
                                    mean_squared_degree: float | None = None) -> float:
    """Mean-field density of particles above which B particles persist in a
    type I reaction.

    Without the degree moments: rho_c = mu / beta, the value for A particles
    that do not move, whatever the network.  With them: Eq. 6,
    rho_c = (<k>^2 / <k^2>) mu / beta, for A particles that move, on a network
    without degree correlations.  (For a type II reaction the density does not
    matter: B persists when beta / mu > 1.)
    """
    if not (mu >= 0 and beta > 0):
        raise ValueError("mu must not be negative and beta must be positive")
    if (mean_degree is None) != (mean_squared_degree is None):
        raise ValueError("give both degree moments or neither")
    if mean_degree is None or mean_squared_degree is None:
        return mu / beta
    if not (mean_degree > 0 and mean_squared_degree > 0):
        raise ValueError("the degree moments must be positive")
    return mean_degree ** 2 / mean_squared_degree * mu / beta


def metapopulation_mean_field_active_share(mu: float, beta: float, density: float | None = None) -> float:
    """Mean-field stationary share of the particles that are B.

    With a ``density``: type I reaction with A particles at rest, where the
    density of A is mu / beta in every node, so the share is
    1 - mu / (beta rho).  Without: type II reaction, 1 - mu / beta.  Zero below
    the threshold.  The simulated shares lie below these values, because the
    simulation converts an A particle with probability 1 - (1 - beta)^b, which
    is less than beta b.
    """
    if not (mu >= 0 and beta > 0):
        raise ValueError("mu must not be negative and beta must be positive")
    if density is None:
        return max(0.0, 1.0 - mu / beta)
    if not density > 0:
        raise ValueError("the density must be positive")
    return max(0.0, 1.0 - mu / (beta * density))


# ---------------------------------------------------------------- PM-311
def _f(x: float, a: float, k: float) -> float:
    return float(x ** k / (a + x ** k))


def _g(x: float, b: float, h: float) -> float:
    return float(1.0 / (1.0 + b * x ** h))


def lateral_inhibition_homogeneous_state(a: float = 0.01, b: float = 100.0, k: float = 2.0,
                                         h: float = 2.0) -> tuple[float, float]:
    """(n*, d*): the levels of Notch and Delta activity when all cells are
    alike, n* = f(g(n*)) and d* = g(n*), with the f and g of Eq. 4.  There is
    exactly one such state (Appendix A)."""
    from .engines.e4_spatial import homogeneous_state

    return homogeneous_state(float(a), float(b), float(k), float(h))


def lateral_inhibition_feedback(a: float = 0.01, b: float = 100.0, k: float = 2.0,
                                h: float = 2.0) -> float:
    """f'(d*) g'(n*) at the homogeneous state: the strength of the feedback
    (negative).  The homogeneous state of a line of cells is unstable when it
    is below -1 (Eq. 3), that of a hexagonal array when it is below -2
    (Appendix B)."""
    n0, d0 = lateral_inhibition_homogeneous_state(a, b, k, h)
    df = a * k * d0 ** (k - 1.0) / (a + d0 ** k) ** 2
    dg = -b * h * n0 ** (h - 1.0) / (1.0 + b * n0 ** h) ** 2
    return float(df * dg)


def lateral_inhibition_growth_rate(a: float = 0.01, b: float = 100.0, k: float = 2.0, h: float = 2.0,
                                   v: float = 1.0, mode: float = -1.0) -> float:
    """Growth rate of a small pattern on top of the homogeneous state:
    (1/2) [-(1 + v) + sqrt((1 - v)^2 + 4 v q f'g')], the larger eigenvalue of
    the linearised equations for a pattern that the averaging over neighbours
    multiplies by q = ``mode``.

    q = -1 is the alternating pattern on a line of cells (Appendix B, point 3:
    (1 - v)^2 - 4 v f'g' under the root); q = -1/2 the pattern of period three
    on a hexagonal array ((1 - v)^2 - 2 v f'g', before Eq. B.5).  Positive when
    q f'g' > 1.  Raises ``ValueError`` when the root is of a negative number
    (an oscillating, decaying mode).
    """
    if not v > 0:
        raise ValueError("v must be positive")
    inside = (1.0 - v) ** 2 + 4.0 * v * mode * lateral_inhibition_feedback(a, b, k, h)
    if inside < 0:
        raise ValueError("the mode oscillates: its growth rate is complex, with real part -(1 + v)/2")
    return 0.5 * (-(1.0 + v) + math.sqrt(inside))


def lateral_inhibition_two_cell_states(a: float = 0.01, b: float = 100.0, k: float = 2.0,
                                       h: float = 2.0, contacts: int = 1) -> tuple[float, float] | None:
    """Notch levels (low, high) of the patterned steady state of two cells in
    contact, or ``None`` when the cells can only end up alike.

    The levels are a pair x1 < x2 with x1 = F(x2) and x2 = F(x1), where
    F(x) = f(g(x) / contacts) (Appendix A, Eq. A.2, for ``contacts`` = 1: two
    cells that are each other's only neighbour).  With ``contacts`` = 2 each
    cell also borders on a cell without Delta, the two-cell line with zero
    boundary of Fig. 3.  When several such pairs exist the outermost is
    returned.
    """
    def step(x: float) -> float:
        return _f(_g(x, b, h) / contacts, a, k)

    def gap(x: float) -> float:
        return step(step(x)) - x

    same = float(brentq(lambda x: step(x) - x, 0.0, 1.0, xtol=1e-15, rtol=1e-14))
    # scan upwards from 0 for the first root of F(F(x)) = x below the homogeneous level
    grid = np.linspace(0.0, same, 20001)[:-1]
    values = np.array([gap(float(x)) for x in grid])
    change = np.flatnonzero(np.sign(values[:-1]) * np.sign(values[1:]) < 0)
    if gap(0.0) == 0.0:
        low = 0.0
    elif change.size:
        i = int(change[0])
        low = float(brentq(gap, float(grid[i]), float(grid[i + 1]), xtol=1e-15, rtol=1e-14))
    else:
        return None
    high = step(low)
    return (low, high) if high - low > 1e-9 else None


def lateral_inhibition_network_mode(graph: Any, contacts: int = 0) -> float:
    """The smallest eigenvalue q of the matrix that averages over neighbours
    (the adjacency matrix with row i divided by the contacts of cell i).

    The homogeneous state on this network is unstable when q f'g' > 1, f'g'
    being :func:`lateral_inhibition_feedback`: the source's Appendix B applied
    to a general network (own derivation; exact when every cell has the same
    number of contacts and the state is homogeneous).  q = -1 on a ring of even
    length and on any network that splits into two sets with links only between
    them; q = -1/2 on a hexagonal array with periodic boundaries whose side is a
    multiple of 3.
    """
    a = graph.to_scipy().toarray().astype(np.float64)
    degree = a.sum(axis=1)
    divisor = degree if contacts == 0 else np.full(degree.size, float(contacts))
    if np.any(divisor <= 0):
        raise ValueError("every cell needs at least one contact")
    # D^-1 A has the eigenvalues of the symmetric D^-1/2 A D^-1/2
    scale = 1.0 / np.sqrt(divisor)
    return float(np.linalg.eigvalsh(scale[:, None] * a * scale[None, :])[0])
