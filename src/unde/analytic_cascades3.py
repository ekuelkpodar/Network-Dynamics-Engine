"""Closed forms for the influence graph (PM-129) and for the infection with
random transmission delays (PM-016).

Imported into :mod:`unde.analytic`; kept in a module of its own.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import stats

__all__ = [
    "cascade_log_likelihood",
    "influence_criticality",
    "influence_expected_outages",
    "influence_matrix",
    "influence_uniform_size_tail",
    "poisson_branching_size_tail",
    "transmission_hazard",
    "transmission_survival",
]


# ------------------------------------------------------------------ PM-129
def influence_matrix(g: Any, rate: Any) -> NDArray[np.float64]:
    """H with h[i, j] = 1 - exp(-rate_i g[j|i]): the probability that j goes
    out in the generation after an outage of i (Hines, Dobson and Rezaei,
    Eq. 14).  ``g`` is the n x n array of influences (row i, column j: g[j|i])
    and ``rate`` the propagation rate, one number or one per component."""
    g = np.asarray(g, np.float64)
    lam = np.broadcast_to(np.asarray(rate, np.float64), (g.shape[0],))
    return np.asarray(-np.expm1(-lam[:, None] * g), np.float64)


def influence_expected_outages(p0: Any, h0: Any, h1: Any) -> NDArray[np.float64]:
    """a = p0 + p0 H0 (I - H1)^-1 (Eq. 20 of the same source): for every
    component, the estimated probability that it goes out at some point of a
    cascade whose initial outages have the probabilities ``p0``; the sum is
    the estimated cascade size.

    The source obtains it by adding the probabilities of all the ways a
    component can be reached (its Eq. 15), which counts a component every
    time it is marked; it is exact when no component can be reached twice (an
    influence graph that is a tree directed away from the initial outage) and
    an over-estimate otherwise.  Needs the largest absolute eigenvalue of H1
    to be below 1.
    """
    p0 = np.asarray(p0, np.float64)
    h0, h1 = np.asarray(h0, np.float64), np.asarray(h1, np.float64)
    if h1.size and float(np.abs(np.linalg.eigvals(h1)).max()) >= 1.0:
        raise ValueError("the sum over generations diverges: an eigenvalue of H1 is not below 1 in size")
    first = p0 @ h0
    return np.asarray(p0 + np.linalg.solve((np.eye(h1.shape[0]) - h1).T, first), np.float64)


def influence_criticality(p0: Any, h0: Any, h1: Any, component: int, share: float = 0.5) -> float:
    """alpha_j of the same source (Eqs. 21, 22 and 24): the fall of the
    estimated cascade size when the probabilities of reaching ``component``
    (its column of H0 and of H1) are lowered by the given ``share``; the
    source uses one half."""
    h0, h1 = np.array(h0, np.float64), np.array(h1, np.float64)
    before = influence_expected_outages(p0, h0, h1)
    h0[:, component] *= 1.0 - share
    h1[:, component] *= 1.0 - share
    return float((before - influence_expected_outages(p0, h0, h1)).sum())


def poisson_branching_size_tail(rate: float, size: int) -> float:
    """Probability that a branching process with Poisson(``rate``) offspring,
    started by one individual, has at least ``size`` individuals in total
    (``rate`` <= 1, so that the total is finite): one minus the sum of the
    Borel probabilities exp(-rate r) (rate r)^(r-1) / r! for r < size."""
    if not 0.0 < rate <= 1.0:
        raise ValueError("the rate must lie in (0, 1]")
    below = sum(math.exp(-rate * r + (r - 1) * math.log(rate * r) - math.lgamma(r + 1))
                for r in range(1, int(size)))
    return 1.0 - below


def influence_uniform_size_tail(n: int, first: float, later: float, initial: int, size: int,
                                trial: str = "one-component") -> float:
    """Exact probability that a cascade on the uniform influence graph has at
    least ``size`` outages in total.

    The uniform influence graph has ``n`` components, each influencing every
    other with g = 1 / (n - 1); ``initial`` components go out in generation 0;
    the propagation rate is ``first`` for generation 0 and ``later``
    afterwards.  With z parents in a generation, a component in service
    escapes all of them, independently of the other components, with
    probability exp(-rate z g) when a trial marks one component, and with
    probability (1 - g)^K when a trial tests every component, K being the
    parents' total number of trials, Poisson with mean (rate x z).  So with f
    components out so far the next generation is binomial among the n - f in
    service (mixed over K in the second case) and (f, z) is a Markov chain;
    the probability is computed by stepping it.  ``trial`` is
    ``one-component`` or ``every-component``, as in the rule.
    """
    if n < 2 or not 1 <= initial <= n or size < 1:
        raise ValueError("needs n >= 2, 1 <= initial <= n and size >= 1")
    if trial not in ("one-component", "every-component"):
        raise ValueError("trial must be 'one-component' or 'every-component'")
    if initial >= size:
        return 1.0
    g = 1.0 / (n - 1)
    reach = 0.0
    # mass[(f, z)]: probability of f outages so far, z of them in the newest generation
    mass: dict[tuple[int, int], float] = {(initial, initial): 1.0}
    generation = 0
    while mass:
        rate = first if generation == 0 else later
        nxt: dict[tuple[int, int], float] = {}
        for (f, z), weight in mass.items():
            mean = rate * z
            room = min(n - f + 1, size - f)  # next generations of 0 .. room-1 stay below `size`
            child = np.arange(room)
            if trial == "one-component":
                dist = stats.binom.pmf(child, n - f, -math.expm1(-mean * g))
            else:
                top = int(mean + 12.0 * math.sqrt(mean + 1.0) + 30.0)
                k = np.arange(top + 1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    hit = np.where(k == 0, 0.0, -np.expm1(k * np.log1p(-g)))  # 1 - (1 - g)^K
                dist = stats.poisson.pmf(k, mean) @ stats.binom.pmf(child[None, :], n - f, hit[:, None])
            reach += weight * max(0.0, 1.0 - float(dist.sum()))
            for c in range(1, room):
                if dist[c] > 0.0:
                    key = (f + c, c)
                    nxt[key] = nxt.get(key, 0.0) + weight * float(dist[c])
        mass = {key: w for key, w in nxt.items() if w > 1e-18}
        generation += 1
    return reach


# ------------------------------------------------------------------ PM-016
def transmission_survival(kind: str, rate: Any, delay: Any, delta: float = 1.0) -> NDArray[np.float64]:
    """S(delay): the probability that a link with the given rate has not
    transmitted ``delay`` after its source was infected (Gomez-Rodriguez,
    Balduzzi and Schölkopf, Table 1): exp(-a d) for ``exponential``,
    (d / delta)^(-a) for d > delta (1 before) for ``power-law``,
    exp(-a d^2 / 2) for ``rayleigh``; 1 for d <= 0."""
    a, d = np.broadcast_arrays(np.asarray(rate, np.float64), np.asarray(delay, np.float64))
    d = np.maximum(d, 0.0)
    if kind == "exponential":
        out = np.exp(-a * d)
    elif kind == "power-law":
        out = np.where(d > delta, np.maximum(d, delta) / delta, 1.0) ** (-a)
    elif kind == "rayleigh":
        out = np.exp(-0.5 * a * d * d)
    else:
        raise ValueError(f"unknown transmission model {kind!r}")
    return np.asarray(out, np.float64)


def transmission_hazard(kind: str, rate: Any, delay: Any, delta: float = 1.0) -> NDArray[np.float64]:
    """H(delay) = density / survival of the same table: a for ``exponential``,
    a / d for d > delta (0 before) for ``power-law``, a d for ``rayleigh``;
    0 for d <= 0."""
    a, d = np.broadcast_arrays(np.asarray(rate, np.float64), np.asarray(delay, np.float64))
    if kind == "exponential":
        out = np.where(d > 0, a, 0.0)
    elif kind == "power-law":
        out = np.where(d > delta, a / np.where(d > delta, d, 1.0), 0.0)
    elif kind == "rayleigh":
        out = np.where(d > 0, a * d, 0.0)
    else:
        raise ValueError(f"unknown transmission model {kind!r}")
    return np.asarray(out, np.float64)


def cascade_log_likelihood(kind: str, rates: Any, times: Any, horizon: float, delta: float = 1.0) -> float:
    """Logarithm of the likelihood of one observed cascade (Eq. 7 of the same
    source: the three terms Psi_1, Psi_2 and Psi_3 of its Eq. 10 for one
    cascade).

    ``rates`` is the n x n array of transmission rates (row j, column i: the
    link j -> i; 0 for no link), ``times`` the infection time of every node
    (not-a-number, or a time after ``horizon``, for a node not infected in the
    observation window).  Nodes with the earliest time are the roots; their
    own infection is given and adds no term.  Minus infinity if an infected
    node that is not a root has no earlier infected in-neighbour able to
    infect it at that time.
    """
    a = np.asarray(rates, np.float64)
    t = np.asarray(times, np.float64)
    seen = np.isfinite(t) & (t <= horizon)
    if not seen.any():
        return 0.0
    start = float(t[seen].min())
    total = 0.0
    with np.errstate(divide="ignore"):
        for i in np.flatnonzero(~seen):  # Psi_1: survival to the horizon
            js = np.flatnonzero(seen)
            total += float(np.log(transmission_survival(kind, a[js, i], horizon - t[js], delta)).sum())
        for i in np.flatnonzero(seen):
            if t[i] == start:
                continue
            js = np.flatnonzero(seen & (t < t[i]))
            gap = t[i] - t[js]
            total += float(np.log(transmission_survival(kind, a[js, i], gap, delta)).sum())  # Psi_2
            total += float(np.log(transmission_hazard(kind, a[js, i], gap, delta).sum()))  # Psi_3
    return total
