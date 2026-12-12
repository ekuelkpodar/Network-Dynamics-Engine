"""Immunization: acquaintance immunization.

Source: Cohen, Havlin, ben-Avraham, "Efficient immunization strategies for
computer networks and populations", Phys. Rev. Lett. 91, 247901 (2003)
(doi:10.1103/PhysRevLett.91.247901); read in full from the authors' preprint
of the same paper, arXiv:cond-mat/0207387v3.

The strategy (p. 1): pick a random fraction p of the N nodes, ask each for a
random acquaintance (neighbour) and immunize the acquaintance, not the node
that was asked.  Nodes are asked independently, so a node may be asked more
than once and p may exceed 1 (Eq. 3 treats the N p requests as independent
draws); the fraction f of nodes actually immunized is at most 1.  A node of
degree k is named with probability proportional to k, which is why hubs are
immunized without anyone knowing the degrees.

The paper's analytic results for networks without degree correlations
(Eqs. 3, 7, 8) are in :func:`acquaintance_immunization_threshold` and
:func:`acquaintance_immunized_fraction`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from ..engines import structural
from ..engines.stepped import generator
from ..substrates.static import StaticGraph


@dataclass(frozen=True)
class ImmunizationResult:
    """Outcome of an immunization strategy on a graph."""

    strategy: str
    immunized: NDArray[np.int64]  #: sorted node indices
    n_nodes: int
    n_requests: int  #: nodes asked for an acquaintance (0 for random immunization)
    seed: int

    @property
    def fraction(self) -> float:
        """Fraction f of all nodes that are immunized."""
        return self.immunized.size / self.n_nodes

    def susceptible(self) -> NDArray[np.bool_]:
        """Boolean mask of the nodes left unprotected."""
        mask = np.ones(self.n_nodes, np.bool_)
        mask[self.immunized] = False
        return mask


def _undirected(graph: StaticGraph) -> None:
    if graph.kind != "static" or graph.directed:
        raise ValueError("immunization strategies are defined here for undirected static graphs")


def acquaintance_immunization(
    graph: StaticGraph, p: float, *, referrals: int = 1, seed: int = 0,
) -> ImmunizationResult:
    """Immunize random acquaintances of randomly chosen nodes (Cohen et al. 2003).

    ``round(p * N)`` requests are made; each picks a node uniformly at random
    (with replacement) and names one of its neighbours uniformly at random.
    A node is immunized once it has been named at least ``referrals`` times:
    1 is the paper's main strategy, 2 its "double acquaintance" variant
    (p. 2, "acquaintances referred to by at least n nodes"; only n = 1 has
    been checked here against the paper's analytic threshold).  A request
    that lands on a node without neighbours names nobody.

    ``p`` has no default: it is the quantity the strategy is tuned with.
    """
    _undirected(graph)
    if p < 0:
        raise ValueError("p must be non-negative")
    if referrals < 1:
        raise ValueError("referrals must be at least 1")
    n = graph.n_nodes
    rng = generator(seed)
    n_requests = round(p * n)
    asked = rng.integers(0, n, size=n_requests)
    deg = graph.out_degree[asked]
    has = deg > 0
    pick = np.floor(rng.random(n_requests) * deg).astype(np.int64)
    named = graph.indices[graph.indptr[asked[has]] + pick[has]]
    counts = np.bincount(named, minlength=n)
    return ImmunizationResult("acquaintance", np.flatnonzero(counts >= referrals).astype(np.int64),
                              n, n_requests, seed)


def random_immunization(graph: StaticGraph, f: float, *, seed: int = 0) -> ImmunizationResult:
    """Immunize ``round(f * N)`` nodes chosen uniformly at random: the
    baseline the paper compares with."""
    _undirected(graph)
    if not 0 <= f <= 1:
        raise ValueError("f must lie in [0, 1]")
    n = graph.n_nodes
    rng = generator(seed)
    chosen = rng.choice(n, size=round(f * n), replace=False)
    return ImmunizationResult("random", np.sort(chosen).astype(np.int64), n, 0, seed)


def component_sizes(graph: StaticGraph, immunized: Any) -> NDArray[np.int64]:
    """Sizes, largest first, of the connected components formed by the nodes
    that are not immunized.  An epidemic that starts in a component cannot
    leave it, so the largest one bounds the largest possible outbreak.
    ``immunized`` is an :class:`ImmunizationResult` or an array of node indices.
    """
    _undirected(graph)
    nodes = immunized.immunized if isinstance(immunized, ImmunizationResult) else immunized
    alive = np.ones(graph.n_nodes, np.bool_)
    alive[np.asarray(nodes, np.int64)] = False
    _label, sizes = structural.components(graph.indptr, graph.indices, alive,
                                          np.zeros(graph.n_nodes, np.int64))
    return np.asarray(np.sort(sizes)[::-1], np.int64)


# -- the paper's analytic results ----------------------------------------------
def _distribution(degrees: Any) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Degree values k >= 1 and their probabilities P(k) from a graph, or from a
    ``(k, P(k))`` pair.  Nodes of degree 0 keep their share of the probability."""
    if isinstance(degrees, StaticGraph):
        counts = np.bincount(degrees.out_degree)
        k = np.flatnonzero(counts)
        pk = counts[k] / degrees.n_nodes
    else:
        k, pk = (np.asarray(a, np.float64) for a in degrees)
    keep = k >= 1
    return np.asarray(k[keep], np.float64), np.asarray(pk[keep], np.float64)


def _nu(k: NDArray[np.float64], pk: NDArray[np.float64], p: float) -> float:
    """nu_p = <exp(-p / k)> over the degree of a node reached by following a
    link, phi(k) = k P(k) / <k> (text below Eq. 3)."""
    phi = k * pk / np.sum(k * pk)
    return float(np.sum(phi * np.exp(-p / k)))


def acquaintance_immunized_fraction(degrees: Any, p: float) -> float:
    """Expected fraction of nodes immunized when a fraction ``p`` of nodes is
    asked: f = 1 - sum_k P(k) nu_p^k (Cohen et al. 2003, Eq. 8 at general p).

    ``degrees`` is a graph or a pair ``(k, P(k))``.  Assumes no degree
    correlations.
    """
    k, pk = _distribution(degrees)
    return float(np.sum(pk * (1.0 - _nu(k, pk, p) ** k)))


def acquaintance_immunization_threshold(
    degrees: Any, *, transmissibility: float = 1.0, p_max: float = 1e3,
) -> tuple[float, float]:
    """Critical ``(p_c, f_c)`` of acquaintance immunization on a network
    without degree correlations (Cohen et al. 2003, Eqs. 7 and 8).

    p_c solves  sum_k [P(k) k (k - 1) / <k>] nu_p^(k-2) exp(-2 p / k) = 1 / q
    with q = ``transmissibility`` (Eq. 9; q = 1 is Eq. 7, complete
    immunization: no giant component of unprotected nodes is left), and
    f_c = 1 - sum_k P(k) nu_pc^k is the fraction of nodes immunized there.
    Returns ``(0.0, 0.0)`` if the network is below its threshold without any
    immunization.  ``degrees`` is a graph or a pair ``(k, P(k))``.
    """
    if not 0 < transmissibility <= 1:
        raise ValueError("transmissibility must lie in (0, 1]")
    k, pk = _distribution(degrees)
    mean = float(np.sum(k * pk))

    def excess(p: float) -> float:
        nu = _nu(k, pk, p)
        total = np.sum(pk * k * (k - 1.0) / mean * nu ** (k - 2.0) * np.exp(-2.0 * p / k))
        return float(total) - 1.0 / transmissibility

    if excess(0.0) <= 0.0:
        return 0.0, 0.0
    if excess(p_max) > 0.0:
        raise ValueError("no threshold below p_max")
    p_c = float(brentq(excess, 0.0, p_max, xtol=1e-12))
    return p_c, acquaintance_immunized_fraction((k, pk), p_c)
