"""Exact results and published values for the majority-vote model with noise
(PM-108).

Source: M. J. de Oliveira, "Isotropic majority-vote model on a square
lattice", J. Stat. Phys. 66, 273-281 (1992).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["majority_vote_flip_probability", "majority_vote_moments",
           "majority_vote_square_lattice_estimates", "majority_vote_stationary_distribution"]

#: the stationary distribution is found by solving a linear system over all 2^N configurations
_MAX_NODES = 12


def majority_vote_flip_probability(own: int, neighbour_sum: float, q: float) -> float:
    """Eq. 1 of the source: w = (1/2) [1 - (1 - 2q) σ S(Σ)], the probability that
    a chosen spin σ = ``own`` (+1 or -1) flips when its neighbours' spins sum to
    ``neighbour_sum``; S is the sign, with S(0) = 0."""
    if own not in (-1, 1):
        raise ValueError("own must be +1 or -1")
    return 0.5 * (1.0 - (1.0 - 2.0 * q) * own * float(np.sign(neighbour_sum)))


def majority_vote_stationary_distribution(graph: Any, q: float) -> NDArray[np.float64]:
    """The stationary probability of every configuration of the majority-vote
    model on a small undirected network (at most 12 nodes), for 0 < q < 1.

    Configuration number c has node i at +1 when bit i of c is set.  One
    elementary step picks a node uniformly and flips it with the probability
    of Eq. 1.  For 0 < q < 1 every flip has positive probability, so the chain
    is irreducible and the stationary distribution is unique; it is returned
    as the solution of π P = π, Σ π = 1.
    """
    n = int(graph.n_nodes)
    if not 1 <= n <= _MAX_NODES:
        raise ValueError(f"the exact stationary distribution is computed for 1 to {_MAX_NODES} nodes")
    if not 0.0 < q < 1.0:
        raise ValueError("q must lie strictly between 0 and 1 (otherwise the stationary state is not unique)")
    indptr, indices = np.asarray(graph.indptr), np.asarray(graph.indices)
    size = 1 << n
    p = np.zeros((size, size))
    for c in range(size):
        spin = [1 if c >> i & 1 else -1 for i in range(n)]
        for i in range(n):
            total = sum(spin[j] for j in indices[indptr[i]:indptr[i + 1]])
            w = majority_vote_flip_probability(spin[i], total, q) / n
            p[c, c ^ (1 << i)] += w
            p[c, c] += 1.0 / n - w
    a = p.T - np.eye(size)
    a[-1, :] = 1.0
    b = np.zeros(size)
    b[-1] = 1.0
    pi = np.linalg.solve(a, b)
    return np.asarray(np.clip(pi, 0.0, None) / np.clip(pi, 0.0, None).sum(), np.float64)


def majority_vote_moments(graph: Any, q: float) -> dict[str, float]:
    """Exact stationary values, on a small network, of the quantities of Eqs. 3-5
    of the source for m = (sum of spins)/N: the magnetization <|m|>, <m^2>,
    <m^4>, the susceptibility N (<m^2> - <|m|>^2) and the reduced fourth-order
    cumulant 1 - <m^4> / (3 <m^2>^2)."""
    n = int(graph.n_nodes)
    pi = majority_vote_stationary_distribution(graph, q)
    ups = np.array([bin(c).count("1") for c in range(pi.size)], np.float64)
    m = (2.0 * ups - n) / n
    m1, m2, m4 = (float(pi @ np.abs(m) ** k) for k in (1, 2, 4))
    return {"magnetization": m1, "m2": m2, "m4": m4, "susceptibility": n * (m2 - m1 * m1),
            "cumulant": 1.0 - m4 / (3.0 * m2 * m2)}


def majority_vote_square_lattice_estimates() -> dict[str, float]:
    """The values the source reports for the square lattice with four
    neighbours and periodic boundaries (Monte Carlo estimates with their
    errors, and two bounds quoted in its Sec. 1).

    ``magnetization_amplitude``: the magnetization at the critical noise is
    this number times L^(-beta_over_nu) (Fig. 8).
    """
    return {
        "critical_noise": 0.075, "critical_noise_error": 0.001,
        "cumulant_at_critical_noise": 0.61, "cumulant_error": 0.01,
        "nu": 0.99, "nu_error": 0.05,
        "gamma_over_nu": 1.73, "gamma_over_nu_error": 0.05,
        "beta_over_nu": 0.125, "beta_over_nu_error": 0.005,
        "magnetization_amplitude": 0.94, "magnetization_amplitude_error": 0.01,
        "unique_stationary_state_above": 0.25,
        "pair_approximation_critical_noise": 5.0 / 37.0,
    }
