"""Exact results for Push-Sum (PM-294), block propagation (PM-295) and the
stable paths problem (PM-299).

Push-Sum (Kempe, Dobra, Gehrke 2003).  With contribution vectors v_i (row i
of a matrix that starts as the identity) and weights w_i = sum_j v_ij, the
potential is Phi = sum_ij (v_ij - w_i / n)^2 (Sec. 2.1), and under Uniform
Gossip E[Phi_{t+1} | Phi_t] = (1/2 - 1/(4n)) Phi_t.  (Lemma 2.3 of the source
prints 1/2 - 1/(2n); following its own proof the pairs of nodes that call
the same node enter with weight 1/4, not 1/2, which gives 1/(4n), and trying
every choice of targets on small networks confirms 1/(4n).)  Under
flooding with share matrix A the contributions after t rounds are the rows
of (A^T)^t (Sec. 2.3).

Block propagation (Decker, Wattenhofer 2013).  With P_b = 1 / (block
interval) the chance that the network finds a block in one unit of time and
f(t) the share of nodes that know a block t after it was found, the chance
that a competing block is found is 1 - (1 - P_b)^U with U the integral of
1 - f (Eq. 2).

Stable paths (Griffin, Shepherd, Wilfong 2002).  The stable assignments of
an instance, by trying all assignments (Sec. III).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "block_first_fork_probability",
    "block_fork_probability",
    "block_uninformed_time",
    "push_sum_flooding_contributions",
    "push_sum_potential",
    "push_sum_potential_factor",
    "stable_paths_solutions",
]


# ------------------------------------------------------------- PM-294
def push_sum_potential(contributions: Any) -> float:
    """Phi = sum_ij (v_ij - w_i / n)^2 for the n x n matrix of contributions
    (row i: what node i holds of every node's unit), w_i its row sums."""
    v = np.asarray(contributions, np.float64)
    n = v.shape[0]
    w = v.sum(axis=1)
    return float(((v - w[:, None] / n) ** 2).sum())


def push_sum_potential_factor(n: int) -> float:
    """The factor by which the potential shrinks per round of Uniform Gossip,
    in expectation: 1/2 - 1/(4n).  Lemma 2.3 of the source prints 1/2 - 1/(2n);
    see the module docstring.  Either is below the 1/2 its Theorem 2.1 uses."""
    return 0.5 - 0.25 / n


def push_sum_flooding_contributions(graph: Any, rounds: int) -> Floats:
    """The contributions after ``rounds`` rounds of flooding with equal shares
    1 / (d_i + 1): entry (i, j) is what node i holds of node j's unit, the
    (j, i) entry of the ``rounds``-th power of the share matrix."""
    import scipy.sparse as sp

    from .engines.e3_pushsum import flooding_matrix

    a = sp.csr_array(graph.to_scipy())
    a.sort_indices()
    share = flooding_matrix(a.indptr.astype(np.int64), a.indices.astype(np.int64))
    out: Floats = np.linalg.matrix_power(share, int(rounds)).T
    return out


# ------------------------------------------------------------- PM-295
def block_fork_probability(block_interval: float, uninformed_time: float) -> float:
    """Eq. 2: 1 - (1 - 1 / block_interval)^uninformed_time, the chance that a
    competing block is found while a block spreads; ``uninformed_time`` is the
    integral over time of the share of nodes that do not know the block yet.
    Both in the unit of time in which the chance of a block is 1 / block_interval."""
    return float(1.0 - (1.0 - 1.0 / block_interval) ** uninformed_time)


def block_uninformed_time(graph: Any, relay_delay: float) -> Floats:
    """For every node as the finder of a block: the integral over time of the
    share of nodes that have not received the block, when nothing competes
    with it.  A node at d links from the finder receives it after d x
    ``relay_delay``, so this is relay_delay x (mean distance from the finder,
    over all nodes, itself included).  Infinite for a finder that cannot
    reach every node."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path

    dist = shortest_path(sp.csr_array(graph.to_scipy()), unweighted=True, directed=False)
    out: Floats = float(relay_delay) * np.asarray(dist, np.float64).mean(axis=1)
    return out


def block_first_fork_probability(graph: Any, relay_delay: float, block_interval: float) -> float:
    """The exact chance that the first height of the chain gets a second
    block, when all nodes start on the same block: the first block's finder o
    is uniform, the other nodes keep finding blocks on the old head at rate
    1 / (n x block_interval) each until the first block reaches them, hence
    mean over o of 1 - exp(-U_o / block_interval), U_o from
    :func:`block_uninformed_time`.  (Eq. 2 with a continuous clock.)"""
    u = block_uninformed_time(graph, relay_delay)
    return float(np.mean(1.0 - np.exp(-u / float(block_interval))))


# ------------------------------------------------------------- PM-299
def stable_paths_solutions(instance: Any) -> list[dict[int, tuple[int, ...]]] | None:
    """All stable path assignments of an instance of the stable paths problem:
    the name of one of the source's instances, or a dictionary node -> its
    permitted paths, most preferred first.  ``None`` when there are too many
    assignments to try."""
    from .engines.e1_protocols import INSTANCES, stable_assignments

    permitted = INSTANCES[instance] if isinstance(instance, str) else instance
    return stable_assignments(permitted)
