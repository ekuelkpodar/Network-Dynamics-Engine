"""Results for self-healing distribution networks (PM-394).

W. Quattrociocchi, G. Caldarelli and A. Scala, 'Self-healing networks:
redundancy and structure', PLoS ONE 9 (2014) e87986.  Before healing, a
node of a spanning tree is served exactly when none of the links on its
path to the source has failed, so for k failures drawn uniformly from the
M = N - 1 tree links the expected served fraction depends only on the
nodes' depths in the tree.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln

__all__ = ["healing_redundancy", "n_minus_k_cases", "unhealed_service"]


def unhealed_service(depths: ArrayLike, k: int) -> float:
    """Expected fraction of served nodes after k uniformly random failures of the
    links of a spanning tree, before any healing: the mean over nodes of
    C(M - d, k) / C(M, k), with d a node's depth and M = N - 1 the tree's links."""
    d = np.asarray(depths, dtype=np.float64)
    m = float(d.size - 1)
    if k < 0 or k > m:
        raise ValueError("the number of failures must lie between 0 and N - 1")
    ok = d <= m - k
    logp = np.full(d.size, -np.inf)
    dd = d[ok]
    logp[ok] = (gammaln(m - dd + 1.0) - gammaln(m - dd - k + 1.0)
                - gammaln(m + 1.0) + gammaln(m - k + 1.0))
    return float(np.mean(np.exp(logp)))


def n_minus_k_cases(n: int, k: int) -> int:
    """N!/(N - k)!, the number of ordered k-failure cases an N - k robustness check
    has to visit (the source's argument for sampling failures instead)."""
    return math.perm(n, k)


def healing_redundancy(dormant: int, links: int, nodes: int) -> float:
    """r = |E_D| / (|E| - (|V| - 1)), the share of the non-tree links kept as backups."""
    spare = links - (nodes - 1)
    if spare <= 0:
        raise ValueError("a tree has no links to spare")
    return dormant / spare
