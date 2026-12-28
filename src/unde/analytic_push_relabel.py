"""Bounds of Goldberg and Tarjan, 'A new approach to the maximum-flow
problem' (J. ACM 35 (1988) 921-940), for PM-536, and an independent
maximum-flow value to check runs against."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import maximum_flow

__all__ = [
    "pr_fifo_nonsaturating_bound",
    "pr_fifo_pass_bound",
    "pr_label_bound",
    "pr_nonsaturating_bound",
    "pr_relabel_bound",
    "pr_saturating_bound",
    "reference_max_flow",
]


def pr_label_bound(n: int) -> int:
    """Lemma 3.7: every label stays at most 2n - 1."""
    return 2 * n - 1


def pr_relabel_bound(n: int) -> int:
    """Lemma 3.8: at most (2n - 1)(n - 2) relabelings in all."""
    return (2 * n - 1) * (n - 2)


def pr_saturating_bound(n: int, m: int) -> int:
    """Lemma 3.9 (proof): at most (2n - 1) m saturating pushes."""
    return (2 * n - 1) * m


def pr_nonsaturating_bound(n: int, m: int) -> int:
    """Lemma 3.10 (proof): at most (2n - 1) 2nm + (2n - 1)(n - 2) non-saturating pushes."""
    return (2 * n - 1) * 2 * n * m + (2 * n - 1) * (n - 2)


def pr_fifo_pass_bound(n: int) -> int:
    """Lemma 4.3: at most 4n^2 passes over the queue."""
    return 4 * n * n


def pr_fifo_nonsaturating_bound(n: int) -> int:
    """Corollary 4.4: at most 4n^3 non-saturating pushes in the FIFO algorithm."""
    return 4 * n ** 3


def reference_max_flow(n: int, tail: Any, head: Any, cap_forward: Any, cap_back: Any,
                       s: int, t: int) -> int:
    """Maximum-flow value from SciPy (Edmonds-Karp/Dinic), for integer capacities."""
    tail, head = np.asarray(tail), np.asarray(head)
    rows = np.concatenate([tail, head])
    cols = np.concatenate([head, tail])
    data = np.concatenate([np.asarray(cap_forward), np.asarray(cap_back)]).astype(np.int64)
    keep = data > 0
    mat = sp.csr_array((data[keep], (rows[keep], cols[keep])), shape=(n, n))
    return int(maximum_flow(mat, s, t).flow_value)
