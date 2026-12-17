"""Results of Gale and Shapley, 'College admissions and the stability of
marriage', Amer. Math. Monthly 69, 9-15 (1962), for PM-405
(deferred-acceptance rule).

Rankings are 0-based arrays: ``a_rank[i, j]`` is applicant i's rank of
college j (0 = first choice) and ``c_rank[j, i]`` college j's rank of
applicant i.  Brute-force enumeration of stable marriages is a check that
does not use the procedure.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
from numpy.typing import NDArray

__all__ = ["GS_EXAMPLE_1", "GS_EXAMPLE_TEN", "gs_blocking_pairs", "gs_example", "gs_stable_marriages",
           "gs_stage_bound"]

#: Example 1 (three men a, b, g and three women A, B, C): (man's rank of
#: woman, woman's rank of man), 1-based as printed.
GS_EXAMPLE_1 = (((1, 3), (2, 2), (3, 1)),
                ((3, 1), (1, 3), (2, 2)),
                ((2, 2), (3, 1), (1, 3)))
#: The example of Section 3 that 'requires ten iterations' (four men and women).
GS_EXAMPLE_TEN = (((1, 3), (2, 2), (3, 1), (4, 3)),
                  ((1, 4), (2, 3), (3, 2), (4, 4)),
                  ((3, 1), (1, 4), (2, 3), (4, 2)),
                  ((2, 2), (3, 1), (1, 4), (4, 1)))


def gs_example(table: tuple[tuple[tuple[int, int], ...], ...]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """A printed ranking matrix as 0-based (a_rank, c_rank)."""
    t = np.asarray(table, np.int64) - 1
    return t[:, :, 0].copy(), t[:, :, 1].T.copy()


def gs_stage_bound(n: int) -> int:
    """At most n^2 - 2n + 2 stages for n men and n women (Section 3)."""
    return n * n - 2 * n + 2


def gs_blocking_pairs(a_rank: NDArray[np.int64], c_rank: NDArray[np.int64], assigned: NDArray[np.int64],
                      quota: int) -> int:
    """Number of applicant-college pairs that would both rather be together
    (the source's instability), for an assignment (-1 = unassigned)."""
    n, m = a_rank.shape
    count = 0
    members = [np.flatnonzero(assigned == j) for j in range(m)]
    for i in range(n):
        for j in range(m):
            if assigned[i] == j:
                continue
            if assigned[i] >= 0 and a_rank[i, j] > a_rank[i, assigned[i]]:
                continue
            if len(members[j]) < quota or any(c_rank[j, i] < c_rank[j, k] for k in members[j]):
                count += 1
    return count


def gs_stable_marriages(a_rank: NDArray[np.int64], c_rank: NDArray[np.int64]) -> list[tuple[int, ...]]:
    """Every stable marriage (man i marries woman p[i]) of a square problem, by enumeration."""
    n = a_rank.shape[0]
    return [p for p in permutations(range(n))
            if gs_blocking_pairs(a_rank, c_rank, np.asarray(p, np.int64), 1) == 0]
