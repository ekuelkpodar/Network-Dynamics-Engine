"""Results for Furfine's sequential default simulation (C. H. Furfine,
'Interbank exposures: quantifying the risk of contagion', BIS Working Papers
No. 70 (June 1999); J. Money Credit Bank. 35(1), 111-128 (2003); PM-419).

Exposures are a matrix X with X[i, j] what bank i has lent to bank j.  When
bank j fails, each creditor i loses theta * X[i, j] (theta, the loss rate:
0.4 after James (1991) or 0.05 after Continental Illinois, Sec. 2).  A bank
fails when its credit loss is greater than its tier 1 capital (Sec. 3);
failures are added round by round (the direct effect, then the second and
third rounds of Figs. 1-2), with losses on every bank failed so far.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["furfine_failures_by_loss_rate", "furfine_rounds", "furfine_significance"]


def furfine_significance(x: ArrayLike) -> NDArray[np.int64]:
    """Banks ordered from the most significant: the most federal funds
    borrowed from all other banks (Sec. 3), ties to the lower index."""
    owed = np.asarray(x, np.float64).sum(axis=0)
    return np.lexsort((np.arange(len(owed)), -owed)).astype(np.int64)


def furfine_rounds(x: ArrayLike, capital: ArrayLike, theta: float, initial: Iterable[int]) -> list[list[int]]:
    """The banks failing in each round: round 0 is the initial failure set;
    round k holds the banks whose loss theta * sum of X[i, j] over the banks
    j failed before round k is greater than their capital."""
    xm = np.asarray(x, np.float64)
    cap = np.asarray(capital, np.float64)
    n = len(cap)
    if xm.shape != (n, n) or not 0 <= theta <= 1:
        raise ValueError("X must be n by n and theta in [0, 1]")
    failed = np.zeros(n, np.bool_)
    first = sorted({int(i) for i in initial})
    failed[first] = True
    rounds = [first]
    while True:
        loss = theta * (xm[:, failed].sum(axis=1))
        new = np.flatnonzero(~failed & (loss > cap))
        if len(new) == 0:
            return rounds
        failed[new] = True
        rounds.append([int(i) for i in new])


def furfine_failures_by_loss_rate(x: ArrayLike, capital: ArrayLike, initial: Iterable[int],
                                  thetas: Iterable[float]) -> list[int]:
    """Number of banks failing after the initial set, for each loss rate (the
    top panels of Fig. 3)."""
    init = list(initial)
    return [sum(len(r) for r in furfine_rounds(x, capital, t, init)[1:]) for t in thetas]
