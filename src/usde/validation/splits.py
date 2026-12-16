"""Train / validation / test splits.

Three kinds are offered because they answer different questions:

* ``random``: a seeded permutation. Measures interpolation error on rows like the
  training rows.
* ``blocked``: contiguous blocks in row order (time order for a time series): train,
  then validation, then test. Measures forecasting error and keeps autocorrelated
  neighbours from leaking between the sets.
* ``extrapolate``: the rows with the top 20 % of one input's ``values`` form the test
  set; the rest are split randomly 75/25 into train and validation (60/20/20 overall).
  Measures how an equation behaves beyond the range it was fitted on.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
SplitName = Literal["random", "blocked", "extrapolate"]


def split_indices(
    n: int,
    kind: SplitName,
    seed: int = 0,
    values: NDArray[np.float64] | None = None,
    fractions: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> tuple[IntArray, IntArray, IntArray]:
    """Row indices ``(train, validation, test)`` for ``n`` rows.

    Every index in ``range(n)`` appears in exactly one of the three arrays. Each array
    is sorted, so row order (time order) is preserved inside a set. For
    ``kind="extrapolate"``, ``values`` (one input, length ``n``) is required and the
    test set is the rows with the largest ``fractions[2]`` share of it (ties broken
    by row order, so the split is deterministic).
    """
    if n < 3:
        raise ValueError("at least three rows are needed for a three-way split")
    f = np.asarray(fractions, dtype=float)
    if f.shape != (3,) or np.any(f <= 0) or not np.isclose(f.sum(), 1.0):
        raise ValueError("fractions must be three positive numbers summing to 1")
    n_test = max(1, round(n * f[2]))
    n_val = max(1, round(n * f[1]))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"{n} rows are too few for the split fractions {tuple(fractions)}")
    rng = np.random.default_rng(seed)

    if kind == "random":
        perm = rng.permutation(n)
        tr, va, te = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
    elif kind == "blocked":
        idx = np.arange(n)
        tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]
    elif kind == "extrapolate":
        if values is None:
            raise ValueError("an extrapolation split needs the values of one input")
        v = np.asarray(values, dtype=float)
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError("extrapolation values must be n finite numbers")
        order = np.lexsort((np.arange(n), v))  # ascending value, ties by row order
        te = order[n - n_test:]
        rest = order[: n - n_test]
        perm = rest[rng.permutation(rest.size)]
        # the remaining rows are split train : validation in the ratio of the fractions
        n_tr = round(rest.size * f[0] / (f[0] + f[1]))
        n_tr = min(max(n_tr, 1), rest.size - 1)
        tr, va = perm[:n_tr], perm[n_tr:]
    else:
        raise ValueError(f"unknown split kind {kind!r}")
    return (np.sort(tr).astype(np.int64), np.sort(va).astype(np.int64), np.sort(te).astype(np.int64))
