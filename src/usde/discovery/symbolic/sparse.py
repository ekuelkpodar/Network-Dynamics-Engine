"""Sparse backend: sequentially thresholded least squares (STLSQ) over a library of terms.

The target is written as a linear combination of candidate terms (the *library*):
``1, x, x**2, x**3, log x (x > 0), 1/x (x != 0), x_i*x_j``. STLSQ fits all
coefficients, sets those below a threshold to zero, refits the rest, and repeats.
Columns are standardised (and the target scaled) first, so one threshold means the
same for every term. Each threshold on ``numpy.geomspace(1e-4, 1e2, 80)`` gives a
*support* (a set of terms); each distinct support is refitted by ordinary least
squares on the unstandardised columns and becomes one candidate.

:func:`stlsq` is the reusable core (the dynamics engines use it for ``dx/dt = f(x)``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ...expressions import Binary, Const, Expr, Unary, Var, sum_of
from .common import Candidate, predict

FloatArray = NDArray[np.float64]

THRESHOLDS: FloatArray = np.geomspace(1e-4, 1e2, 80)


def stlsq(theta: FloatArray, y: FloatArray, threshold: float, max_iter: int = 20,
          ridge: float = 0.0) -> FloatArray:
    """Sequentially thresholded least squares (Brunton, Proctor & Kutz 2016).

    Solves ``theta @ coef ~ y`` (ridge-regularised with weight ``ridge``), zeroes every
    coefficient with ``|coef| < threshold``, refits the remaining columns, and repeats
    until the support stops changing or ``max_iter`` iterations. Returns ``coef``
    (zeros off the support). ``y`` may be a vector or an ``(n, m)`` matrix of targets
    fitted column by column.
    """
    theta = np.asarray(theta, dtype=float)
    y2 = np.asarray(y, dtype=float)
    vec = y2.ndim == 1
    if vec:
        y2 = y2[:, None]
    k = theta.shape[1]

    def solve(cols: NDArray[np.bool_], target: FloatArray) -> FloatArray:
        out = np.zeros(k)
        if not cols.any():
            return out
        a = theta[:, cols]
        if ridge > 0:
            lhs = a.T @ a + ridge * np.eye(a.shape[1])
            out[cols] = np.linalg.solve(lhs, a.T @ target)
        else:
            out[cols] = np.linalg.lstsq(a, target, rcond=None)[0]
        return out

    coef = np.zeros((k, y2.shape[1]))
    for j in range(y2.shape[1]):
        c = solve(np.ones(k, dtype=bool), y2[:, j])
        support = np.abs(c) >= threshold
        for _ in range(max_iter):
            c = solve(support, y2[:, j])
            new = np.abs(c) >= threshold
            if np.array_equal(new, support):
                break
            support = new
        c[~support] = 0.0
        coef[:, j] = c
    return coef[:, 0] if vec else coef


def build_library(inputs: Sequence[str], positive: set[str], nonzero: set[str]
                  ) -> list[tuple[str, Expr]]:
    """The library terms (without the constant), as ``(label, expression)`` pairs."""
    lib: list[tuple[str, Expr]] = []
    for n in inputs:
        x = Var(n)
        lib.append((n, x))
        lib.append((f"{n}^2", Binary("pow", x, Const(2.0, True))))
        lib.append((f"{n}^3", Binary("pow", x, Const(3.0, True))))
        if n in positive:
            lib.append((f"log({n})", Unary("log", x)))
        if n in nonzero:
            lib.append((f"1/{n}", Unary("inv", x)))
    for i, a in enumerate(inputs):
        for b in inputs[i + 1:]:
            lib.append((f"{a}*{b}", Binary("mul", Var(a), Var(b))))
    return lib


def fit_sparse(env: Mapping[str, FloatArray], y: FloatArray, inputs: Sequence[str],
               positive: set[str], nonzero: set[str],
               thresholds: FloatArray = THRESHOLDS,
               check: Callable[[], None] = lambda: None) -> list[Candidate]:
    """One candidate per distinct STLSQ support over ``thresholds``.

    The constant term is always included (it is the mean after standardising, so it
    is never thresholded); pruning in the engine may remove it later.
    """
    lib = build_library(inputs, positive, nonzero)
    if not lib:
        return []
    with np.errstate(all="ignore"):
        raw = np.column_stack([predict(e, env, y.size) for _, e in lib])
    keep = np.all(np.isfinite(raw), axis=0) & (np.std(raw, axis=0) > 0)
    lib = [t for t, k in zip(lib, keep, strict=True) if k]
    raw = raw[:, keep]
    if not lib:
        return []
    mu, sd = raw.mean(axis=0), raw.std(axis=0)
    z = (raw - mu) / sd
    ysd = float(np.std(y)) or 1.0
    yz = (y - y.mean()) / ysd

    seen: set[tuple[int, ...]] = set()
    out: list[Candidate] = []
    for t in thresholds:
        check()
        coef = stlsq(z, yz, float(t))
        support = tuple(int(i) for i in np.flatnonzero(coef))
        if support in seen:
            continue
        seen.add(support)
        a = np.column_stack([np.ones_like(y)] + [raw[:, i] for i in support])
        c = np.linalg.lstsq(a, y, rcond=None)[0]
        if not np.all(np.isfinite(c)):
            continue
        parts: list[Expr] = [Const(float(c[0]), False)]
        parts += [Binary("mul", Const(float(c[j + 1]), False), lib[i][1]) for j, i in enumerate(support)]
        label = " + ".join(["1"] + [lib[i][0] for i in support])
        out.append(Candidate(sum_of(parts), "sparse", f"support {{{label}}} at threshold {t:.3g}"))
    return out
