"""Built-in sparse regression for ``dx/dt = Theta(x) C`` and the support refinement both backends share.

**Scaling.** Every library column is divided by its root mean square on the training
block and every state's derivative by its standard deviation. A threshold ``lam`` then
means: a term is dropped when its typical contribution (|coefficient| x RMS of the
term) is below ``lam`` times the spread of the derivative. The same scaling is used
for PySINDy (see :mod:`.sindy_backend`).

**Path.** :func:`stlsq_path` runs STLSQ (:func:`usde.discovery.symbolic.sparse.stlsq`,
ridge weight :data:`RIDGE` per row, the equivalent of PySINDy's default) at each
threshold; every support is then refitted by ordinary least squares on the unscaled
columns.

**Refinement.** Sequential thresholding with one threshold for all states can miss
the right support when library columns are nearly collinear (a conserved quantity
such as ``S + I + R = 1`` makes ``I``, ``S*I``, ``I^2`` and ``I*R`` collinear). For
each state, :func:`best_subsets` finds, for every number of terms ``k``, the support
with the smallest training residual: exhaustively for every ``k`` whose number of
subsets is at most :data:`MAX_EXHAUSTIVE`, otherwise greedily (forward selection and
backward elimination from every support seen on the path). :func:`tolerance_supports`
then picks, for each tolerance ``tau``, in every state the smallest ``k`` whose
residual sum of squares is at most ``(1 + tau)`` times the smallest one. Each
tolerance gives one system candidate. All candidates, from the path and the
refinement, are ranked together by forward simulation in the engine.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import NDArray

from ..symbolic.sparse import stlsq

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Support = tuple[int, ...]

NAME = "builtin-stlsq"
#: ridge weight per row on unit-RMS columns (the same as alpha = 1e-6 on unit-norm columns in PySINDy)
RIDGE = 1e-6
#: largest number of subsets of one size searched exhaustively
MAX_EXHAUSTIVE = 3000
#: residual tolerances of the refinement
TOLERANCES: tuple[float, ...] = (0.0, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def scale(theta: FloatArray, xdot: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Unit-RMS columns and unit-sd targets: ``(theta_n, y_n, column_rms, target_sd)``."""
    rms = np.sqrt(np.mean(theta * theta, axis=0))
    rms = np.where(rms > 0, rms, 1.0)
    sd = np.std(xdot, axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return theta / rms, xdot / sd, rms, sd


def ols(theta: FloatArray, y: FloatArray, support: Sequence[int]) -> FloatArray:
    """Least-squares coefficients on ``support`` (zeros elsewhere)."""
    out = np.zeros(theta.shape[1])
    if len(support):
        cols = list(support)
        out[cols] = np.linalg.lstsq(theta[:, cols], y, rcond=None)[0]
    return out


def refit(theta: FloatArray, xdot: FloatArray, support: BoolArray) -> FloatArray:
    """Coefficients (n_terms, n_states) refitted by least squares on each state's support."""
    coef = np.zeros(support.shape)
    for j in range(support.shape[1]):
        coef[:, j] = ols(theta, xdot[:, j], np.flatnonzero(support[:, j]).tolist())
    return coef


def stlsq_path(theta_n: FloatArray, y_n: FloatArray, thresholds: Iterable[float],
               check: Callable[[], None] = lambda: None) -> list[tuple[float, BoolArray]]:
    """Support (n_terms, n_states) at every threshold, on scaled columns and targets."""
    out: list[tuple[float, BoolArray]] = []
    ridge = RIDGE * theta_n.shape[0]
    for lam in thresholds:
        check()
        coef = stlsq(theta_n, y_n, float(lam), ridge=ridge)
        out.append((float(lam), np.asarray(coef, dtype=float).reshape(theta_n.shape[1], -1) != 0.0))
    return out


def _rss(gram: FloatArray, b: FloatArray, yy: float, support: Support) -> float:
    """Residual sum of squares of the least-squares fit on ``support``, from the normal equations.

    ``gram = theta.T @ theta``, ``b = theta.T @ y`` and ``yy = y @ y`` are computed once, so a
    support of ``k`` terms costs a ``k x k`` solve; columns are unit-RMS, which keeps the
    normal equations well enough conditioned for comparing supports.
    """
    if not support:
        return yy
    cols = list(support)
    g = gram[np.ix_(cols, cols)]
    bs = b[cols]
    c = np.linalg.lstsq(g, bs, rcond=None)[0]
    return max(0.0, float(yy - bs @ c))


def best_subsets(theta_n: FloatArray, y: FloatArray, seeds: Iterable[Support],
                 check: Callable[[], None] = lambda: None) -> dict[int, tuple[float, Support]]:
    """For every support size, the support with the smallest residual found (see the module docstring)."""
    k_all = theta_n.shape[1]
    best: dict[int, tuple[float, Support]] = {}
    gram = theta_n.T @ theta_n
    b = theta_n.T @ y
    yy = float(y @ y)

    def consider(sup: Support) -> float:
        r = _rss(gram, b, yy, sup)
        old = best.get(len(sup))
        if old is None or r < old[0]:
            best[len(sup)] = (r, sup)
        return r

    consider(())
    exhaustive: set[int] = set()
    for size in range(1, k_all + 1):
        if comb(k_all, size) > MAX_EXHAUSTIVE:
            continue
        check()
        exhaustive.add(size)
        combos = np.array(list(combinations(range(k_all), size)), dtype=np.int64)
        g = gram[combos[:, :, None], combos[:, None, :]]
        bs = b[combos]
        c = np.einsum("cij,cj->ci", np.linalg.pinv(g, hermitian=True), bs)
        rss = np.maximum(0.0, yy - np.einsum("ci,ci->c", bs, c))
        i = int(np.argmin(rss))  # first minimum: deterministic
        found = tuple(int(v) for v in combos[i])
        old = best.get(size)
        if old is None or float(rss[i]) < old[0]:
            best[size] = (float(rss[i]), found)
    if len(exhaustive) < k_all:
        # forward selection from the empty support
        sup: Support = ()
        while len(sup) < k_all:
            check()
            cands = [(consider(tuple(sorted((*sup, i)))), i) for i in range(k_all) if i not in sup]
            sup = tuple(sorted((*sup, min(cands)[1])))
        # backward elimination from every seed support and from the full library
        for start in sorted({*seeds, tuple(range(k_all))}):
            sup = tuple(start)
            consider(sup)
            while len(sup) > 1:
                check()
                cands = [(consider(tuple(x for x in sup if x != i)), i) for i in sup]
                drop = min(cands)[1]
                sup = tuple(x for x in sup if x != drop)
    return best


def tolerance_supports(per_state: Sequence[dict[int, tuple[float, Support]]], n_terms: int,
                       tolerances: Sequence[float] = TOLERANCES) -> list[tuple[float, BoolArray]]:
    """One system support per tolerance (see the module docstring)."""
    out: list[tuple[float, BoolArray]] = []
    for tau in tolerances:
        sup = np.zeros((n_terms, len(per_state)), dtype=bool)
        for j, best in enumerate(per_state):
            rmin = min(v[0] for v in best.values())
            k = min(k for k, v in best.items() if v[0] <= (1.0 + tau) * rmin + 1e-300)
            sup[list(best[k][1]), j] = True
        out.append((float(tau), sup))
    return out


def bootstrap_supports(theta: FloatArray, xdot: FloatArray, rule: Callable[[FloatArray, FloatArray], BoolArray],
                       n_models: int, seed: int, check: Callable[[], None] = lambda: None) -> BoolArray:
    """Supports (n_models, n_terms, n_states) of ``rule`` applied to bootstrap resamples of the rows."""
    rng = np.random.default_rng([seed, 12])
    n = theta.shape[0]
    out = np.zeros((n_models, theta.shape[1], xdot.shape[1]), dtype=bool)
    for b in range(n_models):
        check()
        idx = rng.integers(0, n, n)
        out[b] = rule(theta[idx], xdot[idx])
    return out


__all__ = ["MAX_EXHAUSTIVE", "NAME", "RIDGE", "TOLERANCES", "best_subsets", "bootstrap_supports", "ols", "refit",
           "scale", "stlsq_path", "tolerance_supports"]
