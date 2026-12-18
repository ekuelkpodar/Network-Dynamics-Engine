"""Propagation of trust and distrust (R. Guha, R. Kumar, P. Raghavan and
A. Tomkins, 'Propagation of trust and distrust', WWW 2004; results for
PM-510).

Sec. 3.1: C_(B,alpha) = a1 B + a2 B^T B + a3 B^T + a4 B B^T.  Sec. 3.2.1:
trust only (B = T, P(k) = C^k), one-step distrust (B = T, P(k) = C^k (T - D))
and propagated distrust (B = T - D, P(k) = C^k).  Sec. 3.2.2: EIG
(F = P(K)) and WLC (F = sum_(k=1..K) gamma^k P(k)).  Sec. 3.2.3: global,
local and majority rounding of a row of F into trust (+1) or distrust (-1).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["gk_combined", "gk_final_beliefs", "gk_round_majority", "gk_round_top"]

Floats = NDArray[np.float64]
Propagation = Literal["trust-only", "one-step", "propagated"]


def gk_combined(b: Floats, alpha: tuple[float, float, float, float]) -> Floats:
    """C_(B,alpha) of Sec. 3.1 (direct, co-citation, transpose, coupling)."""
    a1, a2, a3, a4 = alpha
    out: Floats = a1 * b + a2 * b.T @ b + a3 * b.T + a4 * b @ b.T
    return out


def gk_final_beliefs(t: Floats, d: Floats, alpha: tuple[float, float, float, float], steps: int,
                     propagation: Propagation = "one-step", gamma: float | None = None) -> Floats:
    """F from T and D: EIG when ``gamma`` is None, WLC otherwise (Sec. 3.2)."""
    b = t - d if propagation == "propagated" else t
    c = gk_combined(b, alpha)
    out = np.zeros_like(c)
    p = np.eye(c.shape[0])
    for k in range(1, steps + 1):
        p = p @ c
        pk = p @ (t - d) if propagation == "one-step" else p
        out = pk if gamma is None else out + gamma**k * pk
    return out


def _quantised(row: Floats) -> Floats:
    """The row scaled to largest magnitude 1 and rounded to 9 decimals, so
    values equal up to rounding error tie."""
    top = float(np.abs(row).max())
    out: Floats = np.round(row / top, 9) + 0.0 if top > 0 else row.copy()
    return out


def gk_round_top(row: Floats, j: int, i: int, tau: float) -> int:
    """Global or local rounding (Sec. 3.2.3): +1 when F_ij is within the top
    ``tau`` fraction of the entries of row i (i itself left out), else -1.
    Entries tied with F_ij count as above it only by half."""
    row = _quantised(row)
    others = np.delete(row, i)
    above = float((others > row[j]).sum()) + 0.5 * float((others == row[j]).sum() - 1)
    return 1 if above < tau * len(others) else -1


def gk_round_majority(row: Floats, j: int, judged: NDArray[np.int64], labels: NDArray[np.int64],
                      fallback: int = 1) -> int:
    """Majority rounding (Sec. 3.2.3, Fig. 2): order the users i has judged,
    with j, by F_i; predict the majority label of the smallest window
    around j where the majority is defined.  Users tied with j in F_i sit
    on both sides of it evenly.  ``fallback`` when no window decides."""
    if len(judged) == 0:
        return fallback
    row = _quantised(row)
    vals = row[judged]
    order = np.argsort(vals, kind="stable")
    vals, labs = vals[order], labels[order]
    lo, hi = int(np.searchsorted(vals, row[j], "left")), int(np.searchsorted(vals, row[j], "right"))
    pos = (lo + hi) // 2  # j's place among the judged users
    left, right = labs[:pos][::-1], labs[pos:]
    for r in range(1, max(len(left), len(right)) + 1):
        s = int(left[:r].sum() + right[:r].sum())
        if s != 0:
            return 1 if s > 0 else -1
    return fallback
