"""Residual diagnostics: normality, autocorrelation and heteroscedasticity.

These say whether an equation's errors look like structureless noise. Structure left
in the residuals (a trend with the fitted value, correlation between neighbours) is a
sign that the equation misses something, or that its error estimates are optimistic.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..schemas import ResidualDiagnostics

#: Shapiro-Wilk is computed on at most this many points (SciPy's p-value is unreliable beyond it)
SHAPIRO_MAX = 5000


def residual_diagnostics(
    residuals: NDArray[np.float64], fitted: NDArray[np.float64], ordered: bool
) -> ResidualDiagnostics:
    """Diagnostics of ``residuals`` (observed minus fitted) against ``fitted`` values.

    * ``shapiro_p``: Shapiro-Wilk p-value of normality on up to :data:`SHAPIRO_MAX` points
      (an evenly spaced subsample beyond that, so the result is deterministic).
    * ``lag1_autocorrelation``: only when ``ordered`` (rows are in time order); it has
      no meaning for rows in arbitrary order.
    * ``heteroscedasticity_rho`` / ``_p``: Spearman correlation of ``|residual|`` with the
      fitted value, and its p-value. A small p says the spread of errors changes with
      the size of the prediction.
    """
    from scipy import stats

    r = np.asarray(residuals, dtype=float)
    f = np.asarray(fitted, dtype=float)
    ok = np.isfinite(r) & np.isfinite(f)
    r, f = r[ok], f[ok]
    notes: list[str] = []
    if (~ok).any():
        notes.append(f"{int((~ok).sum())} non-finite residual(s) ignored")
    out = ResidualDiagnostics(notes=notes)
    if r.size < 3:
        out.notes.append("fewer than three residuals: no diagnostics")
        return out

    if np.ptp(r) > 0:
        sub = r if r.size <= SHAPIRO_MAX else r[np.linspace(0, r.size - 1, SHAPIRO_MAX).astype(int)]
        if r.size > SHAPIRO_MAX:
            out.notes.append(f"Shapiro-Wilk on an evenly spaced subsample of {SHAPIRO_MAX} points")
        out.shapiro_p = float(stats.shapiro(sub).pvalue)
    else:
        out.notes.append("residuals are constant: no normality test")

    if ordered:
        a, b = r[:-1] - r[:-1].mean(), r[1:] - r[1:].mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        out.lag1_autocorrelation = float((a * b).sum() / den) if den > 0 else None

    absr = np.abs(r)
    if np.ptp(absr) > 0 and np.ptp(f) > 0:
        res = stats.spearmanr(absr, f)
        out.heteroscedasticity_rho = float(res.statistic)
        out.heteroscedasticity_p = float(res.pvalue)
    return out
