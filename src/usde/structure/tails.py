"""Degree-distribution tails: a tested power-law fit and its alternatives.

The power law is fitted by ``unde.extremes.tails.fit_power_law`` (Clauset, Shalizi and
Newman 2009: discrete maximum likelihood, ``xmin`` by minimum KS distance, bootstrap
goodness of fit). Lognormal and exponential alternatives use ``unde.extremes.tails.compare``
(Vuong's test). The **truncated power law** ``p(k) ~ k^-alpha exp(-lambda k)``, ``k >= xmin``,
is not in ``unde.extremes``; it is fitted here by maximum likelihood on the same tail, and
because the power law is its special case ``lambda = 0`` the two are compared with the
likelihood-ratio test for nested models (Clauset et al., Appendix C): ``2|R|`` follows a
chi-squared law with one degree of freedom, so ``p = erfc(sqrt(|R|))``.

Degrees are integers, so only the discrete case is implemented. A straight line on a
log-log plot is never used as evidence.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import integrate, optimize, special

from unde.extremes.tails import compare, fit_power_law

from ..schemas import DegreeTail, TailComparison

FloatArray = NDArray[np.float64]

#: below this many positive values no tail test is attempted
MIN_POSITIVE = 50
#: a test favours one side only when its p-value is below this (Clauset et al. use 0.1)
P_LEVEL = 0.1
#: direct summation of the truncated power law's normaliser stops after this many terms; the rest
#: is integrated (the terms are smooth there, so the midpoint integral's error is far below 1e-12 of
#: the total). A million terms made each likelihood evaluation slow when lambda tends to 0.
MAX_TERMS = 10_000

VERDICT_RULE = (
    f"'ruled out' when the bootstrap goodness-of-fit p-value is below {P_LEVEL}; otherwise "
    f"'alternative preferred: X' when a likelihood-ratio test favours X with p < {P_LEVEL}; "
    "'power law not ruled out and preferred over all alternatives' when every test favours the "
    f"power law with p < {P_LEVEL}; otherwise 'power law not ruled out; not distinguishable from: "
    "...' naming the alternatives whose test is not significant. A slope on a log-log plot is never "
    "used."
)


def _log_norm_truncated(alpha: float, lam: float, xmin: float) -> float:
    """log of sum_{k >= xmin} k^-alpha exp(-lam k), by direct summation plus an integral tail."""
    k0 = round(xmin)
    n_terms = int(min(MAX_TERMS, math.ceil(40.0 / lam) + 1))
    k = np.arange(k0, k0 + n_terms, dtype=np.float64)
    logs = -alpha * np.log(k) - lam * k
    top = float(logs.max())
    total = float(np.exp(logs - top).sum())
    end = k0 + n_terms
    if lam * end < 40.0:
        # the remaining terms are smooth and slowly varying: the midpoint integral approximates
        # their sum to O(f''), far below the summed part
        # integrated over u = log x, where the integrand exp((1 - alpha) u - lam e^u) is smooth;
        # beyond x = end + 60 / lam the remainder is below exp(-60) of the integrand at the start
        def f(u: float) -> float:
            return math.exp((1.0 - alpha) * u - lam * math.exp(u) - top)

        lo = math.log(end - 0.5)
        tail, _ = integrate.quad(f, lo, math.log(end - 0.5 + 60.0 / lam), limit=400)
        total += tail
    return top + math.log(total)


def fit_truncated(tail: FloatArray, xmin: float) -> tuple[float, float, float]:
    """Maximum-likelihood (alpha, lambda, log-likelihood) of the discrete truncated power law."""
    logk = np.log(tail)
    s_log, s_k, n = float(logk.sum()), float(tail.sum()), tail.size

    def nll(p: FloatArray) -> float:
        alpha, lam = float(p[0]), math.exp(float(p[1]))
        return float(n * _log_norm_truncated(alpha, lam, xmin) + alpha * s_log + lam * s_k)

    # start from the power-law slope and a cut-off at the largest observed value
    starts = [np.array([a, math.log(1.0 / float(tail.max()) * c)]) for a in (1.5, 2.5) for c in (0.5, 2.0)]
    best: optimize.OptimizeResult | None = None
    for x0 in starts:
        res = optimize.minimize(nll, x0, method="Nelder-Mead",
                                options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    alpha, lam = float(best.x[0]), math.exp(float(best.x[1]))
    return alpha, lam, -float(best.fun)


def compare_truncated(tail: FloatArray, xmin: float, alpha_pl: float, loglik_pl: float) -> TailComparison:
    """Nested likelihood-ratio test of the power law against the truncated power law."""
    a, lam, ll = fit_truncated(tail, xmin)
    r = loglik_pl - ll  # <= 0 up to optimiser error: the truncated law contains the power law
    if r > 0:
        # the optimiser did not reach the power law's own likelihood; lambda -> 0 is at least as good
        r, a, lam = 0.0, alpha_pl, 0.0
    p = float(special.erfc(math.sqrt(abs(r))))
    fav = "neither" if p >= P_LEVEL else ("power law" if r > 0 else "truncated_power_law")
    return TailComparison(alternative="truncated_power_law", loglik_ratio=r, p_value=p, nested=True,
                          params={"alpha": a, "lambda": lam}, favours=fav)


def degree_tail(degrees: ArrayLike, *, which: str = "total", n_boot: int = 100, seed: int = 0) -> DegreeTail:
    """Summary of a degree sequence and a tested power-law fit of its tail."""
    d = np.asarray(degrees, dtype=np.float64).ravel()
    out = DegreeTail(degree=which,
                     n=int(d.size), verdict_rule=VERDICT_RULE)
    if d.size == 0:
        out.cannot_assess.append("no nodes")
        return out
    out.mean, out.max = float(d.mean()), float(d.max())
    out.sd = float(d.std(ddof=1)) if d.size > 1 else None
    out.cv = (out.sd / out.mean) if out.sd is not None and out.mean else None
    out.quantiles = {q: float(np.quantile(d, float(q))) for q in ("0.5", "0.9", "0.99")}
    pos = d[d > 0]
    if pos.size < MIN_POSITIVE or np.unique(pos).size < 3:
        out.cannot_assess.append(f"tail test: needs at least {MIN_POSITIVE} positive degrees and three "
                                 f"distinct values (has {pos.size} and {np.unique(pos).size})")
        return out
    try:
        fit = fit_power_law(pos, discrete=True, n_boot=n_boot, seed=seed)
    except ValueError as e:
        out.cannot_assess.append(f"tail test: {e}")
        return out
    out.alpha, out.alpha_se, out.xmin, out.n_tail = fit.alpha, fit.alpha_se, fit.xmin, fit.n_tail
    out.ks, out.p_value, out.n_boot = fit.ks, fit.p_value, fit.n_boot
    tail = np.sort(pos[pos >= fit.xmin])
    for alt in ("lognormal", "exponential"):
        try:
            c = compare(pos, fit, alt)
        except ValueError as e:
            out.cannot_assess.append(f"comparison with {alt}: {e}")
            continue
        out.comparisons.append(TailComparison(alternative=alt,
                                              loglik_ratio=c.loglik_ratio, p_value=c.p_value,
                                              params=dict(c.params), favours=c.favours))
    if np.unique(tail).size >= 2:
        out.comparisons.append(compare_truncated(tail, fit.xmin, fit.alpha, fit.loglik))
    out.verdict = verdict(out)
    return out


def verdict(t: DegreeTail) -> str:
    """Apply :data:`VERDICT_RULE`."""
    if t.p_value is not None and t.p_value < P_LEVEL:
        return f"ruled out (p < {P_LEVEL})"
    alts = [c.alternative for c in t.comparisons if c.favours not in ("neither", "power law")]
    if alts:
        return "alternative preferred: " + ", ".join(alts)
    if t.comparisons and all(c.favours == "power law" for c in t.comparisons):
        return "power law not ruled out and preferred over all alternatives"
    if t.p_value is None:
        return "inconclusive (no goodness-of-fit test)"
    rest = [c.alternative for c in t.comparisons if c.favours == "neither"]
    return "power law not ruled out; not distinguishable from: " + (", ".join(rest) or "none tested")
