"""Heavy tails: empirical CCDF, power-law fits with uncertainty, and comparisons.

Method: Clauset, Shalizi and Newman, "Power-law distributions in empirical
data", SIAM Review 51 (2009) 661-703.

* The exponent is the maximum-likelihood estimate on the tail ``x >= xmin``
  (continuous: their Eq. 3.1, the Hill estimator; discrete: numerical maximum
  of their Eq. 3.5 using the Hurwitz zeta function, not the continuous
  approximation).
* ``xmin`` is the value that minimises the Kolmogorov-Smirnov distance
  between the tail and its fitted power law (their Section 3.3).
* Uncertainty in the exponent and in ``xmin`` comes from refitting bootstrap
  resamples of the whole sample (Section 3.4 and 3.5).
* The goodness-of-fit p-value is their semi-parametric bootstrap (Section 4.1):
  the fraction of synthetic samples whose own best fit is worse than the
  data's.  Small p (they suggest below 0.1) rules the power law out; a large p
  does not prove it.
* Alternatives are compared by the normalised log-likelihood ratio of Vuong
  (Section 5).

A straight line on a log-log plot is not evidence of a power law; these
functions exist so that a claim of one comes with a tested fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize, special

FloatArray = NDArray[np.float64]


def ccdf(x: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Empirical complementary CDF: distinct values and P(X >= value)."""
    v = np.sort(np.asarray(x, np.float64).ravel())
    if v.size == 0:
        raise ValueError("no data")
    vals, first = np.unique(v, return_index=True)
    return vals, 1.0 - first / v.size


@dataclass(frozen=True)
class TailFit:
    """A fitted power-law tail ``p(x) ~ x**-alpha`` for ``x >= xmin``."""

    alpha: float
    xmin: float
    n_tail: int
    n: int
    discrete: bool
    alpha_se: float
    """Asymptotic standard error of ``alpha`` with ``xmin`` taken as known."""
    ks: float
    loglik: float
    xmin_fixed: bool
    alpha_ci: tuple[float, float] | None = None
    """Bootstrap percentile interval; includes the uncertainty in ``xmin``."""
    xmin_ci: tuple[float, float] | None = None
    ci_level: float | None = None
    p_value: float | None = None
    n_boot: int = 0

    def ccdf(self, x: ArrayLike) -> FloatArray:
        """Fitted P(X >= x) for the whole sample (tail fraction times the
        power law), for ``x >= xmin``."""
        v = np.asarray(x, np.float64)
        return self.n_tail / self.n * _sf(v, self.alpha, self.xmin, self.discrete)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


# ----------------------------------------------------------------- pieces
def _sf(x: FloatArray, alpha: float, xmin: float, discrete: bool) -> FloatArray:
    """P(X >= x) under the power law on [xmin, inf)."""
    if discrete:
        return np.asarray(special.zeta(alpha, x) / special.zeta(alpha, xmin), np.float64)
    return np.asarray((x / xmin) ** (1.0 - alpha), np.float64)


def _logpdf(x: FloatArray, alpha: float, xmin: float, discrete: bool) -> FloatArray:
    if discrete:
        return np.asarray(-alpha * np.log(x) - math.log(special.zeta(alpha, xmin)), np.float64)
    return np.asarray(math.log((alpha - 1.0) / xmin) - alpha * np.log(x / xmin), np.float64)


def _alpha_discrete(sum_log: float, n: int, xmin: float) -> float:
    def nll(a: float) -> float:
        return float(n * math.log(special.zeta(a, xmin)) + a * sum_log)

    res = optimize.minimize_scalar(nll, bounds=(1.0001, 30.0), method="bounded",
                                   options={"xatol": 1e-8})
    return float(res.x)


def _alpha_se(alpha: float, n: int, xmin: float, discrete: bool) -> float:
    if not discrete:
        return (alpha - 1.0) / math.sqrt(n)
    h = 1e-4
    z0, zp, zm = (float(special.zeta(a, xmin)) for a in (alpha, alpha + h, alpha - h))
    d1 = (zp - zm) / (2 * h)
    d2 = (zp - 2 * z0 + zm) / (h * h)
    info = d2 / z0 - (d1 / z0) ** 2
    return 1.0 / math.sqrt(n * info) if info > 0 else math.nan


def _ks(tail: FloatArray, alpha: float, xmin: float, discrete: bool) -> float:
    """KS distance between the sorted tail and the fitted law."""
    n = tail.size
    if discrete:
        vals, first = np.unique(tail, return_index=True)
        emp = 1.0 - first / n  # P(X >= v)
        return float(np.max(np.abs(emp - _sf(vals, alpha, xmin, True))))
    model = 1.0 - _sf(tail, alpha, xmin, False)
    i = np.arange(n)
    return float(max(np.max(np.abs((i + 1) / n - model)), np.max(np.abs(i / n - model))))


def _fit_at(v: FloatArray, start: int, discrete: bool) -> tuple[float, float]:
    """(alpha, ks) for the tail v[start:] of a sorted sample."""
    tail = v[start:]
    xmin = float(tail[0])
    logs = np.log(tail)
    if discrete:
        alpha = _alpha_discrete(float(logs.sum()), tail.size, xmin)
    else:
        s = float(logs.sum() - tail.size * math.log(xmin))
        if s <= 0:
            return math.nan, math.inf
        alpha = 1.0 + tail.size / s
    return alpha, _ks(tail, alpha, xmin, discrete)


def _search(v: FloatArray, discrete: bool, xmin: float | None, min_tail: int,
            max_candidates: int) -> tuple[float, float, int, float]:
    """Best (alpha, xmin, start index, ks) for a sorted positive sample."""
    if xmin is not None:
        start = int(np.searchsorted(v, xmin, side="left"))
        tail = v[start:]
        if tail.size < 2 or tail[-1] == xmin:
            raise ValueError(f"too few values above xmin = {xmin:g}")
        xm = float(xmin)
        if discrete:
            alpha = _alpha_discrete(float(np.log(tail).sum()), tail.size, xm)
        else:
            alpha = 1.0 + tail.size / float(np.log(tail / xm).sum())
        return alpha, xm, start, _ks(tail, alpha, xm, discrete)
    _, first = np.unique(v, return_index=True)
    ok = (v.size - first >= min_tail)
    ok[-1] = False  # a tail of one distinct value fits anything
    cand = first[ok]
    if cand.size == 0:
        raise ValueError(f"too few data for a tail fit: need at least {min_tail} values in "
                         "the tail and two distinct values")
    if cand.size > max_candidates:
        cand = cand[np.unique(np.round(np.linspace(0, cand.size - 1, max_candidates)).astype(int))]
    best = (math.nan, math.nan, -1, math.inf)
    for start in cand:
        alpha, ks = _fit_at(v, int(start), discrete)
        if ks < best[3]:
            best = (alpha, float(v[start]), int(start), ks)
    if best[2] < 0:
        raise ValueError("no valid tail fit")
    return best


def _prepare(x: ArrayLike, discrete: bool | None) -> tuple[FloatArray, bool]:
    v = np.asarray(x, np.float64).ravel()
    v = np.sort(v[np.isfinite(v)])
    v = v[v > 0]
    if v.size < 2:
        raise ValueError("a tail fit needs at least two positive values")
    if discrete is None:
        discrete = bool(np.all(v == np.round(v)))
    elif discrete and not np.all(v == np.round(v)):
        raise ValueError("discrete=True but the data are not integers")
    return v, discrete


def sample_power_law(alpha: float, xmin: float, size: int, rng: np.random.Generator,
                     discrete: bool = False) -> FloatArray:
    """Exact draws from a power law on [xmin, inf).

    Continuous: inverse transform.  Discrete: inverse transform on the Hurwitz
    zeta tail by doubling and bisection (Clauset et al., Appendix D), exact, not
    the rounding approximation.
    """
    if alpha <= 1:
        raise ValueError("alpha must exceed 1")
    u = 1.0 - rng.random(size)  # in (0, 1]: P(X >= x) target
    if not discrete:
        return np.asarray(xmin * u ** (-1.0 / (alpha - 1.0)), np.float64)
    xmin = float(round(xmin))
    z0 = float(special.zeta(alpha, xmin))
    lo = np.full(size, xmin)
    hi = np.full(size, 2.0 * xmin)
    # find hi with P(X >= hi) < u
    while True:
        need = special.zeta(alpha, hi) / z0 >= u
        if not need.any():
            break
        lo[need] = hi[need]
        hi[need] *= 2.0
    # largest x with P(X >= x) >= u
    # Above 2**53 neighbouring floats are more than 1 apart, so "hi - lo > 1" would never
    # become false; stop as soon as no midpoint lies strictly between the two ends.
    while True:
        mid = np.floor((lo + hi) / 2)
        between = (mid > lo) & (mid < hi)
        if not between.any():
            break
        ge = special.zeta(alpha, mid) / z0 >= u
        lo = np.where(between & ge, mid, lo)
        hi = np.where(between & ~ge, mid, hi)
    return lo


# ----------------------------------------------------------------- public
def fit_power_law(
    x: ArrayLike,
    *,
    xmin: float | None = None,
    discrete: bool | None = None,
    n_boot: int = 0,
    ci_level: float = 0.95,
    seed: int = 0,
    min_tail: int = 10,
    max_candidates: int = 200,
) -> TailFit:
    """Fit a power-law tail by maximum likelihood.

    ``xmin=None`` chooses the start of the tail by minimum KS distance; when
    there are more than ``max_candidates`` distinct values, that many evenly
    ranked candidates are tried.  ``discrete=None`` treats all-integer data as
    discrete.  ``n_boot > 0`` adds bootstrap intervals for ``alpha`` and
    ``xmin`` and the goodness-of-fit p-value (both repeat the full fit,
    including the search for ``xmin``, ``n_boot`` times each).

    Non-positive and non-finite values are ignored.
    """
    v, disc = _prepare(x, discrete)
    alpha, xm, start, ks = _search(v, disc, xmin, min_tail, max_candidates)
    tail = v[start:]
    fit = TailFit(
        alpha=alpha, xmin=xm, n_tail=int(tail.size), n=int(v.size), discrete=disc,
        alpha_se=_alpha_se(alpha, tail.size, xm, disc), ks=ks,
        loglik=float(_logpdf(tail, alpha, xm, disc).sum()), xmin_fixed=xmin is not None,
    )
    if n_boot <= 0:
        return fit
    rng = np.random.default_rng(seed)
    cand = max_candidates  # the same search as for the data, or the intervals would be biased
    alphas, xmins = [], []
    for _ in range(n_boot):
        b = np.sort(rng.choice(v, v.size))
        try:
            a, m, _, _ = _search(b, disc, xmin, min_tail, cand)
        except ValueError:
            continue
        alphas.append(a)
        xmins.append(m)
    lo, hi = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    body = v[:start]
    worse = 0
    done = 0
    for _ in range(n_boot):
        k = int(rng.binomial(v.size, tail.size / v.size)) if body.size else v.size
        parts = [sample_power_law(alpha, xm, k, rng, disc)]
        if v.size - k:
            parts.append(rng.choice(body, v.size - k))
        s = np.sort(np.concatenate(parts))
        try:
            _, _, _, ks_s = _search(s, disc, xmin, min_tail, cand)
        except ValueError:
            continue
        done += 1
        worse += ks_s >= ks
    return replace(
        fit,
        alpha_ci=(float(np.quantile(alphas, lo)), float(np.quantile(alphas, hi))) if alphas else None,
        xmin_ci=(float(np.quantile(xmins, lo)), float(np.quantile(xmins, hi))) if xmins else None,
        ci_level=ci_level, p_value=worse / done if done else None, n_boot=n_boot,
    )


@dataclass(frozen=True)
class Comparison:
    """Vuong's likelihood-ratio test of the power law against an alternative,
    both fitted to the same tail."""

    alternative: str
    loglik_ratio: float
    """Positive favours the power law, negative the alternative."""
    p_value: float
    """Probability of a ratio this far from zero if neither fits better."""
    params: dict[str, float]

    @property
    def favours(self) -> str:
        if self.p_value >= 0.1:
            return "neither"
        return "power law" if self.loglik_ratio > 0 else self.alternative

    def to_dict(self) -> dict[str, Any]:
        return {"alternative": self.alternative, "loglik_ratio": self.loglik_ratio,
                "p_value": self.p_value, "params": self.params, "favours": self.favours}


def _exp_logpdf(tail: FloatArray, xmin: float, discrete: bool) -> tuple[FloatArray, dict[str, float]]:
    m = float(tail.mean() - xmin)
    if m <= 0:
        raise ValueError("the tail has a single value")
    if discrete:
        lam = math.log1p(1.0 / m)
        return math.log(-math.expm1(-lam)) - lam * (tail - xmin), {"rate": lam}
    lam = 1.0 / m
    return math.log(lam) - lam * (tail - xmin), {"rate": lam}


def _lognormal_logpdf(tail: FloatArray, xmin: float, discrete: bool) -> tuple[FloatArray, dict[str, float]]:
    logs = np.log(tail)

    def logpdf(mu: float, sigma: float) -> FloatArray:
        if discrete:
            hi = special.ndtr((np.log(tail + 0.5) - mu) / sigma)
            lo = special.ndtr((np.log(tail - 0.5) - mu) / sigma)
            norm = special.ndtr(-(math.log(xmin - 0.5) - mu) / sigma)
            with np.errstate(divide="ignore"):
                return np.asarray(np.log(np.maximum(hi - lo, 1e-300)) - math.log(max(norm, 1e-300)))
        norm = special.ndtr(-(math.log(xmin) - mu) / sigma)
        return np.asarray(-logs - math.log(sigma) - 0.5 * math.log(2 * math.pi)
                          - 0.5 * ((logs - mu) / sigma) ** 2 - math.log(max(norm, 1e-300)))

    def nll(p: NDArray[np.float64]) -> float:
        return float(-logpdf(float(p[0]), math.exp(float(p[1]))).sum())

    start = np.array([logs.mean(), math.log(max(float(logs.std()), 1e-3))])
    res = optimize.minimize(nll, start, method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})
    mu, sigma = float(res.x[0]), math.exp(float(res.x[1]))
    return logpdf(mu, sigma), {"mu": mu, "sigma": sigma}


def compare(x: ArrayLike, fit: TailFit,
            alternative: Literal["exponential", "lognormal"] = "lognormal") -> Comparison:
    """Compare the fitted power law with an alternative on the same tail.

    Alternatives, each restricted to ``x >= xmin`` and fitted by maximum
    likelihood: ``exponential`` (continuous: shifted exponential; discrete:
    geometric) and ``lognormal`` (continuous: truncated lognormal; discrete: a
    lognormal rounded to the nearest integer, which is this package's choice of
    discretisation, not the one in Clauset et al.).
    """
    v, _ = _prepare(x, fit.discrete)
    tail = v[v >= fit.xmin]
    pl = _logpdf(tail, fit.alpha, fit.xmin, fit.discrete)
    if alternative == "exponential":
        alt, params = _exp_logpdf(tail, fit.xmin, fit.discrete)
    elif alternative == "lognormal":
        alt, params = _lognormal_logpdf(tail, fit.xmin, fit.discrete)
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    d = pl - alt
    ratio = float(d.sum())
    sd = float(d.std())
    p = float(special.erfc(abs(ratio) / (math.sqrt(2 * tail.size) * sd))) if sd > 0 else 1.0
    return Comparison(alternative, ratio, p, params)
