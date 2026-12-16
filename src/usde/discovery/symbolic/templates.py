"""Template backend: fit a fixed list of common equation families by variable projection.

Most textbook laws are a few nonlinear parameters (a rate, an exponent, a midpoint)
combined linearly with a few coefficients. Variable projection exploits this: for
given nonlinear parameters ``theta`` the linear coefficients have a closed-form least
squares solution, so :func:`scipy.optimize.least_squares` only searches over
``theta``. That is much more reliable than fitting all parameters jointly from a
guess.

Families, for each input ``x`` separately:

========================  =========================================  ===========
family                    form                                       domain
========================  =========================================  ===========
linear                    ``a + b*x``
poly2, poly3              ``a + b*x + c*x**2 (+ d*x**3)``
exp, exp+offset           ``a*exp(b*x) (+ d)``
power, power+offset       ``a*x**b (+ d)``                           ``x > 0``
log                       ``a + b*log(x)``                           ``x > 0``
inverse                   ``a + b/x``                                ``x != 0``
logistic, +offset         ``a/(1 + exp(-b*(x - c))) (+ d)``
sinusoid, +offset         ``a*sin(w*x + p) (+ d)``
========================  =========================================  ===========

and, over all inputs together, ``linear-all`` (``c0 + sum c_i*x_i``) and
``power-product`` (``c * prod x_i**p_i``, all ``x_i > 0``, initialised from a
linear fit of ``log|y|`` on ``log x_i``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ...expressions import Binary, Const, Expr, Unary, Var
from .common import Candidate

FloatArray = NDArray[np.float64]
Basis = Callable[[FloatArray], FloatArray]  # theta -> (n, k) design matrix

FAMILIES: tuple[str, ...] = (
    "linear", "poly2", "poly3", "exp", "exp+offset", "power", "power+offset", "log", "inverse",
    "logistic", "logistic+offset", "sinusoid", "sinusoid+offset", "linear-all", "power-product",
)


def _c(v: float) -> Const:
    return Const(float(v), False)


def _f(v: float) -> Const:
    return Const(float(v), True)


def _add(a: Expr, b: Expr) -> Expr:
    return Binary("add", a, b)


def _mul(a: Expr, b: Expr) -> Expr:
    return Binary("mul", a, b)


def _lin(phi: FloatArray, y: FloatArray) -> tuple[FloatArray, float]:
    """Closed-form least-squares coefficients and the sum of squared residuals."""
    if not np.all(np.isfinite(phi)):
        return np.full(phi.shape[1], np.nan), float("inf")
    coef, *_ = np.linalg.lstsq(phi, y, rcond=None)
    r = y - phi @ coef
    return coef, float(r @ r)


def vp_fit(basis: Basis, starts: Sequence[Sequence[float]], y: FloatArray, max_nfev: int = 200,
           bounds: tuple[float, float] = (-np.inf, np.inf)) -> tuple[FloatArray, FloatArray, float] | None:
    """Variable projection: minimise over ``theta`` the residual of the closed-form linear fit.

    Returns ``(theta, linear coefficients, sse)`` of the best start, or ``None`` if no
    start gives a finite fit. ``bounds`` (lower, upper) apply to every element of ``theta``.
    """
    from scipy.optimize import least_squares

    big = 1e6 * (float(np.std(y)) + 1.0)

    def resid(theta: FloatArray) -> FloatArray:
        with np.errstate(all="ignore"):
            phi = basis(theta)
            coef, sse = _lin(phi, y)
            if not np.isfinite(sse):
                return np.full(y.size, big)
            return y - phi @ coef

    best: tuple[FloatArray, FloatArray, float] | None = None
    for s in starts:
        t0 = np.asarray(s, dtype=float)
        try:
            with np.errstate(all="ignore"):
                sol = least_squares(resid, t0, method="trf", max_nfev=max_nfev, x_scale="jac",
                                    bounds=bounds)
        except (ValueError, np.linalg.LinAlgError):
            continue
        with np.errstate(all="ignore"):
            phi = basis(sol.x)
            coef, sse = _lin(phi, y)
        if np.isfinite(sse) and np.all(np.isfinite(coef)) and (best is None or sse < best[2]):
            best = (np.asarray(sol.x, dtype=float), coef, sse)
    return best


def _single_input(name: str, x: FloatArray, y: FloatArray, positive: bool, nonzero: bool,
                  families: set[str]) -> list[Candidate]:
    out: list[Candidate] = []
    X = Var(name)
    one = np.ones_like(x)
    span = float(np.ptp(x)) or 1.0

    def add(family: str, expr: Expr) -> None:
        out.append(Candidate(expr, "templates", f"{family}({name})"))

    def pw(k: int) -> Expr:
        return Binary("pow", X, _f(k))

    # --- linear in their coefficients: one closed-form fit each
    if "linear" in families:
        c, s = _lin(np.column_stack([one, x]), y)
        if np.isfinite(s):
            add("linear", _add(_c(c[0]), _mul(_c(c[1]), X)))
    for fam, deg in (("poly2", 2), ("poly3", 3)):
        if fam in families:
            c, s = _lin(np.column_stack([x ** k for k in range(deg + 1)]), y)
            if np.isfinite(s):
                e: Expr = _add(_c(c[0]), _mul(_c(c[1]), X))
                for k in range(2, deg + 1):
                    e = _add(e, _mul(_c(c[k]), pw(k)))
                add(fam, e)
    if "log" in families and positive:
        c, s = _lin(np.column_stack([one, np.log(x)]), y)
        if np.isfinite(s):
            add("log", _add(_c(c[0]), _mul(_c(c[1]), Unary("log", X))))
    if "inverse" in families and nonzero:
        c, s = _lin(np.column_stack([one, 1.0 / x]), y)
        if np.isfinite(s):
            add("inverse", _add(_c(c[0]), Binary("div", _c(c[1]), X)))

    # --- one or two nonlinear parameters: variable projection
    for offset in (False, True):
        suffix = "+offset" if offset else ""

        def cols(*arrays: FloatArray, _offset: bool = offset) -> FloatArray:
            return np.column_stack([*arrays, one] if _offset else list(arrays))

        if "exp" + suffix in families:
            starts = [[s / span] for s in (-4.0, -1.0, -0.25, 0.25, 1.0, 4.0)]
            r = vp_fit(lambda t: cols(np.exp(t[0] * x)), starts, y)
            if r is not None:
                th, c, _ = r
                e = _mul(_c(c[0]), Unary("exp", _mul(_c(th[0]), X)))
                add("exp" + suffix, _add(e, _c(c[1])) if offset else e)
        if "power" + suffix in families and positive:
            starts = [[p] for p in (-2.0, -1.0, -0.5, 0.5, 1.5, 2.5)]
            r = vp_fit(lambda t: cols(x ** t[0]), starts, y)
            if r is not None:
                th, c, _ = r
                e = _mul(_c(c[0]), Binary("pow", X, _c(th[0])))
                add("power" + suffix, _add(e, _c(c[1])) if offset else e)
        if "logistic" + suffix in families:
            qs = np.quantile(x, [0.25, 0.5, 0.75])
            starts = [[b / span, q] for b in (-10.0, -3.0, 3.0, 10.0) for q in qs]
            r = vp_fit(lambda t: cols(1.0 / (1.0 + np.exp(-t[0] * (x - t[1])))), starts, y)
            if r is not None:
                th, c, _ = r
                inner = _mul(_c(th[0]), Binary("sub", X, _c(th[1])))
                e = Binary("div", _c(c[0]), _add(_f(1), Unary("exp", Unary("neg", inner))))
                add("logistic" + suffix, _add(e, _c(c[1])) if offset else e)
        if "sinusoid" + suffix in families:
            sn = _fit_sinusoid(x, y, offset, span)
            if sn is not None:
                amp, w, p, d = sn
                e = _mul(_c(amp), Unary("sin", _add(_mul(_c(w), X), _c(p))))
                add("sinusoid" + suffix, _add(e, _c(d)) if offset else e)
    return out


def _fit_sinusoid(x: FloatArray, y: FloatArray, offset: bool, span: float
                  ) -> tuple[float, float, float, float] | None:
    """``a*sin(w*x) + b*cos(w*x) (+ d)`` by variable projection over ``w``, as amplitude and phase.

    Starting frequencies are the three best of a grid (a periodogram over the
    sampled range), so a local search does not lock onto a harmonic. The frequency is
    bounded below by one full period over the sampled range: with less than a period
    in the data a "sinusoid" is not identifiable as periodic and degenerates into a
    large-amplitude polynomial look-alike.
    """
    one = np.ones_like(x)

    def basis(t: FloatArray) -> FloatArray:
        cols = [np.sin(t[0] * x), np.cos(t[0] * x)]
        return np.column_stack([*cols, one] if offset else cols)

    w_lo = 2 * np.pi / span  # one full period over the sampled range
    w_hi = 2 * np.pi * max(4.0, x.size / 4) / span
    grid = np.geomspace(w_lo, w_hi, 200)
    scores = [_lin(basis(np.array([w])), y)[1] for w in grid]
    order = np.argsort(scores, kind="stable")[:3]
    r = vp_fit(basis, [[float(grid[i])] for i in order], y, bounds=(float(w_lo), np.inf))
    if r is None:
        return None
    th, c, _ = r
    a, b = float(c[0]), float(c[1])
    amp = float(np.hypot(a, b))
    if amp == 0:
        return None
    return amp, float(th[0]), float(np.arctan2(b, a)), float(c[2]) if offset else 0.0


def fit_templates(env: Mapping[str, FloatArray], y: FloatArray, inputs: Sequence[str],
                  positive: set[str], nonzero: set[str],
                  families: Sequence[str] = FAMILIES,
                  check: Callable[[], None] = lambda: None) -> list[Candidate]:
    """Fit every applicable family to ``(env, y)`` and return the fitted candidates.

    ``positive`` and ``nonzero`` name the inputs that are positive / non-zero on all
    rows (the domain over which a candidate will later be evaluated). ``check`` is
    called between inputs so a run can be cancelled.
    """
    fams = set(families)
    out: list[Candidate] = []
    for name in inputs:
        check()
        out += _single_input(name, np.asarray(env[name], dtype=float), y, name in positive,
                             name in nonzero, fams)
    if len(inputs) > 1 and "linear-all" in fams:
        phi = np.column_stack([np.ones_like(y)] + [env[n] for n in inputs])
        c, s = _lin(phi, y)
        if np.isfinite(s):
            e: Expr = _c(c[0])
            for k, n in enumerate(inputs):
                e = _add(e, _mul(_c(c[k + 1]), Var(n)))
            out.append(Candidate(e, "templates", "linear-all"))
    if "power-product" in fams and inputs and all(n in positive for n in inputs) and (
            np.all(y > 0) or np.all(y < 0)):
        logs = np.column_stack([np.log(env[n]) for n in inputs])
        c, s = _lin(np.column_stack([np.ones_like(y), logs]), np.log(np.abs(y)))
        if np.isfinite(s):

            def basis(t: FloatArray) -> FloatArray:
                return np.exp(logs @ t)[:, None]

            r = vp_fit(basis, [list(c[1:])], y)
            if r is not None:
                th, coef, _ = r
                e = _c(coef[0])
                for k, n in enumerate(inputs):
                    e = _mul(e, Binary("pow", Var(n), _c(th[k])))
                out.append(Candidate(e, "templates", "power-product"))
    return out
