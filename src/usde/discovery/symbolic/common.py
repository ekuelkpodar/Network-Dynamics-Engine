"""Shared pieces of the symbolic-regression backends: candidates, compiled evaluation, refits.

Backends propose :class:`Candidate` structures (expression trees with free constants);
the engine refits, prunes, ranks and validates them. Refitting evaluates a tree many
times with different constants, so :func:`compile_expr` turns a tree once into nested
NumPy closures that read the constants from a vector. Nothing is compiled from text:
the closures are built from the tree's nodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ...expressions import Binary, Const, Expr, Unary, Var, free_constants, with_constants
from ...expressions.evaluate import evaluate

FloatArray = NDArray[np.float64]
Env = Mapping[str, FloatArray]
Compiled = Callable[[FloatArray, Env], FloatArray]


@dataclass
class Candidate:
    """A proposed equation: a tree (constants at their current values) and its origin."""

    expr: Expr
    backend: str
    note: str = ""


_UN: dict[str, Callable[[FloatArray], FloatArray]] = {
    "neg": np.negative, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "sin": np.sin,
    "cos": np.cos, "tanh": np.tanh, "abs": np.abs, "square": np.square,
    "cube": lambda a: a * a * a, "inv": np.reciprocal,
}
_BIN: dict[str, Callable[[FloatArray, FloatArray], FloatArray]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "pow": np.power,
}


def compile_expr(expr: Expr) -> Compiled:
    """A function ``(constants, env) -> values`` equivalent to evaluating ``expr``.

    ``constants`` replaces the free constants in pre-order, the order of
    :func:`~usde.expressions.free_constants`.
    """
    counter = [0]

    def build(node: Expr) -> Compiled:
        if isinstance(node, Const):
            if node.fixed:
                v = np.float64(node.value)
                return lambda c, env: np.asarray(v)
            k = counter[0]
            counter[0] += 1
            return lambda c, env: np.asarray(c[k])
        if isinstance(node, Var):
            name = node.name
            return lambda c, env: env[name]
        if isinstance(node, Unary):
            fa, fn = build(node.arg), _UN[node.op]
            return lambda c, env: fn(fa(c, env))
        assert isinstance(node, Binary)
        fl = build(node.left)
        fr = build(node.right)
        fb = _BIN[node.op]
        return lambda c, env: fb(fl(c, env), fr(c, env))

    return build(expr)


def predict(expr: Expr, env: Env, n: int) -> FloatArray:
    """Values of ``expr`` on ``n`` rows (a constant expression is broadcast)."""
    out = evaluate(expr, env)
    return np.broadcast_to(out, (n,)).astype(np.float64)


def rmse(pred: FloatArray, y: FloatArray) -> float:
    """Root-mean-square error; infinity when any prediction is not finite."""
    if pred.size == 0:
        return float("nan")
    if not np.all(np.isfinite(pred)):
        return float("inf")
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def fit_constants(expr: Expr, env: Env, y: FloatArray, max_nfev: int = 200) -> Expr:
    """Refit the free constants of ``expr`` to ``y`` by least squares, from their current values.

    Uses :func:`scipy.optimize.least_squares` (trust-region reflective). Non-finite
    predictions are penalised, not raised. The refit is kept only if it lowers the
    sum of squares; otherwise ``expr`` is returned unchanged.
    """
    from scipy.optimize import least_squares

    c0 = np.asarray(free_constants(expr), dtype=float)
    if c0.size == 0 or y.size == 0:
        return expr
    f = compile_expr(expr)
    n = y.size
    big = 1e6 * (float(np.std(y)) + 1.0)

    def resid(c: FloatArray) -> FloatArray:
        with np.errstate(all="ignore"):
            r = np.broadcast_to(f(c, env), (n,)) - y
        return np.where(np.isfinite(r), r, big)

    with np.errstate(all="ignore"):
        r0 = resid(c0)
    sse0 = float(np.sum(r0 * r0)) if np.all(np.isfinite(r0)) else float("inf")
    if c0.size > n:
        return expr
    try:
        with np.errstate(all="ignore"):
            sol = least_squares(resid, c0, method="trf", max_nfev=max_nfev * (c0.size + 1),
                                x_scale="jac")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return expr
    if not np.all(np.isfinite(sol.x)):
        return expr
    r1 = resid(sol.x)
    sse1 = float(np.sum(r1 * r1))
    if not sse1 < sse0:
        return expr
    try:
        return with_constants(expr, [float(v) for v in sol.x])
    except ValueError:
        return expr
