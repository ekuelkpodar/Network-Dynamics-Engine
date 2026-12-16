"""Numerical evaluation of expression trees with NumPy.

Domain errors (log of a negative number, division by zero, overflow) give NaN or
infinity rather than exceptions, so a search can score a bad candidate and move on.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray

from .nodes import Binary, Const, Expr, ExpressionError, Unary, Var

FloatArray = NDArray[np.float64]

_UNARY: dict[str, Callable[[FloatArray], FloatArray]] = {
    "neg": np.negative,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "abs": np.abs,
    "square": np.square,
    "cube": lambda a: a * a * a,
    "inv": np.reciprocal,
}

_BINARY: dict[str, Callable[[FloatArray, FloatArray], FloatArray]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "pow": np.power,
}


def evaluate(expr: Expr, env: Mapping[str, FloatArray | float]) -> FloatArray:
    """Evaluate ``expr`` with the variables in ``env``; returns a float array.

    Scalars broadcast against arrays. A variable missing from ``env`` raises
    :class:`ExpressionError`.
    """
    with np.errstate(all="ignore"):
        out = _eval(expr, env)
    return np.asarray(out, dtype=np.float64)


def _eval(node: Expr, env: Mapping[str, FloatArray | float]) -> FloatArray:
    if isinstance(node, Const):
        return np.asarray(node.value, dtype=np.float64)
    if isinstance(node, Var):
        if node.name not in env:
            raise ExpressionError(f"no value for variable {node.name!r}")
        return np.asarray(env[node.name], dtype=np.float64)
    if isinstance(node, Unary):
        return np.asarray(_UNARY[node.op](_eval(node.arg, env)), dtype=np.float64)
    if isinstance(node, Binary):
        a = _eval(node.left, env)
        b = _eval(node.right, env)
        return np.asarray(_BINARY[node.op](a, b), dtype=np.float64)
    raise ExpressionError(f"not an expression node: {node!r}")
