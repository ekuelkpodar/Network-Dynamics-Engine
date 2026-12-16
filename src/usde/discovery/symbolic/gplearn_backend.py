"""gplearn backend: genetic programming with :class:`gplearn.genetic.SymbolicRegressor`.

The search runs one generation at a time (``warm_start``), so a run can be cancelled
between generations; gplearn advances its random state so that the result equals a
single uninterrupted fit with the same ``random_state``.

Programs are converted by walking gplearn's own program list (prefix order:
``_Function`` objects, integer feature indices and float constants), never by
reading printed text. gplearn's operations are *protected*: ``log`` and ``sqrt``
act on the absolute value, so they are converted to ``log(abs(x))`` and
``sqrt(abs(x))``; protected division and inverse (which return 1 or 0 near a zero
denominator) are converted to plain ``div`` and ``inv``, so a converted program can
differ from gplearn's at points where a denominator is within 0.001 of zero.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import Binary, Const, Expr, ExpressionError, Unary, Var, check_limits
from .common import Candidate

FloatArray = NDArray[np.float64]

FUNCTION_SET: tuple[str, ...] = ("add", "sub", "mul", "div", "log", "sqrt", "sin", "cos", "neg", "inv")


def available() -> tuple[bool, str]:
    """Whether gplearn is installed, and why not (checked without importing it, which is slow)."""
    import importlib.util

    if importlib.util.find_spec("gplearn") is None:
        return False, "gplearn is not installed; install the 'symbolic' extra"
    return True, ""


def program_to_expr(program: Sequence[Any], feature_names: Sequence[str]) -> Expr:
    """Convert a gplearn program list (prefix order) into an expression tree.

    Integer terminals are feature indices, float terminals are constants (free, so
    they are refitted), and function nodes are gplearn ``_Function`` objects, read by
    their ``name`` and ``arity`` attributes.
    """
    pos = 0

    def build(level: int) -> Expr:
        nonlocal pos
        if level > 200:
            raise ExpressionError("gplearn program nested too deeply")
        if pos >= len(program):
            raise ExpressionError("gplearn program ended early")
        node = program[pos]
        pos += 1
        if isinstance(node, bool):
            raise ExpressionError("unexpected boolean in gplearn program")
        if isinstance(node, int | np.integer):
            k = int(node)
            if not 0 <= k < len(feature_names):
                raise ExpressionError(f"gplearn feature index {k} out of range")
            return Var(feature_names[k])
        if isinstance(node, float | np.floating):
            return Const(float(node), False)
        name = getattr(node, "name", None)
        arity = getattr(node, "arity", None)
        if not isinstance(name, str) or not isinstance(arity, int):
            raise ExpressionError(f"unknown gplearn program node {type(node).__name__}")
        args = [build(level + 1) for _ in range(arity)]
        if name in ("add", "sub", "mul", "div") and arity == 2:
            return Binary(name, args[0], args[1])
        if name in ("log", "sqrt") and arity == 1:
            return Unary(name, Unary("abs", args[0]))
        if name in ("sin", "cos", "neg", "inv") and arity == 1:
            return Unary(name, args[0])
        raise ExpressionError(f"gplearn function {name!r} with arity {arity} is not supported")

    out = build(0)
    if pos != len(program):
        raise ExpressionError("gplearn program has trailing nodes")
    return check_limits(out)


def fit_gplearn(env: Mapping[str, FloatArray], y: FloatArray, inputs: Sequence[str], seed: int,
                population: int = 500, generations: int = 20, n_programs: int = 10,
                check: Callable[[], None] = lambda: None) -> list[Candidate]:
    """Run gplearn and return the best program plus the next best distinct programs of the
    final generation (at most ``n_programs`` in all)."""
    from gplearn.genetic import SymbolicRegressor

    X = np.column_stack([np.asarray(env[n], dtype=float) for n in inputs])
    model = SymbolicRegressor(population_size=population, generations=1, function_set=FUNCTION_SET,
                              random_state=seed, n_jobs=1, warm_start=True, verbose=0)
    for g in range(1, generations + 1):
        check()
        model.set_params(generations=g)
        with np.errstate(all="ignore"):
            model.fit(X, y)
    last = sorted((p for p in model._programs[-1] if p is not None), key=lambda p: float(p.raw_fitness_))
    programs = [model._program, *last]
    out: list[Candidate] = []
    seen: set[str] = set()
    for p in programs:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            e = program_to_expr(p.program, list(inputs))
        except ExpressionError:
            continue
        out.append(Candidate(e, "gplearn", f"program {key}"))
        if len(out) >= n_programs:
            break
    return out
