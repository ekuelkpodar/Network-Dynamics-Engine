"""Expression trees: the only form in which USDE stores, evaluates and exports equations.

A tree has four node types. :class:`Var` is a named input; :class:`Const` is a number,
either *free* (a fitted coefficient) or *fixed* (part of the structure, such as the
exponent 2 in ``x**2`` or the 1 in a logistic); :class:`Unary` and :class:`Binary`
apply one of a closed list of operations. There is no node that can name a Python
function, attribute or module, so a tree can be evaluated without ever executing
text from a file, a backend or a user.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass

UNARY_OPS: tuple[str, ...] = ("neg", "exp", "log", "sqrt", "sin", "cos", "tanh", "abs", "square", "cube", "inv")
BINARY_OPS: tuple[str, ...] = ("add", "sub", "mul", "div", "pow")

#: hard limits on any expression USDE accepts
MAX_CHARS = 20_000
MAX_NODES = 2_000
MAX_DEPTH = 64

NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


class ExpressionError(ValueError):
    """An expression is malformed, uses something that is not allowed, or is too large."""


@dataclass(frozen=True, slots=True)
class Var:
    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not NAME_PATTERN.fullmatch(self.name):
            raise ExpressionError(f"invalid variable name {self.name!r}")


@dataclass(frozen=True, slots=True)
class Const:
    value: float
    #: a fixed constant is part of the structure and is never refitted
    fixed: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, int | float):
            raise ExpressionError(f"constant must be a number, got {self.value!r}")
        if not math.isfinite(float(self.value)):
            raise ExpressionError("constants must be finite")
        object.__setattr__(self, "value", float(self.value))


@dataclass(frozen=True, slots=True)
class Unary:
    op: str
    arg: Expr

    def __post_init__(self) -> None:
        if self.op not in UNARY_OPS:
            raise ExpressionError(f"unknown unary operation {self.op!r}")


@dataclass(frozen=True, slots=True)
class Binary:
    op: str
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if self.op not in BINARY_OPS:
            raise ExpressionError(f"unknown binary operation {self.op!r}")


Expr = Var | Const | Unary | Binary


def walk(expr: Expr) -> Iterator[Expr]:
    """All nodes in pre-order (iterative, so deep trees cannot exhaust the stack)."""
    stack: list[Expr] = [expr]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, Binary):
            stack.append(node.right)
            stack.append(node.left)
        elif isinstance(node, Unary):
            stack.append(node.arg)


def complexity(expr: Expr) -> int:
    """Number of nodes."""
    return sum(1 for _ in walk(expr))


def depth(expr: Expr) -> int:
    best = 0
    stack: list[tuple[Expr, int]] = [(expr, 1)]
    while stack:
        node, d = stack.pop()
        best = max(best, d)
        if isinstance(node, Binary):
            stack.append((node.left, d + 1))
            stack.append((node.right, d + 1))
        elif isinstance(node, Unary):
            stack.append((node.arg, d + 1))
    return best


def check_limits(expr: Expr) -> Expr:
    """Return ``expr`` if it is within :data:`MAX_NODES` and :data:`MAX_DEPTH`."""
    n = complexity(expr)
    if n > MAX_NODES:
        raise ExpressionError(f"expression has {n} nodes, more than the limit {MAX_NODES}")
    d = depth(expr)
    if d > MAX_DEPTH:
        raise ExpressionError(f"expression is nested {d} deep, more than the limit {MAX_DEPTH}")
    return expr


def variables(expr: Expr) -> set[str]:
    return {n.name for n in walk(expr) if isinstance(n, Var)}


def free_constants(expr: Expr) -> list[float]:
    """Values of the free (fittable) constants, in pre-order."""
    return [n.value for n in walk(expr) if isinstance(n, Const) and not n.fixed]


def with_constants(expr: Expr, values: list[float] | tuple[float, ...]) -> Expr:
    """A copy of ``expr`` with its free constants replaced, in pre-order, by ``values``."""
    it = iter([float(v) for v in values])
    count = len(free_constants(expr))
    if len(values) != count:
        raise ExpressionError(f"expected {count} constant values, got {len(values)}")

    def rebuild(node: Expr) -> Expr:
        if isinstance(node, Const):
            return node if node.fixed else Const(next(it), False)
        if isinstance(node, Unary):
            return Unary(node.op, rebuild(node.arg))
        if isinstance(node, Binary):
            left = rebuild(node.left)
            return Binary(node.op, left, rebuild(node.right))
        return node

    return rebuild(expr)


def fix_all(expr: Expr) -> Expr:
    """A copy in which every constant is fixed."""
    if isinstance(expr, Const):
        return Const(expr.value, True)
    if isinstance(expr, Unary):
        return Unary(expr.op, fix_all(expr.arg))
    if isinstance(expr, Binary):
        return Binary(expr.op, fix_all(expr.left), fix_all(expr.right))
    return expr


def rename(expr: Expr, mapping: dict[str, str]) -> Expr:
    if isinstance(expr, Var):
        return Var(mapping.get(expr.name, expr.name))
    if isinstance(expr, Unary):
        return Unary(expr.op, rename(expr.arg, mapping))
    if isinstance(expr, Binary):
        return Binary(expr.op, rename(expr.left, mapping), rename(expr.right, mapping))
    return expr


def terms(expr: Expr) -> list[Expr]:
    """The additive terms of ``expr``: ``a + b - c`` gives ``[a, b, neg(c)]``."""
    if isinstance(expr, Binary) and expr.op == "add":
        return terms(expr.left) + terms(expr.right)
    if isinstance(expr, Binary) and expr.op == "sub":
        return terms(expr.left) + [_negate(t) for t in terms(expr.right)]
    return [expr]


def _negate(t: Expr) -> Expr:
    if isinstance(t, Unary) and t.op == "neg":
        return t.arg
    if isinstance(t, Const):
        return Const(-t.value, t.fixed)
    return Unary("neg", t)


def sum_of(items: list[Expr]) -> Expr:
    """``items[0] + items[1] + ...`` (a fixed zero for an empty list)."""
    if not items:
        return Const(0.0, True)
    out = items[0]
    for t in items[1:]:
        out = Binary("add", out, t)
    return out


def _factors(expr: Expr) -> list[Expr]:
    if isinstance(expr, Binary) and expr.op == "mul":
        return _factors(expr.left) + _factors(expr.right)
    return [expr]


def canonical(expr: Expr) -> str:
    """A string that identifies the *structure* of ``expr``.

    Free constants are written ``c`` whatever their value; fixed constants keep their
    value. Sums and products are flattened and their operands sorted, so ``c*x + y``
    and ``y + x*c`` have the same canonical form.
    """
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Const):
        return "c" if not expr.fixed else repr(expr.value)
    if isinstance(expr, Unary):
        return f"{expr.op}({canonical(expr.arg)})"
    if expr.op == "add":
        return "add(" + ",".join(sorted(canonical(t) for t in _flatten(expr, "add"))) + ")"
    if expr.op == "mul":
        return "mul(" + ",".join(sorted(canonical(t) for t in _factors(expr))) + ")"
    return f"{expr.op}({canonical(expr.left)},{canonical(expr.right)})"


def _flatten(expr: Expr, op: str) -> list[Expr]:
    if isinstance(expr, Binary) and expr.op == op:
        return _flatten(expr.left, op) + _flatten(expr.right, op)
    return [expr]


def snap_exponents(expr: Expr, tol: float = 0.05, step: float = 0.5) -> Expr:
    """Replace free exponents within ``tol`` of a multiple of ``step`` by that multiple, fixed."""
    if isinstance(expr, Unary):
        return Unary(expr.op, snap_exponents(expr.arg, tol, step))
    if isinstance(expr, Binary):
        left = snap_exponents(expr.left, tol, step)
        right = snap_exponents(expr.right, tol, step)
        if expr.op == "pow" and isinstance(right, Const) and not right.fixed:
            k = round(right.value / step) * step
            if abs(right.value - k) <= tol:
                right = Const(k, True)
        return Binary(expr.op, left, right)
    return expr
