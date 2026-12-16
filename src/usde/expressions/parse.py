"""Parse arithmetic text into an expression tree, safely.

The text is read with Python's :mod:`ast` parser and the resulting syntax tree is
walked node by node; anything that is not a number, an allowed name, one of the five
arithmetic operators or a call of an allowed operation is refused. Nothing is ever
evaluated or executed. Both infix text (``2.5*x**2 - 1``, ``^`` read as ``**``) and
the prefix call style some backends print (``add(mul(X0, 2.5), -1.0)``) are accepted.
"""

from __future__ import annotations

import ast
import math

from .nodes import (
    BINARY_OPS,
    MAX_CHARS,
    UNARY_OPS,
    Binary,
    Const,
    Expr,
    ExpressionError,
    Unary,
    Var,
    check_limits,
)

_BINOP = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow"}

#: other names of the allowed operations
ALIASES: dict[str, str] = {
    "ln": "log", "sq": "square", "pow": "pow", "power": "pow", "multiply": "mul",
    "subtract": "sub", "divide": "div", "negate": "neg", "absolute": "abs", "reciprocal": "inv",
}

#: named fixed constants, used when the name is not also a variable
NAMED_CONSTANTS = {"pi": math.pi, "e": math.e}


def parse(
    text: str,
    *,
    variables: set[str] | frozenset[str] | None = None,
    rename: dict[str, str] | None = None,
    integers_fixed: bool = True,
) -> Expr:
    """Parse ``text`` into an :data:`~usde.expressions.nodes.Expr`.

    ``variables`` restricts which names may appear (after ``rename`` is applied).
    Integer literals become fixed constants when ``integers_fixed`` (so the 2 in
    ``x**2`` is structure); decimal literals become free constants.
    """
    if not isinstance(text, str):
        raise ExpressionError("expression must be text")
    if len(text) > MAX_CHARS:
        raise ExpressionError(f"expression longer than {MAX_CHARS} characters")
    if any(ch in text for ch in ";\n\r\\@`'\"[]{}:=<>!&|~#$"):
        raise ExpressionError("expression contains characters that are not arithmetic")
    src = text.replace("^", "**").strip()
    if not src:
        raise ExpressionError("empty expression")
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, RecursionError, MemoryError, ValueError) as e:
        raise ExpressionError(f"not a valid expression: {e.__class__.__name__}") from None
    rn = rename or {}

    def conv(node: ast.AST, d: int) -> Expr:
        if d > 200:
            raise ExpressionError("expression nested too deeply")
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise ExpressionError(f"only numbers are allowed as literals, got {type(v).__name__}")
            if not math.isfinite(float(v)):
                raise ExpressionError("non-finite literal")
            fixed = integers_fixed and isinstance(v, int)
            return Const(float(v), fixed)
        if isinstance(node, ast.Name):
            name = rn.get(node.id, node.id)
            if variables is not None and name not in variables:
                if name in NAMED_CONSTANTS:
                    return Const(NAMED_CONSTANTS[name], True)
                raise ExpressionError(f"unknown name {node.id!r}")
            if variables is None and name in NAMED_CONSTANTS:
                return Const(NAMED_CONSTANTS[name], True)
            return Var(name)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                inner = conv(node.operand, d + 1)
                if isinstance(inner, Const):
                    return Const(-inner.value, inner.fixed)
                return Unary("neg", inner)
            if isinstance(node.op, ast.UAdd):
                return conv(node.operand, d + 1)
            raise ExpressionError("only + and - are allowed as unary operators")
        if isinstance(node, ast.BinOp):
            op = _BINOP.get(type(node.op))
            if op is None:
                raise ExpressionError(f"operator {type(node.op).__name__} is not allowed")
            return Binary(op, conv(node.left, d + 1), conv(node.right, d + 1))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ExpressionError("only calls of allowed operations by name are allowed")
            fname = ALIASES.get(node.func.id, node.func.id)
            args = [conv(a, d + 1) for a in node.args]
            if fname in UNARY_OPS and len(args) == 1:
                return Unary(fname, args[0])
            if fname in BINARY_OPS and len(args) == 2:
                return Binary(fname, args[0], args[1])
            raise ExpressionError(f"call of {node.func.id!r} with {len(args)} argument(s) is not allowed")
        raise ExpressionError(f"{type(node).__name__} is not allowed in an expression")

    try:
        out = conv(tree.body, 0)
    except RecursionError:
        raise ExpressionError("expression nested too deeply") from None
    return check_limits(out)
