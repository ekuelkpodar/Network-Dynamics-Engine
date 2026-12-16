"""Exports of expression trees: infix text, LaTeX, SymPy objects and Python source text.

None of these is ever executed by USDE. The Python export is text for a user to read
or paste; the SymPy export builds SymPy objects directly from the tree (it never
parses a string).
"""

from __future__ import annotations

from typing import Any

from .nodes import Const, Expr, Unary, Var

_PREC = {"add": 1, "sub": 1, "mul": 2, "div": 2, "neg": 3, "pow": 4}


def _num(v: float, digits: int = 6) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return f"{v:.{digits}g}"


def to_infix(expr: Expr, digits: int = 6) -> str:
    """Readable infix text that :func:`usde.expressions.parse` reads back."""

    def go(node: Expr, parent: int) -> str:
        if isinstance(node, Var):
            return node.name
        if isinstance(node, Const):
            s = _num(node.value, digits)
            return f"({s})" if node.value < 0 and parent > 1 else s
        if isinstance(node, Unary):
            if node.op == "neg":
                s = "-" + go(node.arg, _PREC["neg"])
                return f"({s})" if parent >= _PREC["neg"] else s
            return f"{node.op}({go(node.arg, 0)})"
        p = _PREC[node.op]
        if node.op == "pow":
            s = f"{go(node.left, p + 1)}**{go(node.right, p + 1)}"
        else:
            sym = {"add": " + ", "sub": " - ", "mul": "*", "div": "/"}[node.op]
            right_p = p + 1 if node.op in ("sub", "div") else p
            s = f"{go(node.left, p)}{sym}{go(node.right, right_p)}"
        return f"({s})" if p < parent else s

    return go(expr, 0)


def to_latex(expr: Expr, digits: int = 4) -> str:
    def go(node: Expr, parent: int) -> str:
        if isinstance(node, Var):
            n = node.name
            if "_" in n:
                head, tail = n.split("_", 1)
                return f"{head}_{{{tail}}}"
            return n if len(n) == 1 else rf"\mathrm{{{n}}}"
        if isinstance(node, Const):
            s = _num(node.value, digits)
            if "e" in s:
                m, ex = s.split("e")
                s = rf"{m} \times 10^{{{int(ex)}}}"
            return f"\\left({s}\\right)" if node.value < 0 and parent > 1 else s
        if isinstance(node, Unary):
            a = go(node.arg, 0)
            if node.op == "neg":
                s = "-" + go(node.arg, _PREC["neg"])
                return f"\\left({s}\\right)" if parent >= _PREC["neg"] else s
            if node.op == "sqrt":
                return rf"\sqrt{{{a}}}"
            if node.op == "abs":
                return rf"\left|{a}\right|"
            if node.op == "square":
                return f"{go(node.arg, 5)}^{{2}}"
            if node.op == "cube":
                return f"{go(node.arg, 5)}^{{3}}"
            if node.op == "inv":
                return rf"\frac{{1}}{{{a}}}"
            return rf"\{node.op}\left({a}\right)"
        p = _PREC[node.op]
        if node.op == "div":
            return rf"\frac{{{go(node.left, 0)}}}{{{go(node.right, 0)}}}"
        if node.op == "pow":
            s = f"{go(node.left, 5)}^{{{go(node.right, 0)}}}"
        elif node.op == "mul":
            s = rf"{go(node.left, p)} \, {go(node.right, p)}"
        else:
            sym = " + " if node.op == "add" else " - "
            s = f"{go(node.left, p)}{sym}{go(node.right, p + (1 if node.op == 'sub' else 0))}"
        return f"\\left({s}\\right)" if p < parent else s

    return go(expr, 0)


def to_python(expr: Expr) -> str:
    """Python/NumPy source text for the expression (``np.exp(x)``). It is never executed here."""

    def go(node: Expr) -> str:
        if isinstance(node, Var):
            return node.name
        if isinstance(node, Const):
            return repr(node.value)
        if isinstance(node, Unary):
            a = go(node.arg)
            special = {"neg": f"(-{a})", "square": f"({a})**2", "cube": f"({a})**3", "inv": f"(1.0/({a}))",
                       "abs": f"np.abs({a})"}
            return special.get(node.op, f"np.{node.op}({a})")
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "**"}[node.op]
        return f"({go(node.left)} {sym} {go(node.right)})"

    return go(expr)


def to_sympy(expr: Expr) -> Any:
    """A SymPy expression built node by node (needs the ``symbolic`` extra)."""
    import sympy as sp

    def go(node: Expr) -> Any:
        if isinstance(node, Var):
            return sp.Symbol(node.name)
        if isinstance(node, Const):
            v = node.value
            return sp.Integer(int(v)) if node.fixed and v == int(v) else sp.Float(v)
        if isinstance(node, Unary):
            a = go(node.arg)
            table: dict[str, Any] = {
                "neg": lambda x: -x, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "sin": sp.sin,
                "cos": sp.cos, "tanh": sp.tanh, "abs": sp.Abs, "square": lambda x: x**2,
                "cube": lambda x: x**3, "inv": lambda x: 1 / x,
            }
            return table[node.op](a)
        a, b = go(node.left), go(node.right)
        if node.op == "add":
            return a + b
        if node.op == "sub":
            return a - b
        if node.op == "mul":
            return a * b
        if node.op == "div":
            return a / b
        return a**b

    return go(expr)
