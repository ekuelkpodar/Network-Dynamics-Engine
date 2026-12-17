"""Physical units as dimension vectors, and a consistency check for expression trees.

A unit string such as ``"kg*m/s^2"`` or ``"1/day"`` is read into exponents of the
seven SI base dimensions (plus a dimension for counts of individuals, so that
"people/day" is not confused with "1/day"). A free constant may carry any units: a
fitted coefficient absorbs them. So a check can say *consistent*, *inconsistent*, or
*undetermined* when free constants make the result's dimension unknowable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .nodes import Const, Expr, Unary, Var

BASE = ("m", "kg", "s", "A", "K", "mol", "cd", "count")

_DERIVED: dict[str, dict[str, Fraction]] = {
    "N": {"kg": Fraction(1), "m": Fraction(1), "s": Fraction(-2)},
    "J": {"kg": Fraction(1), "m": Fraction(2), "s": Fraction(-2)},
    "W": {"kg": Fraction(1), "m": Fraction(2), "s": Fraction(-3)},
    "Pa": {"kg": Fraction(1), "m": Fraction(-1), "s": Fraction(-2)},
    "Hz": {"s": Fraction(-1)},
    "g": {"kg": Fraction(1)},
    "min": {"s": Fraction(1)}, "h": {"s": Fraction(1)}, "hour": {"s": Fraction(1)},
    "day": {"s": Fraction(1)}, "d": {"s": Fraction(1)}, "week": {"s": Fraction(1)}, "year": {"s": Fraction(1)},
    "km": {"m": Fraction(1)}, "cm": {"m": Fraction(1)}, "mm": {"m": Fraction(1)},
    "L": {"m": Fraction(3)},
    "people": {"count": Fraction(1)}, "persons": {"count": Fraction(1)}, "cases": {"count": Fraction(1)},
    "individuals": {"count": Fraction(1)}, "nodes": {"count": Fraction(1)},
}


@dataclass(frozen=True)
class Dims:
    """Exponents of the base dimensions; ``Dims()`` is dimensionless."""

    exps: tuple[Fraction, ...] = tuple(Fraction(0) for _ in BASE)

    def __mul__(self, other: Dims) -> Dims:
        return Dims(tuple(a + b for a, b in zip(self.exps, other.exps, strict=True)))

    def __truediv__(self, other: Dims) -> Dims:
        return Dims(tuple(a - b for a, b in zip(self.exps, other.exps, strict=True)))

    def __pow__(self, k: Fraction) -> Dims:
        return Dims(tuple(a * k for a in self.exps))

    @property
    def dimensionless(self) -> bool:
        return all(e == 0 for e in self.exps)

    def __str__(self) -> str:
        parts = [f"{b}^{e}" if e != 1 else b for b, e in zip(BASE, self.exps, strict=True) if e != 0]
        return "*".join(parts) or "1"


DIMENSIONLESS = Dims()
_TOKEN = re.compile(r"\s*([A-Za-z]+|\d+(?:\.\d+)?|[*/^()\-])")


def parse_unit(text: str) -> Dims:
    """Read a unit string (``"m/s^2"``, ``"kg*m^2/s^2"``, ``"1/day"``, ``"1"``)."""
    s = text.strip()
    if s in ("", "1", "-", "dimensionless"):
        return DIMENSIONLESS
    pos = 0
    tokens: list[str] = []
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot read unit {text!r}")
        tokens.append(m.group(1))
        pos = m.end()
    result = DIMENSIONLESS
    sign = 1
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "*":
            sign = 1
            i += 1
            continue
        if t == "/":
            sign = -1
            i += 1
            continue
        if t in ("(", ")"):
            raise ValueError(f"parentheses are not supported in units: {text!r}")
        base = _symbol(t, text)
        power = Fraction(1)
        if i + 1 < len(tokens) and tokens[i + 1] == "^":
            neg = i + 2 < len(tokens) and tokens[i + 2] == "-"
            j = i + 3 if neg else i + 2
            if j >= len(tokens):
                raise ValueError(f"missing exponent in unit {text!r}")
            power = Fraction(tokens[j]) * (-1 if neg else 1)
            i = j + 1
        else:
            i += 1
        result = result * (base ** (power * sign))
    return result


def _symbol(t: str, text: str) -> Dims:
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return DIMENSIONLESS  # numeric factors such as the 1 in 1/day
    if t in BASE:
        return Dims(tuple(Fraction(1) if b == t else Fraction(0) for b in BASE))
    if t in _DERIVED:
        d = _DERIVED[t]
        return Dims(tuple(d.get(b, Fraction(0)) for b in BASE))
    raise ValueError(f"unknown unit {t!r} in {text!r}")


Verdict = Literal["consistent", "inconsistent", "undetermined"]


def check_units(expr: Expr, units: dict[str, Dims], target: Dims | None = None) -> tuple[Verdict, str]:
    """Check that ``expr`` is dimensionally sound and, if given, has the ``target`` dimension.

    Variables missing from ``units`` make the verdict "undetermined".
    """
    problems: list[str] = []

    def go(node: Expr) -> Dims | None:  # None = unknown (free constant involved)
        if isinstance(node, Var):
            return units.get(node.name)
        if isinstance(node, Const):
            return DIMENSIONLESS if node.fixed else None
        if isinstance(node, Unary):
            a = go(node.arg)
            if node.op in ("neg", "abs"):
                return a
            if node.op == "square":
                return None if a is None else a ** Fraction(2)
            if node.op == "cube":
                return None if a is None else a ** Fraction(3)
            if node.op == "sqrt":
                return None if a is None else a ** Fraction(1, 2)
            if node.op == "inv":
                return None if a is None else DIMENSIONLESS / a
            if a is not None and not a.dimensionless:
                problems.append(f"{node.op} of a quantity with units {a}")
            return DIMENSIONLESS
        a, b = go(node.left), go(node.right)
        if node.op in ("add", "sub"):
            if a is not None and b is not None and a != b:
                problems.append(f"adding {a} to {b}")
            return a if a is not None else b
        if node.op == "mul":
            return None if a is None or b is None else a * b
        if node.op == "div":
            return None if a is None or b is None else a / b
        # pow
        if b is not None and not b.dimensionless:
            problems.append(f"exponent with units {b}")
        if isinstance(node.right, Const):
            return None if a is None else a ** Fraction(node.right.value).limit_denominator(1000)
        if a is not None and not a.dimensionless:
            problems.append(f"{a} raised to a fitted power")
        return None if a is None else DIMENSIONLESS

    result = go(expr)
    if problems:
        return "inconsistent", "; ".join(problems)
    if target is None:
        return "consistent", "no units for the target; internal consistency only"
    if result is None:
        return "undetermined", "fitted constants can carry any units, so the result's units are not fixed"
    if result != target:
        return "inconsistent", f"expression has units {result}, target has {target}"
    return "consistent", f"units {result}"
