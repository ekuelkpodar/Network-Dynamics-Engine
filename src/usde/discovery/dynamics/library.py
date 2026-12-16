"""Candidate-term libraries for ``dx/dt = f(x)``: each term is an expression tree with a label.

Both backends use the same definitions:

* ``polynomial``: every monomial of the states up to ``degree``, the constant included,
  in PySINDy's ``PolynomialLibrary`` order (graded by total degree; inside a degree, the
  exponent vectors as :func:`itertools.combinations_with_replacement` produces them);
* ``fourier``: ``sin(k*s)`` and ``cos(k*s)`` for ``k = 1 .. n_frequencies`` and every
  state ``s`` (PySINDy's ``FourierLibrary`` order: frequency, then state, sin before cos);
* ``polynomial+fourier``: both (the constant once);
* ``custom``: the constant and the user's terms;
* ``custom_terms`` given with another library are appended to it.

Custom terms are parsed with :func:`usde.expressions.parse` over the state names only:
they may not introduce parameters (a free coefficient is what the regression adds).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np
from numpy.typing import NDArray

from ...expressions import (
    Binary,
    Const,
    Expr,
    ExpressionError,
    Unary,
    Var,
    canonical,
    evaluate,
    parse,
    variables,
)

FloatArray = NDArray[np.float64]

LIBRARIES: tuple[str, ...] = ("polynomial", "fourier", "polynomial+fourier", "custom")


@dataclass(frozen=True)
class Term:
    """One library column: a display label and the expression tree that defines it."""

    label: str
    expr: Expr
    #: which part of the library the term comes from ("bias", "polynomial", "fourier", "custom")
    origin: str


def monomial(states: Sequence[str], powers: Sequence[int]) -> tuple[str, Expr | None]:
    """Label and tree of ``prod states[j] ** powers[j]`` (``None`` tree for the constant)."""
    factors: list[Expr] = []
    labels: list[str] = []
    for s, p in zip(states, powers, strict=True):
        if p == 0:
            continue
        factors.append(Var(s) if p == 1 else Binary("pow", Var(s), Const(float(p), True)))
        labels.append(s if p == 1 else f"{s}^{p}")
    if not factors:
        return "1", None
    expr = factors[0]
    for f in factors[1:]:
        expr = Binary("mul", expr, f)
    return "*".join(labels), expr


def polynomial_powers(n_states: int, degree: int) -> list[tuple[int, ...]]:
    """Exponent vectors of all monomials up to ``degree`` (constant first), PySINDy's order."""
    out: list[tuple[int, ...]] = []
    for d in range(degree + 1):
        for combo in combinations_with_replacement(range(n_states), d):
            p = [0] * n_states
            for j in combo:
                p[j] += 1
            out.append(tuple(p))
    return out


def fourier_term(state: str, k: int, kind: str) -> Term:
    """``sin(k*state)`` or ``cos(k*state)``."""
    arg: Expr = Var(state) if k == 1 else Binary("mul", Const(float(k), True), Var(state))
    label = f"{kind}({state})" if k == 1 else f"{kind}({k}*{state})"
    return Term(label, Unary(kind, arg), "fourier")


def parse_custom(text: str, states: Sequence[str]) -> Expr:
    """Parse one custom term; it must use at least one state and no other name."""
    expr = parse(text, variables=set(states))
    if not variables(expr):
        raise ExpressionError(f"custom term {text!r} uses no state")
    return expr


def build_library(states: Sequence[str], library: str, degree: int, n_frequencies: int = 1,
                  custom_terms: Sequence[str] = ()) -> list[Term]:
    """The library as a list of :class:`Term`; the constant is always the first term."""
    if library not in LIBRARIES:
        raise ValueError(f"unknown library {library!r}; choose one of {list(LIBRARIES)}")
    if library == "custom" and not custom_terms:
        raise ValueError("library 'custom' needs custom_terms")
    terms: list[Term] = [Term("1", Const(1.0, True), "bias")]
    if library in ("polynomial", "polynomial+fourier"):
        for p in polynomial_powers(len(states), degree)[1:]:
            label, expr = monomial(states, p)
            assert expr is not None
            terms.append(Term(label, expr, "polynomial"))
    if library in ("fourier", "polynomial+fourier"):
        for k in range(1, n_frequencies + 1):
            for s in states:
                terms.append(fourier_term(s, k, "sin"))
                terms.append(fourier_term(s, k, "cos"))
    seen = {canonical(t.expr) for t in terms}
    for text in custom_terms:
        expr = parse_custom(text, states)
        c = canonical(expr)
        if c in seen:
            raise ValueError(f"custom term {text!r} is already in the library")
        seen.add(c)
        terms.append(Term(text.strip(), expr, "custom"))
    return terms


def library_matrix(terms: Sequence[Term], env: Mapping[str, FloatArray], n: int) -> FloatArray:
    """The ``n x len(terms)`` matrix of term values, evaluated with :func:`usde.expressions.evaluate`."""
    cols = [np.broadcast_to(evaluate(t.expr, env), (n,)).astype(np.float64) for t in terms]
    return np.column_stack(cols) if cols else np.zeros((n, 0))


def term_expression(coef: float, term: Term) -> Expr:
    """``coef * term`` (just ``coef`` for the constant) with the coefficient as a free constant."""
    c = Const(float(coef), False)
    return c if term.origin == "bias" else Binary("mul", c, term.expr)


def parameter_name(state: str, term: Term, used: set[str]) -> str:
    """A unique identifier for the coefficient of ``term`` in the equation of ``state``.

    The name is ``c_<state>__<term>``, with the term label reduced to letters, digits
    and underscores (``x*y`` -> ``x_y``, ``x^2`` -> ``x2``, ``sin(2*x)`` -> ``sin_2_x``).
    """
    lab = term.label
    for a, b in (("^", ""), ("*", "_"), ("(", "_"), (")", ""), (" ", ""), ("/", "_over_"), ("+", "_plus_"),
                 ("-", "_minus_"), (".", "p")):
        lab = lab.replace(a, b)
    lab = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in lab).strip("_") or "term"
    base = f"c_{state}__{lab}"
    name, k = base, 2
    while name in used:
        name, k = f"{base}_{k}", k + 1
    used.add(name)
    return name


__all__ = ["LIBRARIES", "Term", "build_library", "fourier_term", "library_matrix", "monomial", "parameter_name",
           "parse_custom", "polynomial_powers", "term_expression"]
