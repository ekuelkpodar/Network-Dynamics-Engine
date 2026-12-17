"""Validated expression trees: parse, evaluate, serialise, export and check units.

This is the only representation of equations in USDE. See :mod:`.nodes` for the
node types and limits, :mod:`.parse` for the safe parser, :mod:`.evaluate` for
NumPy evaluation.
"""

from .evaluate import evaluate
from .export import to_infix, to_latex, to_python, to_sympy
from .nodes import (
    BINARY_OPS,
    MAX_CHARS,
    MAX_DEPTH,
    MAX_NODES,
    UNARY_OPS,
    Binary,
    Const,
    Expr,
    ExpressionError,
    Unary,
    Var,
    canonical,
    check_limits,
    complexity,
    depth,
    fix_all,
    free_constants,
    rename,
    snap_exponents,
    sum_of,
    terms,
    variables,
    walk,
    with_constants,
)
from .parse import parse
from .serialize import from_dict, from_json, to_dict, to_json
from .units import DIMENSIONLESS, Dims, check_units, parse_unit

constants = free_constants

__all__ = [
    "BINARY_OPS", "DIMENSIONLESS", "MAX_CHARS", "MAX_DEPTH", "MAX_NODES", "UNARY_OPS", "Binary", "Const",
    "Dims", "Expr", "ExpressionError", "Unary", "Var", "canonical", "check_limits", "check_units",
    "complexity", "constants", "depth", "evaluate", "fix_all", "free_constants", "from_dict", "from_json",
    "parse", "parse_unit", "rename", "snap_exponents", "sum_of", "terms", "to_dict", "to_infix", "to_json",
    "to_latex", "to_python", "to_sympy", "variables", "walk", "with_constants",
]
