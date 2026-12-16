"""JSON form of expression trees, validated on the way in."""

from __future__ import annotations

import json
from typing import Any

from .nodes import (
    BINARY_OPS,
    MAX_DEPTH,
    MAX_NODES,
    UNARY_OPS,
    Binary,
    Const,
    Expr,
    ExpressionError,
    Unary,
    Var,
)


def to_dict(expr: Expr) -> dict[str, Any]:
    if isinstance(expr, Var):
        return {"type": "var", "name": expr.name}
    if isinstance(expr, Const):
        return {"type": "const", "value": expr.value, "fixed": expr.fixed}
    if isinstance(expr, Unary):
        return {"type": "unary", "op": expr.op, "arg": to_dict(expr.arg)}
    return {"type": "binary", "op": expr.op, "left": to_dict(expr.left), "right": to_dict(expr.right)}


def from_dict(data: Any) -> Expr:
    """Rebuild a tree from :func:`to_dict` output, checking every field and the size limits."""
    count = [0]

    def build(d: Any, level: int) -> Expr:
        if level > MAX_DEPTH:
            raise ExpressionError(f"expression nested more than {MAX_DEPTH} deep")
        count[0] += 1
        if count[0] > MAX_NODES:
            raise ExpressionError(f"expression has more than {MAX_NODES} nodes")
        if not isinstance(d, dict):
            raise ExpressionError("expression node must be an object")
        kind = d.get("type")
        if kind == "var":
            _keys(d, {"type", "name"})
            return Var(d["name"])
        if kind == "const":
            _keys(d, {"type", "value", "fixed"}, optional={"fixed"})
            fixed = d.get("fixed", False)
            if not isinstance(fixed, bool):
                raise ExpressionError("'fixed' must be true or false")
            return Const(d["value"], fixed)
        if kind == "unary":
            _keys(d, {"type", "op", "arg"})
            if d["op"] not in UNARY_OPS:
                raise ExpressionError(f"unknown unary operation {d['op']!r}")
            return Unary(d["op"], build(d["arg"], level + 1))
        if kind == "binary":
            _keys(d, {"type", "op", "left", "right"})
            if d["op"] not in BINARY_OPS:
                raise ExpressionError(f"unknown binary operation {d['op']!r}")
            return Binary(d["op"], build(d["left"], level + 1), build(d["right"], level + 1))
        raise ExpressionError(f"unknown node type {kind!r}")

    return build(data, 1)


def _keys(d: dict[str, Any], allowed: set[str], optional: set[str] | None = None) -> None:
    extra = set(d) - allowed
    if extra:
        raise ExpressionError(f"unexpected field(s) {sorted(extra)}")
    missing = allowed - (optional or set()) - set(d)
    if missing:
        raise ExpressionError(f"missing field(s) {sorted(missing)}")


def to_json(expr: Expr) -> str:
    return json.dumps(to_dict(expr), sort_keys=True)


def from_json(text: str) -> Expr:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as e:
        raise ExpressionError(f"invalid JSON: {e.__class__.__name__}") from None
    return from_dict(data)
