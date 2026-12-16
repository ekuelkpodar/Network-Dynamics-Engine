"""Expression trees: safe parsing, evaluation, JSON round trip, constants, units, snapping."""

from __future__ import annotations

import numpy as np
import pytest

from usde.expressions import (
    Binary,
    Const,
    ExpressionError,
    Var,
    canonical,
    check_units,
    evaluate,
    free_constants,
    from_dict,
    from_json,
    parse,
    parse_unit,
    snap_exponents,
    to_dict,
    to_json,
    to_latex,
)

HOSTILE = [
    "__import__('os').system('echo hi')",
    "x.__class__",
    "open('f')",
    "lambda: 1",
    "[x for x in y]",
    "x if y else z",
    "x; y",
    "eval('1')",
    "x[0]",
    "{'a': 1}",
    "x == y",
    "f(x)",
    "exp(x, y)",
    "'text'",
    "x @ y",
]


@pytest.mark.parametrize("text", HOSTILE)
def test_usde_expressions_parser_rejects_non_arithmetic(text: str) -> None:
    with pytest.raises(ExpressionError):
        parse(text)


def test_usde_expressions_parse_and_evaluate() -> None:
    e = parse("2.5*x^2 - 1 + sin(y)/ln(z)")
    x, y, z = np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([np.e, np.e])
    got = evaluate(e, {"x": x, "y": y, "z": z})
    assert np.allclose(got, 2.5 * x**2 - 1 + np.sin(y) / np.log(z))
    with pytest.raises(ExpressionError):
        parse("x + w", variables={"x"})
    with pytest.raises(ExpressionError):
        evaluate(parse("x + w"), {"x": 1.0})


def test_usde_expressions_limits() -> None:
    with pytest.raises(ExpressionError):
        parse("x" + "+x" * 5000)
    with pytest.raises(ExpressionError):
        parse("(" * 100 + "x" + ")" * 100 + "+" + "sin(" * 80 + "x" + ")" * 80)


def test_usde_expressions_json_round_trip_and_validation() -> None:
    e = parse("3.2*exp(-0.5*t) + 1")
    assert canonical(from_json(to_json(e))) == canonical(e)
    assert from_dict(to_dict(e)) == e
    bad = {"type": "unary", "op": "system", "arg": {"type": "var", "name": "x"}}
    with pytest.raises(ExpressionError):
        from_dict(bad)
    with pytest.raises(ExpressionError):
        from_dict({"type": "var", "name": "x", "extra": 1})
    with pytest.raises(ExpressionError):
        from_dict({"type": "const", "value": float("nan")})


def test_usde_expressions_fixed_constants_are_structure() -> None:
    e = parse("2*x**2 + 0.7*x")
    free = free_constants(e)
    assert free == [0.7]
    assert canonical(parse("2*x**2 + 0.3*x")) == canonical(e)
    assert canonical(parse("3*x**2 + 0.3*x")) != canonical(e)


def test_usde_expressions_snap_exponents() -> None:
    e = Binary("pow", Var("x"), Const(1.52))
    snapped = snap_exponents(e)
    assert isinstance(snapped, Binary) and isinstance(snapped.right, Const)
    assert snapped.right.value == 1.5 and snapped.right.fixed
    far = snap_exponents(Binary("pow", Var("x"), Const(1.3)))
    assert isinstance(far, Binary) and isinstance(far.right, Const) and far.right.value == 1.3


def test_usde_expressions_units() -> None:
    units = {k: parse_unit(v) for k, v in {"x": "m", "t": "s", "v": "m/s"}.items()}
    m = parse_unit("m")
    assert check_units(parse("v*t"), units, m)[0] == "consistent"
    assert check_units(parse("x + t"), units, m)[0] == "inconsistent"
    assert check_units(parse("exp(x)"), units, m)[0] == "inconsistent"
    assert check_units(parse("1.3*x"), units, m)[0] in ("consistent", "undetermined")


def test_usde_expressions_latex_is_text() -> None:
    assert "x" in to_latex(parse("x^2 + 1"))
