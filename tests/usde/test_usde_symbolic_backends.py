"""D11 backends: PySR text conversion (no Julia), gplearn program conversion, STLSQ, templates."""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pytest

from usde.discovery.symbolic import gplearn_backend, pysr_backend
from usde.discovery.symbolic.common import compile_expr, fit_constants
from usde.discovery.symbolic.sparse import fit_sparse, stlsq
from usde.discovery.symbolic.templates import fit_templates
from usde.expressions import (
    Binary,
    Const,
    ExpressionError,
    canonical,
    evaluate,
    free_constants,
    parse,
)

# ------------------------------------------------------------------ PySR


def test_pysr_not_imported_and_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USDE_ENABLE_PYSR", raising=False)
    ok, why = pysr_backend.available()
    assert not ok and "USDE_ENABLE_PYSR=1" in why
    assert "pysr" not in sys.modules
    with pytest.raises(RuntimeError):
        pysr_backend.fit_pysr({}, np.zeros(3), [], 0)


@pytest.mark.parametrize("text, names, env, expected", [
    ("((x0 * 2.5) + square(x1)) - -0.3", ["a", "b"], {"a": 2.0, "b": 3.0}, 2.0 * 2.5 + 9.0 + 0.3),
    ("cube(x0) / inv(x1)", ["a", "b"], {"a": 2.0, "b": 4.0}, 8.0 * 4.0),
    ("neg(exp(x0 * -0.5)) + 1.0", ["t"], {"t": 2.0}, 1.0 - np.exp(-1.0)),
    ("(x0 ^ 2.0) * 1.5e-1", ["v"], {"v": 3.0}, 0.9 * 1.5),
    ("safe_log(x0) + safe_sqrt(x1)", ["a", "b"], {"a": np.e, "b": 4.0}, 3.0),
    ("pressure * 2.0", ["pressure"], {"pressure": 5.0}, 10.0),
])
def test_pysr_to_expr(text: str, names: list[str], env: dict[str, float], expected: float) -> None:
    e = pysr_backend.pysr_to_expr(text, names)
    assert float(evaluate(e, env)) == pytest.approx(expected)
    assert all(not c.fixed for c in _consts(e))  # PySR fits every number


def _consts(e: object) -> list[Const]:
    from usde.expressions import walk

    return [n for n in walk(e) if isinstance(n, Const)]  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [
    "__import__(x0)", "os.system(x0)", "foo(x0)", "x5 + 1.0", "x0; x1", "x0.real",
])
def test_pysr_to_expr_refuses(bad: str) -> None:
    with pytest.raises(ExpressionError):
        pysr_backend.pysr_to_expr(bad, ["a", "b"])


# ---------------------------------------------------------------- gplearn


@dataclass
class FakeFunction:
    """Stands in for gplearn's ``_Function``: the converter reads only name and arity."""

    name: str
    arity: int


def test_gplearn_program_conversion_from_list() -> None:
    add, mul, log, sqrt, inv, neg, div = (FakeFunction("add", 2), FakeFunction("mul", 2),
                                          FakeFunction("log", 1), FakeFunction("sqrt", 1),
                                          FakeFunction("inv", 1), FakeFunction("neg", 1),
                                          FakeFunction("div", 2))
    prog = [add, mul, 0, 2.5, add, log, 1, add, sqrt, 0, div, inv, 1, neg, 1]
    e = gplearn_backend.program_to_expr(prog, ["a", "b"])
    a, b = 4.0, -2.0
    want = a * 2.5 + np.log(abs(b)) + np.sqrt(abs(a)) + (1 / b) / (-b)
    assert float(evaluate(e, {"a": a, "b": b})) == pytest.approx(want)
    assert free_constants(e) == [2.5]
    with pytest.raises(ExpressionError):
        gplearn_backend.program_to_expr([add, 0], ["a"])  # ends early
    with pytest.raises(ExpressionError):
        gplearn_backend.program_to_expr([0, 1], ["a", "b"])  # trailing nodes
    with pytest.raises(ExpressionError):
        gplearn_backend.program_to_expr([FakeFunction("tan", 1), 0], ["a"])
    with pytest.raises(ExpressionError):
        gplearn_backend.program_to_expr([3], ["a"])


def test_gplearn_real_run_converts_programs() -> None:
    pytest.importorskip("gplearn")
    rng = np.random.default_rng(0)
    x1, x2 = rng.uniform(1, 3, 80), rng.uniform(1, 3, 80)
    y = 2 * x1 + x2
    cands = gplearn_backend.fit_gplearn({"x1": x1, "x2": x2}, y, ["x1", "x2"], seed=1,
                                        population=100, generations=3)
    assert cands and all(c.backend == "gplearn" for c in cands)
    from gplearn.genetic import SymbolicRegressor

    # the first candidate is gplearn's best program; its conversion predicts what gplearn predicts
    model = SymbolicRegressor(population_size=100, generations=3, random_state=1, n_jobs=1,
                              function_set=gplearn_backend.FUNCTION_SET)
    X = np.column_stack([x1, x2])
    model.fit(X, y)
    pred = evaluate(cands[0].expr, {"x1": x1, "x2": x2})
    np.testing.assert_allclose(np.broadcast_to(pred, y.shape), model.predict(X), rtol=1e-6, atol=1e-6)


# ------------------------------------------------------------- core fits


def test_compile_matches_evaluate_and_refit() -> None:
    e = parse("1.0*exp(0.1*x) + 0.5*x**2")
    x = np.linspace(0, 2, 50)
    c = np.asarray(free_constants(e))
    np.testing.assert_allclose(compile_expr(e)(c, {"x": x}), evaluate(e, {"x": x}))
    y = 3.0 * np.exp(0.8 * x) - 0.2 * x**2
    fitted = fit_constants(e, {"x": x}, y)
    np.testing.assert_allclose(free_constants(fitted), [3.0, 0.8, -0.2], rtol=1e-5)


def test_stlsq_recovers_sparse_coefficients() -> None:
    rng = np.random.default_rng(0)
    theta = rng.normal(size=(200, 6))
    coef = np.array([0.0, 1.5, 0.0, -2.0, 0.0, 0.0])
    y = theta @ coef + 0.01 * rng.normal(size=200)
    got = stlsq(theta, y, threshold=0.1)
    assert np.flatnonzero(got).tolist() == [1, 3]
    np.testing.assert_allclose(got[[1, 3]], [1.5, -2.0], atol=0.01)
    both = stlsq(theta, np.column_stack([y, y]), threshold=0.1, ridge=1e-6)
    assert both.shape == (6, 2)


def test_sparse_finds_interaction_support() -> None:
    rng = np.random.default_rng(1)
    env = {"a": rng.uniform(1, 2, 120), "b": rng.uniform(1, 2, 120)}
    y = 3 * env["a"] * env["b"] + 1.0
    cands = fit_sparse(env, y, ["a", "b"], positive={"a", "b"}, nonzero={"a", "b"})
    target = canonical(parse("1.0 + 3.0*(a*b)"))
    assert target in {canonical(c.expr) for c in cands}


def test_templates_logistic_and_sinusoid() -> None:
    x = np.linspace(-3, 5, 200)
    y = 4.0 / (1 + np.exp(-1.7 * (x - 1.0)))
    cands = fit_templates({"x": x}, y, ["x"], positive=set(), nonzero=set(), families=["logistic"])
    assert len(cands) == 1
    np.testing.assert_allclose(evaluate(cands[0].expr, {"x": x}), y, atol=1e-6)
    s = 2.0 * np.sin(1.3 * x + 0.4) + 0.5
    cands = fit_templates({"x": x}, s, ["x"], set(), set(), families=["sinusoid+offset"])
    np.testing.assert_allclose(evaluate(cands[0].expr, {"x": x}), s, atol=1e-6)


def test_power_product_template() -> None:
    rng = np.random.default_rng(2)
    env = {"m": rng.uniform(1, 5, 100), "r": rng.uniform(1, 5, 100)}
    y = 6.7 * env["m"] * env["r"] ** -2.0
    cands = fit_templates(env, y, ["m", "r"], positive={"m", "r"}, nonzero={"m", "r"},
                          families=["power-product"])
    assert len(cands) == 1
    np.testing.assert_allclose(free_constants(cands[0].expr), [6.7, 1.0, -2.0], rtol=1e-6)
    tree = cands[0].expr
    assert isinstance(tree, Binary) and tree.op == "mul"
