"""Symbolic-recovery benchmark: structural comparison and one quick case end to end."""

from __future__ import annotations

import pytest

from usde.benchmarks import symbolic_recovery as sr
from usde.expressions import parse

pytest.importorskip("sympy")


def _vars(e: object) -> list[object]:
    from usde.expressions import Var, walk

    return [n for n in walk(e) if isinstance(n, Var)]  # type: ignore[arg-type]


@pytest.mark.parametrize("a, b, same", [
    ("2.1*x + 0.9", "3.0 + 5.5*x", True),
    ("1.5*x**2", "0.7*x**3", False),
    ("4.3/x**2", "4.29*x**(-2)", True),
    ("5.2/(1 + exp(-2.3*(x - 1.1)))", "4.9/(1 + exp(-(2.0*(x - 0.8))))", True),
    ("2.0*exp(0.5*x)", "2.0*exp(0.5*x) + 1.0", False),
    ("1.7*x1*x2", "x2*(0.3*x1)", True),
])
def test_same_structure(a: str, b: str, same: bool) -> None:
    assert sr.same_structure(parse(a), parse(b)) is same


def test_cases_are_well_formed() -> None:
    assert len(sr.CASES) == 9
    names = {c.name for c in sr.CASES}
    assert {"linear", "quadratic", "exponential", "power law", "logistic", "sinusoid", "interaction",
            "inverse square", "power + decay"} == names
    assert set(sr.QUICK_CASES) <= names
    for c in sr.CASES:
        frame, truth = sr.make_data(c)
        assert len(frame) == c.n and "y" in frame
        assert set(c.ranges) == {v.name for v in _vars(truth)}


def test_run_case_and_markdown() -> None:
    case = next(c for c in sr.CASES if c.name == "power law")
    row = sr.run_case(case, ["templates", "sparse"], n_bootstrap=5)
    assert row["recovered"] is True and row["on_front"] is True
    assert row["nrmse_inside"] is not None and row["nrmse_inside"] < 0.05
    md = sr.to_markdown([row])
    assert md.startswith("| case |") and "power law" in md and "1 of 1" in md
