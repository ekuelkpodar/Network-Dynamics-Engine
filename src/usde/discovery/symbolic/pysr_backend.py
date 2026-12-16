"""PySR backend (off by default: needs Julia and USDE_ENABLE_PYSR=1).

PySR runs a Julia search; importing the ``pysr`` package installs and starts Julia,
which can download hundreds of megabytes. So it is never imported at module import
time, and the backend is reported "unavailable" unless the environment variable
``USDE_ENABLE_PYSR=1`` is set *and* PySR can be imported.

PySR's equations are text such as ``((x0 * 2.5) + square(x1)) - -0.3``. They are
converted by :func:`pysr_to_expr`, which renames PySR's operator and variable names
and then uses :func:`usde.expressions.parse` (a safe parser that never evaluates the
text).
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ...expressions import Expr, ExpressionError, parse
from .common import Candidate

FloatArray = NDArray[np.float64]

ENV_FLAG = "USDE_ENABLE_PYSR"

#: PySR operator names -> USDE operation names
PYSR_OPERATORS: dict[str, str] = {
    "square": "square", "cube": "cube", "neg": "neg", "inv": "inv", "exp": "exp", "log": "log",
    "safe_log": "log", "log_abs": "log", "sqrt": "sqrt", "safe_sqrt": "sqrt", "sqrt_abs": "sqrt",
    "sin": "sin", "cos": "cos", "tanh": "tanh", "abs": "abs", "pow": "pow", "safe_pow": "pow",
    "add": "add", "sub": "sub", "mul": "mul", "div": "div",
}

_CALL = re.compile(r"(?<![A-Za-z0-9_.])([A-Za-z_][A-Za-z0-9_]*)\s*\(")

BINARY_OPERATORS = ["+", "-", "*", "/", "^"]
UNARY_OPERATORS = ["exp", "log", "sqrt", "sin", "cos", "square", "cube", "neg", "inv"]


def available() -> tuple[bool, str]:
    """Whether the PySR backend may run, and why not. Does not import PySR unless enabled."""
    if os.environ.get(ENV_FLAG) != "1":
        return False, f"PySR is off; set the environment variable {ENV_FLAG}=1 to enable it"
    import importlib.util

    if importlib.util.find_spec("pysr") is None:
        return False, "PySR is not installed (pip install pysr; it also needs Julia)"
    return True, ""


def pysr_to_expr(equation_text: str, feature_names: Sequence[str]) -> Expr:
    """Convert one PySR equation string into an expression tree.

    Variables ``x0, x1, ...`` are renamed to ``feature_names`` (the names themselves
    are also accepted). Every number becomes a free constant, since PySR fits them
    all. An operator not in :data:`PYSR_OPERATORS` is refused.
    """
    if not isinstance(equation_text, str):
        raise ExpressionError("PySR equation must be text")

    def op(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in PYSR_OPERATORS:
            raise ExpressionError(f"PySR operator {name!r} is not supported")
        return PYSR_OPERATORS[name] + "("

    text = _CALL.sub(op, equation_text)
    names = list(feature_names)
    rename = {f"x{i}": n for i, n in enumerate(names) if f"x{i}" not in names}
    return parse(text, variables=set(names), rename=rename, integers_fixed=False)


def fit_pysr(env: Mapping[str, FloatArray], y: FloatArray, inputs: Sequence[str], seed: int,
             niterations: int = 40, check: Callable[[], None] = lambda: None) -> list[Candidate]:
    """Run PySR (only when :func:`available`) and convert its hall of fame."""
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    check()
    from pysr import PySRRegressor

    X = np.column_stack([np.asarray(env[n], dtype=float) for n in inputs])
    # PySR writes its hall of fame and a pickled checkpoint to ``output_directory``
    # (default ``./outputs``). Keep them in a temporary directory that is removed
    # afterwards; USDE reads only the equations from the fitted object, never the pickle.
    with tempfile.TemporaryDirectory(prefix="usde-pysr-") as tmp:
        model = PySRRegressor(niterations=niterations, binary_operators=BINARY_OPERATORS,
                              unary_operators=UNARY_OPERATORS, random_state=seed, deterministic=True,
                              parallelism="serial", progress=False, verbosity=0, output_directory=tmp,
                              tempdir=tmp)
        model.fit(X, y)
        equations = [str(t) for t in model.equations_["equation"]]
    check()
    out: list[Candidate] = []
    for text in equations:
        try:
            out.append(Candidate(pysr_to_expr(text, inputs), "pysr", f"PySR: {text}"))
        except ExpressionError:
            continue
    return out
