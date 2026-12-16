"""PySR integration test (marked ``pysr``: skipped unless run with ``-m pysr``).

Needs PySR, a working Julia and ``USDE_ENABLE_PYSR=1``; see "Enabling PySR" in
docs/SYMBOLIC_REGRESSION.md. It runs D11 with the PySR backend alone on
``y = 2.5 x**2 - 1`` (noise-free, 200 points) and requires the recommended equation to
have that structure with constants within 1 % (tolerance fixed before the first run).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from usde.benchmarks.symbolic_recovery import same_structure
from usde.discovery.base import RunContext
from usde.discovery.symbolic.engine import SymbolicRegressionEngine
from usde.expressions import from_dict, parse
from usde.expressions.evaluate import evaluate
from usde.ingestion.readers import LoadedData
from usde.schemas import (
    DataSchema,
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    Variable,
)

pytestmark = pytest.mark.pysr


def test_pysr_is_enabled_and_importable() -> None:
    assert os.environ.get("USDE_ENABLE_PYSR") == "1", "set USDE_ENABLE_PYSR=1"
    import pysr  # the first import may install Julia packages

    assert pysr.__version__


def test_pysr_backend_recovers_a_quadratic() -> None:
    x = np.linspace(-2.0, 2.0, 200)
    frame = pd.DataFrame({"x": x, "y": 2.5 * x**2 - 1.0})
    data = LoadedData(kind="table", frame=frame, schema=DataSchema(
        kind="table", n_rows=len(frame), variables=[Variable(name=c, dtype="numeric") for c in frame.columns]))
    cfg = DiscoveryConfiguration(
        engine_id="D11", dataset=DatasetRef(dataset_id="pysr-quadratic", version="0"),
        objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=["x"]),
        backends=["pysr"], split="random", seed=0, time_limit_s=1800.0, options={"n_bootstrap": 10})
    res = SymbolicRegressionEngine().run(data, cfg, RunContext())
    runs = {b.backend: b for b in res.backends}
    assert runs["pysr"].status == "ok", runs["pysr"].message
    rec = next(c for c in res.candidates if c.id == res.recommended_id)
    expr = from_dict(rec.expression)
    assert same_structure(expr, parse("2.5*x**2 - 1.0", variables={"x"})), rec.infix
    grid = np.linspace(-2.0, 2.0, 101)
    np.testing.assert_allclose(evaluate(expr, {"x": grid}), 2.5 * grid**2 - 1.0, rtol=0.01, atol=0.01 * 2.5)
