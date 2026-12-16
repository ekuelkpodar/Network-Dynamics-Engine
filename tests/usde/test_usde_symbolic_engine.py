"""D11 symbolic-regression engine: recovery, test-set discipline, determinism, splits, refusals."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

from usde.benchmarks.symbolic_recovery import same_structure
from usde.discovery.base import Cancelled, DiscoveryEngine, RunContext
from usde.discovery.symbolic.engine import RANKING_RULE, SymbolicRegressionEngine, recommend
from usde.expressions import from_dict, parse
from usde.ingestion.readers import LoadedData
from usde.schemas import (
    DataKind,
    DataSchema,
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    DiscoveryResult,
    SplitKind,
)

FAST = ["templates", "sparse"]


def make(frame: pd.DataFrame, target: str = "y", inputs: list[str] | None = None, kind: DataKind = "table",
         split: SplitKind = "random", split_variable: str | None = None, backends: list[str] | None = None,
         **options: Any) -> tuple[LoadedData, DiscoveryConfiguration]:
    data = LoadedData(kind=kind, schema=DataSchema(kind=kind, n_rows=len(frame)), frame=frame)
    options.setdefault("n_bootstrap", 10)
    cfg = DiscoveryConfiguration(
        engine_id="D11", dataset=DatasetRef(dataset_id="t", version="v"),
        objective=DiscoveryObjective(task="symbolic-regression", target=target, inputs=inputs or []),
        backends=FAST if backends is None else backends, split=split, split_variable=split_variable,
        seed=0, options=options)
    return data, cfg


def run(data: LoadedData, cfg: DiscoveryConfiguration) -> DiscoveryResult:
    return SymbolicRegressionEngine().run(data, cfg, RunContext())


def recommended(res: DiscoveryResult) -> Any:
    rec = [c for c in res.candidates if c.recommended]
    assert len(rec) == 1 and rec[0].id == res.recommended_id
    return rec[0]


def seeded(fn: Any, lo: float, hi: float, n: int = 150, noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(lo, hi, n)
    y = fn(x)
    y = y + rng.normal(0, noise * np.std(y), n) if noise else y
    return pd.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize("truth, fn, lo, hi", [
    ("2.5*x - 1.5", lambda x: 2.5 * x - 1.5, 0.0, 5.0),
    ("1.5*x**2 - 1.2*x + 0.5", lambda x: 1.5 * x**2 - 1.2 * x + 0.5, -2.0, 2.0),
    ("2.2*exp(0.7*x)", lambda x: 2.2 * np.exp(0.7 * x), 0.0, 3.0),
    ("3.1*x**1.5", lambda x: 3.1 * x**1.5, 0.5, 4.0),
])
def test_recovers_structure_on_clean_data(truth: str, fn: Any, lo: float, hi: float) -> None:
    data, cfg = make(seeded(fn, lo, hi, noise=0.001))
    res = run(data, cfg)
    rec = recommended(res)
    assert same_structure(from_dict(rec.expression), parse(truth)), rec.infix
    assert res.ranking_rule == RANKING_RULE
    assert all(c.evidence_status == "candidate" for c in res.candidates)
    assert rec.on_pareto_front and rec.metrics.rmse_test is not None
    assert rec.selection_rate is not None
    assert all(p.method == "bootstrap" for p in rec.parameters)
    assert rec.residuals is not None and rec.residuals.lag1_autocorrelation is None  # random split
    # off-front candidates have no test score
    assert all(c.metrics.rmse_test is None for c in res.candidates if not c.on_pareto_front)


def _ranking(res: DiscoveryResult) -> list[tuple[str, float | None, bool, bool]]:
    return [(c.infix, c.metrics.rmse_validation, c.on_pareto_front, c.recommended) for c in res.candidates]


def test_test_rows_do_not_affect_ranking() -> None:
    frame = seeded(lambda x: 1.5 * x**2 - x, -2, 2, noise=0.02, seed=4)
    data, cfg = make(frame)
    base = run(data, cfg)
    test_rows = frame.index[split_test_rows(len(frame), cfg)]
    corrupted = frame.copy()
    rng = np.random.default_rng(9)
    corrupted.loc[test_rows, "y"] = rng.permutation(corrupted.loc[test_rows, "y"].to_numpy()) * 100 + 7
    res2 = run(make(corrupted)[0], cfg)
    assert _ranking(base) == _ranking(res2)
    assert base.recommended_id == res2.recommended_id
    rec1, rec2 = recommended(base), recommended(res2)
    assert rec1.parameters == rec2.parameters and rec1.selection_rate == rec2.selection_rate
    assert rec1.metrics.rmse_test != rec2.metrics.rmse_test  # the test score did see the change


def split_test_rows(n: int, cfg: DiscoveryConfiguration) -> np.ndarray:
    from usde.validation import split_indices

    return split_indices(n, cfg.split, seed=cfg.seed)[2]


def _strip_timing(res: DiscoveryResult) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(res.model_dump_json())
    d.pop("created")
    for b in d["backends"]:
        b.pop("seconds")
    return d


def test_determinism_same_seed_same_json() -> None:
    frame = seeded(lambda x: 2 * np.exp(0.5 * x) + 1, 0, 3, noise=0.02, seed=2)
    data, cfg = make(frame, backends=["templates", "sparse", "gplearn"], gplearn_population=60,
                     gplearn_generations=3)
    a, b = run(data, cfg), run(data, cfg)
    assert _strip_timing(a) == _strip_timing(b)
    assert any(r.backend == "gplearn" and r.status == "ok" for r in a.backends)


def test_blocked_split_on_time_series() -> None:
    t = np.arange(120, dtype=float)
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"t": t, "y": 3.0 + 0.5 * t + rng.normal(0, 0.5, t.size)})
    data, cfg = make(frame, kind="time-series", split="blocked")
    res = run(data, cfg)
    assert res.split_summary["kind"] == "blocked" and res.split_summary["ordered"] is True
    rec = recommended(res)
    assert rec.residuals is not None and rec.residuals.lag1_autocorrelation is not None
    assert same_structure(from_dict(rec.expression), parse("0.5*t + 3.0"))


def test_autocorrelated_residuals_warning() -> None:
    t = np.arange(200, dtype=float)
    frame = pd.DataFrame({"t": t, "y": 0.1 * t + 3 * np.sin(t / 15.0) * np.exp(-((t - 160) / 30) ** 2)})
    data, cfg = make(frame, kind="time-series", split="blocked")
    res = run(data, cfg)
    rec = recommended(res)
    lag1 = rec.residuals.lag1_autocorrelation
    codes = {w.code for w in res.warnings}
    assert lag1 is not None and abs(lag1) > 0.5
    assert "autocorrelated-residuals" in codes


def test_heteroscedasticity_warning_suggests_log() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(1, 10, 300)
    frame = pd.DataFrame({"x": x, "y": 2 * x * np.exp(rng.normal(0, 0.2, 300))})
    res = run(*make(frame))
    w = [w for w in res.warnings if w.code == "heteroscedasticity"]
    assert len(w) == 1 and "log(target)" in w[0].message


def test_extrapolation_split_reports_ranges() -> None:
    frame = seeded(lambda x: 3.1 * x**1.5, 0.5, 4.0, n=200, noise=0.005, seed=1)
    data, cfg = make(frame, split="extrapolate", split_variable="x")
    res = run(data, cfg)
    ex = res.extrapolation
    assert ex["split"] == "extrapolate"
    info = ex["inputs"]["x"]
    assert info["n_test_beyond"] == res.split_summary["n_test"] > 0
    assert info["train_max"] < res.split_summary["test_threshold"] + 1e-12
    assert ex["recommended"]["nrmse_beyond"] is not None
    assert ex["recommended"]["nrmse_beyond"] < 0.05  # the right law extrapolates


def test_compatibility_refusals() -> None:
    eng = SymbolicRegressionEngine()
    ok = seeded(lambda x: x, 0, 1, n=30)
    data, cfg = make(ok)
    assert eng.check_compatibility(data, cfg).compatible

    few = seeded(lambda x: x, 0, 1, n=10)
    c = eng.check_compatibility(*make(few))
    assert not c.compatible and any("20 complete rows" in r for r in c.reasons)

    txt = ok.assign(y=["a"] * len(ok))
    c = eng.check_compatibility(*make(txt))
    assert not c.compatible and any("not numeric" in r for r in c.reasons)

    c = eng.check_compatibility(*make(ok, target="missing"))
    assert not c.compatible

    only_target = ok[["y"]]
    c = eng.check_compatibility(*make(only_target))
    assert not c.compatible and any("no numeric input" in r for r in c.reasons)

    net = LoadedData(kind="network", schema=DataSchema(kind="network"))
    c = eng.check_compatibility(net, cfg)
    assert not c.compatible

    c = eng.check_compatibility(*make(ok, split="extrapolate"))
    assert not c.compatible and any("split_variable" in r for r in c.reasons)

    with pytest.raises(ValueError):
        eng.run(*make(few), RunContext())


def test_leakage_warning() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 100)
    y = np.sin(3 * x) + rng.normal(0, 0.05, 100)
    frame = pd.DataFrame({"x": x, "copy": 2 * y + 1e-6 * rng.normal(size=100), "y": y})
    res = run(*make(frame))
    leak = [w for w in res.warnings if w.code == "leakage"]
    assert len(leak) == 1 and "copy" in leak[0].message


def test_cancellation_raises() -> None:
    data, cfg = make(seeded(lambda x: x, 0, 1, n=50))
    with pytest.raises(Cancelled):
        SymbolicRegressionEngine().run(data, cfg, RunContext(cancelled=lambda: True))


def test_cancellation_mid_run() -> None:
    calls = {"n": 0}

    def cancel_after_a_few() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    data, cfg = make(seeded(lambda x: x, 0, 1, n=50))
    with pytest.raises(Cancelled):
        SymbolicRegressionEngine().run(data, cfg, RunContext(cancelled=cancel_after_a_few))


def test_metadata_protocol_and_options() -> None:
    eng = SymbolicRegressionEngine()
    assert isinstance(eng, DiscoveryEngine)
    m = eng.metadata()
    assert m.id == "D11" and m.package == "equations" and m.status == "implemented"
    assert {"backends", "max_complexity", "n_bootstrap", "seed"} <= set(m.options)
    data, cfg = make(seeded(lambda x: x, 0, 1, n=50))
    est = eng.estimate_resources(data, cfg)
    assert est.seconds > 0
    with pytest.raises(ValueError):
        eng.run(*make(seeded(lambda x: x, 0, 1, n=50), n_bootstrap="many"), RunContext())


def test_pysr_reported_unavailable_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USDE_ENABLE_PYSR", raising=False)
    data, cfg = make(seeded(lambda x: 2 * x, 0, 1, n=50), backends=["templates", "pysr"], n_bootstrap=0)
    res = run(data, cfg)
    pysr = next(b for b in res.backends if b.backend == "pysr")
    assert pysr.status == "unavailable" and "USDE_ENABLE_PYSR" in pysr.message
    assert res.recommended_id is not None


def test_units_check() -> None:
    frame = seeded(lambda x: 2.0 * x, 0.1, 3, n=60)
    res = run(*make(frame, n_bootstrap=0, units={"x": "m", "y": "m"}))
    rec = recommended(res)
    assert rec.units_note
    assert rec.units_consistent in (True, None)


def test_recommend_rule() -> None:
    # within 5 %: the simplest wins; ties in complexity -> fewer constants
    assert recommend([1.0, 1.04, 2.0], [9, 5, 3], [3, 2, 1], sd_y=1.0) == 1
    assert recommend([1.0, 1.04], [5, 5], [2, 1], sd_y=1.0) == 1
    assert recommend([1.0, 1.06], [9, 5], [3, 2], sd_y=1.0) == 0
    assert recommend([float("nan")], [1], [0], sd_y=1.0) is None
