"""Experiment lifecycle: create, execute, result integrity, rerun, failure, cancellation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from usde.discovery import catalogue as cat
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import NotImplementedEngine
from usde.experiments import ExperimentStore, TamperedError, compare_results
from usde.expressions import Binary, Const, Var, to_dict
from usde.schemas import (
    CandidateEquation,
    Compatibility,
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryObjective,
    DiscoveryResult,
    Metrics,
    ResourceEstimate,
)

CSV = b"x,y\n" + b"".join(f"{i},{2 * i + 1}\n".encode() for i in range(30))


class FakeEngine:
    """A tiny engine: behaviour chosen by the ``mode`` option."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(id="D01", name="fake", package="statistics", status="experimental",
                                   summary="test engine", data_kinds=["table", "time-series"])

    def check_compatibility(self, data: Any, config: DiscoveryConfiguration) -> Compatibility:
        ok = config.objective.target in list(data.frame.columns)
        return Compatibility(engine_id="D01", compatible=ok, reasons=[] if ok else ["no such target"])

    def estimate_resources(self, data: Any, config: DiscoveryConfiguration) -> ResourceEstimate:
        return ResourceEstimate(seconds=0.1, memory_mb=1.0)

    def run(self, data: Any, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        mode = config.options.get("mode", "ok")
        ctx.report(0.5, "half way")
        if mode == "fail":
            raise RuntimeError("deliberate failure")
        if mode == "cancel":
            raise Cancelled("cancelled")
        expr = Binary("add", Binary("mul", Const(2.0), Var("x")), Const(1.0))
        cand = CandidateEquation(id="c1", expression=to_dict(expr), infix="2*x + 1", latex="2 x + 1", lhs="y",
                                 complexity=5, n_constants=2, metrics=Metrics(rmse_validation=0.0),
                                 backend="fake", on_pareto_front=True, recommended=True)
        return DiscoveryResult(engine_id="D01", configuration=config, candidates=[cand], recommended_id="c1",
                               ranking_rule="test")


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ExperimentStore:
    monkeypatch.setitem(cat._FACTORIES, "D01", f"{__name__}:FakeEngine")
    monkeypatch.setitem(cat._STATUS, "D01", ("experimental", "test engine"))
    s = ExperimentStore(tmp_path)
    s.datasets.import_bytes(CSV, "line.csv", name="line", dataset_id="line-data")
    return s


def _cfg(mode: str = "ok", target: str = "y") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D01", dataset=DatasetRef(dataset_id="line-data"),
                                  objective=DiscoveryObjective(task="symbolic-regression", target=target,
                                                               inputs=["x"]),
                                  options={"mode": mode})


def test_usde_experiment_lifecycle_records_hash_and_provenance(store: ExperimentStore) -> None:
    exp = store.create(_cfg(), name="line")
    assert exp.status == "created" and len(exp.configuration.dataset.version) == 64
    assert exp.provenance is not None and exp.provenance.python
    done = store.execute(exp.id)
    assert done.status == "succeeded" and done.result_sha256
    assert store.progress(exp.id)["fraction"] == 1.0
    res = store.result(exp.id)
    assert res.recommended_id == "c1" and res.candidates[0].evidence_status == "candidate"
    assert [e.id for e in store.list()] == [exp.id]
    with pytest.raises(ValueError):
        store.execute(exp.id)


def test_usde_experiment_result_tamper_is_detected(store: ExperimentStore) -> None:
    exp = store.execute(store.create(_cfg()).id)
    path = store.root / exp.id / "result.json"
    data = json.loads(path.read_text())
    data["candidates"][0]["infix"] = "3*x"
    path.write_text(json.dumps(data))
    with pytest.raises(TamperedError):
        store.result(exp.id)


def test_usde_experiment_failure_and_cancellation_are_recorded(store: ExperimentStore) -> None:
    failed = store.execute(store.create(_cfg("fail")).id)
    assert failed.status == "failed" and "deliberate failure" in (failed.error or "")
    cancelled = store.execute(store.create(_cfg("cancel")).id)
    assert cancelled.status == "cancelled"
    incompatible = store.execute(store.create(_cfg(target="nope")).id)
    assert incompatible.status == "failed" and "not compatible" in (incompatible.error or "")
    flag = store.execute(store.create(_cfg()).id, RunContext(cancelled=lambda: True))
    assert flag.status == "cancelled"


def test_usde_experiment_rerun_compares_results(store: ExperimentStore) -> None:
    exp = store.execute(store.create(_cfg()).id)
    new, comparison = store.rerun(exp.id)
    assert new.rerun_of == exp.id and new.status == "succeeded"
    assert comparison["same_recommendation"] and comparison["same_front"] and comparison["identical_candidates"]
    assert compare_results(store.result(exp.id), store.result(new.id))["comparable"]


def test_usde_experiment_refuses_unbuilt_engines_and_unknown_datasets(store: ExperimentStore) -> None:
    with pytest.raises(NotImplementedEngine):
        store.create(_cfg().model_copy(update={"engine_id": "D40"}))
    with pytest.raises(KeyError):
        store.create(_cfg().model_copy(update={"dataset": DatasetRef(dataset_id="missing-data")}))
    with pytest.raises(ValueError):
        store.get("../etc")
