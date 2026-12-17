"""D12 engine: warnings, determinism, cancellation, refusals, options, candidate model and isolation."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import usde
from usde.candidates import CandidateModel, CandidateStore
from usde.datasets import DatasetStore
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.dynamics import OPTIONS, SystemIdentificationEngine, recommend
from usde.discovery.dynamics.library import build_library
from usde.experiments import ExperimentStore
from usde.ingestion.readers import LoadedData, read
from usde.schemas import (
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    DiscoveryResult,
    ReaderConfig,
)
from usde.simulation.candidate import simulate_candidate
from usde.synthetic import SyntheticSpec, generate

ENGINE = SystemIdentificationEngine()
FAST = {"backend": "builtin-stlsq", "ensemble": False}


def _cfg(options: dict[str, Any] | None = None, seed: int = 0, states: list[str] | None = None,
         task: str = "dynamics") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D12", dataset=DatasetRef(dataset_id="any-data"),
                                  objective=DiscoveryObjective(task=task, states=states or []),  # type: ignore[arg-type]
                                  options=options or {}, seed=seed)


def _synthetic(tmp_path: Path, **kw: Any) -> LoadedData:
    spec_ = SyntheticSpec(**{"system": "lotka-volterra", "noise": 0.01, "seed": 0, **kw})
    ds, _ = generate(spec_, dataset_id="dyn-data", root=tmp_path)
    return DatasetStore(tmp_path / "datasets").load(ds.id)


def _csv(text: str, **reader: Any) -> LoadedData:
    return read(text.encode(), "data.csv", ReaderConfig(**reader))


def _codes(res: DiscoveryResult) -> set[str]:
    return {w.code for w in res.warnings}


# ------------------------------------------------------------------- warnings


def test_usde_dynamics_partial_observation_warning(tmp_path: Path) -> None:
    data = _synthetic(tmp_path, observe=["x"])
    res = ENGINE.run(data, _cfg(FAST), RunContext())
    assert "partial-observation" in _codes(res)
    emb = ENGINE.run(data, _cfg({**FAST, "embedding": {"dimension": 2, "lag": 3}}), RunContext())
    assert "partial-observation" not in _codes(emb) and "embedding" in _codes(emb)
    assert emb.details["states"] == ["x", "x_lag3"]
    assert emb.details["embedding"] == {"variable": "x", "dimension": 2, "lag": 3}


def test_usde_dynamics_collinearity_warnings(tmp_path: Path) -> None:
    data = _synthetic(tmp_path)
    res = ENGINE.run(data, _cfg({**FAST, "custom_terms": ["2*x"]}), RunContext())
    msg = next(w.message for w in res.warnings if w.code == "non-identifiable")
    assert "condition number" in msg and "x ~ 2*x" in msg
    t = np.linspace(0, 10, 120)
    x = np.sin(t) + 2.0
    rows = "\n".join(f"{a},{b},{c}" for a, b, c in zip(t, x, 3.0 * x, strict=True))
    res2 = ENGINE.run(_csv("t,u,v\n" + rows), _cfg(FAST), RunContext())
    assert "non-identifiable" in _codes(res2)


def test_usde_dynamics_noise_and_sample_warnings(tmp_path: Path) -> None:
    noisy = ENGINE.run(_synthetic(tmp_path, noise=0.3), _cfg(FAST), RunContext())
    assert "high-noise" in _codes(noisy)
    fd = ENGINE.run(_synthetic(tmp_path / "b"), _cfg({**FAST, "derivative": "fd"}), RunContext())
    assert "fd-noisy" in _codes(fd)
    few = ENGINE.run(_synthetic(tmp_path / "c", n_samples=40), _cfg({**FAST, "degree": 3}), RunContext())
    assert "few-samples-per-term" in _codes(few)


# --------------------------------------------------------- determinism, cancel


def _strip_times(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_times(v) for k, v in obj.items() if k not in ("created", "seconds")}
    if isinstance(obj, list):
        return [_strip_times(v) for v in obj]
    return obj


def test_usde_dynamics_is_deterministic(tmp_path: Path) -> None:
    data = _synthetic(tmp_path)
    for opts in ({"backend": "builtin-stlsq"}, {}):
        a = ENGINE.run(data, _cfg(opts, seed=3), RunContext()).model_dump(mode="json")
        b = ENGINE.run(data, _cfg(opts, seed=3), RunContext()).model_dump(mode="json")
        assert json.dumps(_strip_times(a), sort_keys=True) == json.dumps(_strip_times(b), sort_keys=True)
        assert a["details"]["inclusion_probabilities"]


def test_usde_dynamics_cancellation_and_deadline(tmp_path: Path) -> None:
    data = _synthetic(tmp_path)
    calls = [0]

    def cancelled() -> bool:
        calls[0] += 1
        return calls[0] > 5

    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(FAST), RunContext(cancelled=cancelled))
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(FAST), RunContext(deadline=0.0))


# ---------------------------------------------------------------- refusals


def test_usde_dynamics_compatibility_refusals(tmp_path: Path) -> None:
    table = _csv("a,b\n" + "\n".join(f"{i},{i * i}" for i in range(50)), no_time_column=True)
    comp = ENGINE.check_compatibility(table, _cfg())
    assert not comp.compatible and any("time" in r for r in comp.reasons)
    text = _csv("t,x,label\n" + "\n".join(f"{i},{i * 0.5},k{i % 3}" for i in range(50)))
    comp = ENGINE.check_compatibility(text, _cfg(states=["x", "label"]))
    assert not comp.compatible and any("not numeric" in r for r in comp.reasons)
    short = _csv("t,x\n" + "\n".join(f"{i},{i * 0.5}" for i in range(10)))
    comp = ENGINE.check_compatibility(short, _cfg())
    assert not comp.compatible and any("at least" in r for r in comp.reasons)
    net = read(b"0,1\n1,2\n2,0\n", "g.edgelist", ReaderConfig())
    comp = ENGINE.check_compatibility(net, _cfg())
    assert not comp.compatible and any("network" in r for r in comp.reasons)
    data = _synthetic(tmp_path)
    comp = ENGINE.check_compatibility(data, _cfg(task="symbolic-regression"))
    assert not comp.compatible
    with pytest.raises(ValueError, match="cannot run"):
        ENGINE.run(short, _cfg(), RunContext())


@pytest.mark.parametrize("options, match", [
    ({"backend": "magic"}, "backend"),
    ({"derivative": "psychic"}, "derivative"),
    ({"degree": 7}, "degree"),
    ({"library": "custom"}, "custom_terms"),
    ({"optimizer": "sr3", "backend": "builtin-stlsq"}, "sr3"),
    ({"weak_form": True, "backend": "builtin-stlsq"}, "weak_form"),
    ({"embedding": {"dimension": 1, "lag": 1}}, "dimension"),
    ({"chaotic": "maybe"}, "chaotic"),
    ({"no_such_option": 1}, "unknown option"),
    ({"custom_terms": "x*y"}, "custom_terms"),
])
def test_usde_dynamics_option_validation(tmp_path: Path, options: dict[str, Any], match: str) -> None:
    comp = ENGINE.check_compatibility(_synthetic(tmp_path), _cfg(options))
    assert not comp.compatible and any(match in r for r in comp.reasons), comp.reasons


def test_usde_dynamics_custom_terms_are_parsed_safely() -> None:
    with pytest.raises(ValueError):
        build_library(["x", "y"], "polynomial", 2, custom_terms=["__import__('os')"])
    with pytest.raises(ValueError):
        build_library(["x", "y"], "polynomial", 2, custom_terms=["z*x"])
    lib = build_library(["x", "y"], "custom", 2, custom_terms=["x*sin(y)"])
    assert [t.label for t in lib] == ["1", "x*sin(y)"]


# ------------------------------------------------- output, catalogue, isolation


def test_usde_dynamics_result_and_candidate_model(tmp_path: Path) -> None:
    data = _synthetic(tmp_path)
    res = ENGINE.run(data, _cfg({"backend": "builtin-stlsq"}), RunContext())
    d = res.details
    for key in ("candidate_model", "inclusion_probabilities", "pareto", "derivative", "backend", "systems",
                "recommended_terms", "chaotic", "test", "library"):
        assert key in d
    assert d["backend"]["name"] == "builtin-stlsq"
    assert d["derivative"]["x"]["method"] == "savgol"
    assert res.recommended_id in d["recommended_equations"]
    assert all(0.0 <= p <= 1.0 for s in d["inclusion_probabilities"].values() for p in s.values())
    assert res.split_summary["kind"] == "blocked" and res.split_summary["n_train"] == 121
    model = CandidateModel.model_validate(d["candidate_model"])
    tr = simulate_candidate(model, np.linspace(0, 5, 11), y0={"x": 4.0, "y": 2.0})
    assert tr.success and np.all(np.isfinite(tr.matrix()))
    errs = [p["validation_error"] for p in d["pareto"]]
    assert recommend(errs, [p["n_active"] for p in d["pareto"]]) is not None


def test_usde_dynamics_sindy_backend_details(tmp_path: Path) -> None:
    pytest.importorskip("pysindy")
    data = _synthetic(tmp_path)
    res = ENGINE.run(data, _cfg({"optimizer": "sr3", "library": "polynomial+fourier", "ensemble": False}),
                     RunContext())
    b = res.details["backend"]
    assert b["name"] == "sindy" and b["licence"] == "MIT" and b["version"].startswith("2.")
    weak = ENGINE.run(data, _cfg({"weak_form": True}), RunContext())
    assert "experimental" in _codes(weak)
    assert set(weak.details["recommended_terms"]["x"]) == {"x", "x*y"}


def test_usde_dynamics_catalogue_and_experiment(tmp_path: Path) -> None:
    s = spec("D12")
    assert s.status == "implemented" and set(OPTIONS) <= set(s.options)
    assert isinstance(get_engine("D12"), SystemIdentificationEngine)
    generate(SyntheticSpec(system="lotka-volterra", noise=0.01, seed=1), dataset_id="lv-exp", root=tmp_path)
    store = ExperimentStore(tmp_path)
    cfg = DiscoveryConfiguration(engine_id="D12", dataset=DatasetRef(dataset_id="lv-exp"),
                                 objective=DiscoveryObjective(task="dynamics"), options=FAST)
    exp = store.execute(store.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    cand = CandidateStore(tmp_path).from_experiment(store, exp.id)
    assert cand.kind == "ode" and cand.source_experiment == exp.id and cand.states == ["x", "y"]


def test_usde_dynamics_engine_never_imports_the_factory() -> None:
    base = Path(usde.__file__).parent
    files = [*sorted((base / "discovery" / "dynamics").glob("*.py")), *sorted((base / "derivatives").glob("*.py"))]
    assert len(files) >= 8
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert "synthetic" not in (node.module or ""), path
            elif isinstance(node, ast.Import):
                assert not any("synthetic" in a.name or a.name.startswith("pysr") for a in node.names), path


def test_usde_dynamics_without_optional_packages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without PySINDy the default backend is builtin-stlsq; asking for sindy or tv is refused clearly."""
    from usde.derivatives import estimate as est
    from usde.discovery.dynamics import sindy_backend

    monkeypatch.setattr(sindy_backend, "available", lambda: (False, "pysindy is not installed"))
    monkeypatch.setattr(est, "tv_available", lambda: (False, "the 'derivative' package is not installed"))
    data = _synthetic(tmp_path)
    res = ENGINE.run(data, _cfg({"ensemble": False}), RunContext())
    assert res.details["backend"]["name"] == "builtin-stlsq"
    comp = ENGINE.check_compatibility(data, _cfg({"backend": "sindy"}))
    assert not comp.compatible and any("unavailable" in r for r in comp.reasons)
    assert "unavailable" in " ".join(ENGINE.metadata().backends)
    with pytest.raises(est.DerivativeError, match="unavailable"):
        est.estimate_derivative(np.linspace(0, 1, 20), np.linspace(0, 1, 20), "tv")
