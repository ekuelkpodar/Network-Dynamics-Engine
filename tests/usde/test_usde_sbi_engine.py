"""D24 engine: experiments, options, refusals, warnings, fitted networks, job API, CLI, no synthetic imports."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import usde
from unde.api import create_app
from usde.candidates import CandidateModel, CandidateStore
from usde.datasets import DatasetStore
from usde.discovery.catalogue import get_engine, spec
from usde.experiments import ExperimentStore
from usde.inference.calibration import KnownNetwork, ObservedSeries, ReferenceODE, UndeStochastic
from usde.inference.likelihood_free import npe
from usde.inference.likelihood_free.engine import OPTIONS, SbiEngine
from usde.inference.likelihood_free.priors import prior_from_bounds
from usde.inference.likelihood_free.problem import Problem
from usde.observation import ObservationModel, observe
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, ReaderConfig

N = 150
PRIOR = {"beta": {"low": 0.04, "high": 0.25}, "gamma": {"low": 0.1, "high": 0.5}}
FAST: dict[str, Any] = {"n_simulations": 400, "accept_fraction": 0.1, "n_predictive": 20, "initial": 5,
                        "prior": PRIOR}
DETAIL_KEYS = {"method", "seed", "evidence_status", "prior", "model", "network_approach", "observation_model",
               "summaries", "assumptions", "posterior", "method_info", "predictive", "predictive_check",
               "reference_table", "forecast"}


def _store(root: Path) -> DatasetStore:
    import unde

    store = DatasetStore(root / "datasets")
    g = unde.graphs.barabasi_albert(N, m=3, seed=0)
    ip, ix = np.asarray(g.indptr), np.asarray(g.indices)
    edges = "".join(f"{u} {v}\n" for u in range(N) for v in ix[ip[u]:ip[u + 1]] if u < v)
    store.import_bytes(edges.encode(), "ba.edgelist", dataset_id="ba-graph")
    gs = store.load("ba-graph").graph
    m = UndeStochastic("PM-003", KnownNetwork(gs), initial=5, bounds={"beta": (0.04, 0.25), "gamma": (0.1, 0.5)})
    om = ObservationModel(quantity="prevalence", population=float(N), noise="poisson")
    t = np.arange(31.0)
    p = Problem(m, [ObservedSeries("I", om, t, np.ones(t.size))],
                prior_from_bounds(m.param_names, m.bounds, m.bound_origin))
    y = p.observe({"beta": 0.15, "gamma": 0.25}, 11)["I"]
    store.import_bytes(pd.DataFrame({"t": t, "I": y}).to_csv(index=False).encode(), "sir.csv",
                       dataset_id="sir-series", reader=ReaderConfig(time_column="t"))
    gap = pd.DataFrame({"t": t, "I": np.where(t == 3, np.nan, y)})
    store.import_bytes(gap.to_csv(index=False).encode(), "gap.csv", dataset_id="sir-gap",
                       reader=ReaderConfig(time_column="t"))
    return store


def _cfg(root: Path, dataset: str = "sir-series", task: str = "simulation-based-inference",
         **options: Any) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D24", dataset=DatasetRef(dataset_id=dataset),
                                  objective=DiscoveryObjective(task=task, time_column="t"), seed=0,
                                  options={"model": "unde:PM-003", "network": "known:ba-graph", "data_root": str(root),
                                           **FAST, **options})


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    r = tmp_path_factory.mktemp("sbi")
    _store(r)
    return r


def test_usde_sbi_engine_through_an_experiment(root: Path) -> None:
    assert spec("D24").status == "implemented" and spec("D23").status == "proposed"
    store = DatasetStore(root / "datasets")
    exps = ExperimentStore(root, store)
    exp = exps.create(_cfg(root, forecast_times=[31.0, 32.0, 33.0]))
    done = exps.execute(exp.id)
    assert done.status == "succeeded", done.error
    res = exps.result(exp.id)
    assert DETAIL_KEYS <= set(res.details)
    d = res.details
    assert d["evidence_status"] == "candidate" and d["method"] == "abc-rejection"
    post = d["posterior"]["parameters"]
    assert set(post) == {"beta", "gamma"} and d["posterior"]["n_draws"] == 40
    assert post["beta"]["q2.5"] < 0.15 < post["beta"]["q97.5"]
    assert len(d["posterior"]["samples"]["beta"]) == 40 and d["posterior"]["correlation"]["names"] == ["beta", "gamma"]
    assert d["prior"]["beta"] == {"dist": "uniform", "low": 0.04, "high": 0.25, "origin": "user option"}
    assert d["network_approach"]["approach"] == "known network"
    assert len(d["summaries"]["names"]) == len(d["summaries"]["observed"]) == 15
    assert d["reference_table"]["n"] == 400 and not d["reference_table"]["cached"]
    assert set(d["predictive"]["columns"]["I"]["patterns"]) >= {"peak_time", "final_size"}
    assert d["forecast"]["columns"]["I"]["t"] == [31.0, 32.0, 33.0]
    c = res.candidates[0]
    assert c.evidence_status == "candidate" and res.recommended_id == "sbi-001"
    assert {p.name for p in c.parameters} == {"beta", "gamma"} and "posterior" in c.parameters[0].method
    # the second run reads the cached reference table and gives the same posterior
    exp2 = exps.create(_cfg(root, forecast_times=[31.0, 32.0, 33.0]))
    exps.execute(exp2.id)
    res2 = exps.result(exp2.id)
    assert res2.details["reference_table"]["cached"]
    assert res2.details["posterior"]["samples"] == d["posterior"]["samples"]
    assert list((root / "sbi-reference").glob("*.npz"))


def test_usde_sbi_engine_compatibility_and_refusals(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eng = get_engine("D24")
    assert isinstance(eng, SbiEngine)
    store = DatasetStore(root / "datasets")
    data = store.load("sir-series")
    assert eng.check_compatibility(data, _cfg(root)).compatible
    for opts, msg in (({"colour": 1}, "unknown option"), ({"method": "mcmc"}, "method"),
                      ({"summaries": "all"}, "summaries"), ({"model": "unde:PM-999"}, "option 'model'"),
                      ({"network": "somewhere"}, "option 'network'")):
        comp = eng.check_compatibility(data, _cfg(root, **opts))
        assert not comp.compatible and any(msg in r for r in comp.reasons), (opts, comp.reasons)
    assert not eng.check_compatibility(data, _cfg(root, task="calibration")).compatible
    gap = eng.check_compatibility(store.load("sir-gap"), _cfg(root, dataset="sir-gap"))
    assert any("missing values" in r for r in gap.reasons)
    graph = eng.check_compatibility(store.load("ba-graph"), _cfg(root, dataset="ba-graph"))
    assert any("time series" in r for r in graph.reasons)
    with pytest.raises(ValueError, match="cannot run"):
        eng.run(data, _cfg(root, method="mcmc"), _ctx())
    with pytest.raises(ValueError, match="prior"):
        eng.run(data, _cfg(root, prior={"delta": {"low": 0, "high": 1}}), _ctx())
    assert set(OPTIONS) >= {"method", "n_simulations", "prior", "summaries", "network", "forecast_times"}
    # NPE without the extra: status unavailable with the reason, no posterior
    monkeypatch.setattr(npe, "available", lambda: (False, "torch and sbi not installed: install the optional extra"))
    comp = eng.check_compatibility(data, _cfg(root, method="npe"))
    assert comp.compatible and any("npe-unavailable" in w for w in comp.warnings)
    res = eng.run(data, _cfg(root, method="npe"), _ctx())
    assert res.backends[0].status == "unavailable" and not res.candidates
    assert [w.code for w in res.warnings] == ["npe-unavailable"] and res.details["posterior"] is None


def _ctx() -> Any:
    from usde.discovery.base import RunContext

    return RunContext()


def test_usde_sbi_engine_warnings(root: Path) -> None:
    eng = SbiEngine()
    data = DatasetStore(root / "datasets").load("sir-series")
    # a prior under which no outbreak grows: every simulation looks alike, the posterior is the prior, and the
    # observed epidemic lies outside the posterior predictive
    low = {"beta": {"low": 0.01, "high": 0.03}, "gamma": {"low": 0.4, "high": 0.5}}
    res = eng.run(data, _cfg(root, prior=low, accept_fraction=0.05), _ctx())
    codes = {w.code for w in res.warnings}
    assert {"non-identifiable", "predictive-check-failed", "few-accepted"} <= codes  # 0.05 x 400 = 20 accepted
    check = res.details["predictive_check"]["I"]
    assert check["peak_value"]["inside"] is False


def test_usde_sbi_engine_npe_carries_its_failed_coverage_check(root: Path) -> None:
    if not npe.available()[0]:
        pytest.skip("the sbi extra is not installed")
    data = DatasetStore(root / "datasets").load("sir-series")
    res = SbiEngine().run(data, _cfg(root, method="npe", npe_max_epochs=20), _ctx())
    assert res.details["method"] == "npe" and res.candidates
    w = next(w for w in res.warnings if w.code == "npe-coverage-failed")
    assert w.severity == "serious" and "81 of 100" in w.message


def test_usde_sbi_diagnostics_rules(root: Path) -> None:
    """The boundary and identifiability rules on constructed posteriors (unit space)."""
    from usde.inference.likelihood_free.abc import Posterior, summarise
    from usde.inference.likelihood_free.problem import BOUNDARY, diagnose

    store = DatasetStore(root / "datasets")
    m = UndeStochastic("PM-003", KnownNetwork(store.load("ba-graph").graph), initial=5,
                       bounds={"beta": (0.04, 0.25), "gamma": (0.1, 0.5)})
    frame = store.load("sir-series").frame
    assert frame is not None
    om = ObservationModel(quantity="prevalence", population=float(N), noise="poisson")
    p = Problem(m, [ObservedSeries("I", om, frame["t"].to_numpy(float), frame["I"].to_numpy(float))],
                prior_from_bounds(m.param_names, m.bounds, m.bound_origin))
    rng = np.random.default_rng(0)
    edge = np.column_stack([rng.uniform(0.0, BOUNDARY / 2, 200), rng.uniform(0.45, 0.55, 200)])
    post = Posterior(unit=edge, weights=np.ones(200), method="abc-rejection", n_simulations=1000)
    warns, _ = diagnose(p, post, summarise(post, p.prior, 0), None)
    by = {w.code: w.message for w in warns}
    assert "beta" in by["posterior-at-prior-boundary"] and "gamma" not in by["posterior-at-prior-boundary"]
    assert "non-identifiable" not in by and "few-accepted" not in by
    wide = Posterior(unit=rng.uniform(0, 1, (30, 2)), weights=np.ones(30), method="abc-rejection",
                     n_simulations=1000)
    codes = {w.code for w in diagnose(p, wide, summarise(wide, p.prior, 0), None)[0]}
    assert codes == {"non-identifiable", "few-accepted"}


def test_usde_sbi_engine_reference_model_and_smc(tmp_path: Path) -> None:
    grid = np.linspace(0.0, 40.0, 41)
    lat = ReferenceODE("km-sir").simulate({"beta": 0.6, "gamma": 0.2, "i0": 1e-3}, grid, 0)
    om = ObservationModel(quantity="incidence", population=1e4, noise="poisson")
    y = observe(lat, grid, om, np.random.default_rng(0), t_obs=grid[1:])
    store = DatasetStore(tmp_path / "datasets")
    store.import_bytes(pd.DataFrame({"t": grid[1:], "cases": y}).to_csv(index=False).encode(), "c.csv",
                       dataset_id="sir-cases", reader=ReaderConfig(time_column="t"))
    cfg = DiscoveryConfiguration(
        engine_id="D24", dataset=DatasetRef(dataset_id="sir-cases"),
        objective=DiscoveryObjective(task="simulation-based-inference", time_column="t"), seed=0,
        options={"model": "reference:km-sir", "population": 1e4, "method": "abc-smc", "n_particles": 100,
                 "max_generations": 4, "n_predictive": 20, "data_root": str(tmp_path),
                 "prior": {"beta": {"low": 0.2, "high": 1.0}, "gamma": {"low": 0.05, "high": 0.5},
                           "i0": {"dist": "log-uniform", "low": 1e-5, "high": 1e-2}}})
    res = SbiEngine().run(store.load("sir-cases"), cfg, _ctx())
    post = res.details["posterior"]["parameters"]
    assert set(post) == {"beta", "gamma", "i0"} and res.details["method"] == "abc-smc"
    assert res.details["method_info"]["n_particles"] == 100 and len(res.details["method_info"]["generations"]) == 4
    assert post["beta"]["q2.5"] < 0.6 < post["beta"]["q97.5"]
    assert res.details["prior"]["i0"]["dist"] == "log-uniform"
    assert "reference_table" not in res.details and res.details["network_approach"]["approach"].startswith("none")


def test_usde_sbi_engine_on_a_fitted_generator(root: Path) -> None:
    CandidateStore(root).save(CandidateModel(
        id="cand-fittedba", kind="graph-generator", states=[],
        generator_spec={"generator": "barabasi_albert", "args": {"n": N, "m": 3}, "seed": 5}))
    res = SbiEngine().run(DatasetStore(root / "datasets").load("sir-series"),
                          _cfg(root, network="fitted:cand-fittedba", n_realisations=3), _ctx())
    na = res.details["network_approach"]
    assert na["approach"].startswith("fitted generator") and na["generator"] == "barabasi_albert"
    assert "network-assumed" in {w.code for w in res.warnings}
    assert len(res.details["model"]["graph_args"]) == 3
    with pytest.raises(ValueError, match="graph-generator"):
        CandidateStore(root).save(CandidateModel(id="cand-ode", kind="ode", states=["x"],
                                                 equations={"x": {"type": "const", "value": 0.0}}))
        SbiEngine().run(DatasetStore(root / "datasets").load("sir-series"),
                        _cfg(root, network="fitted:cand-ode"), _ctx())


def test_usde_sbi_job_api_and_cli(root: Path, tmp_path: Path) -> None:
    from usde.cli import app

    _store(tmp_path / "usde")  # the API keeps USDE data under <data dir>/usde
    client = TestClient(create_app(data_dir=tmp_path))
    cfg = {"engine_id": "D24", "dataset": {"dataset_id": "sir-series"},
           "objective": {"task": "simulation-based-inference", "time_column": "t"},
           "options": {"model": "unde:PM-003", "network": "known:ba-graph", **FAST}, "time_limit_s": 300}
    compat = client.post("/api/usde/discovery/compatibility", json=cfg).json()
    assert compat["compatible"], compat
    job = client.post("/api/usde/discovery/jobs", json={"configuration": cfg}).json()
    end = time.monotonic() + 240
    status: dict[str, Any] = {}
    while time.monotonic() < end:
        status = client.get(f"/api/usde/discovery/jobs/{job['id']}").json()
        if status["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert status["status"] == "succeeded", status
    exp = client.get(f"/api/usde/experiments/{job['id']}").json()
    assert exp["result"]["details"]["posterior"]["parameters"]["beta"]["median"] > 0
    assert client.get(f"/api/usde/experiments/{job['id']}/report?format=md").status_code == 200
    r = CliRunner().invoke(app, ["discover", "sbi", "sir-series", "--network", "known:ba-graph", "--n-simulations",
                                 "300", "--option", "accept_fraction=0.1", "--option", "n_predictive=20",
                                 "--option", "initial=5", "--option", "prior=" + json.dumps(PRIOR), "--json",
                                 "--data-dir", str(root)])
    assert r.exit_code == 0, r.output
    body = json.loads(r.output[r.output.index("{"):])
    assert body["result"]["details"]["method"] == "abc-rejection"


def test_usde_sbi_engines_never_import_the_synthetic_factory() -> None:
    base = Path(usde.__file__).parent
    files = [*(base / "inference" / "likelihood_free").rglob("*.py"), base / "inference" / "patterns.py",
             base / "inference" / "sbi.py"]
    assert {"engine.py", "abc.py", "smc.py", "npe.py", "sbc.py", "priors.py", "problem.py"} <= {p.name for p in files}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for mod in mods:
                assert "synthetic" not in mod and "manifest" not in mod, f"{path} imports {mod}"


def test_usde_sbi_bench_quick_helpers() -> None:
    from usde.benchmarks import sbi as bench
    from usde.inference.likelihood_free.sbc import binomial_region

    p = bench.setup()
    assert p.prior.names == ["beta", "gamma"] and p.prior.to_dict()["beta"]["low"] == bench.PRIOR["beta"][0]
    theta, ys = bench.datasets(p, 3)
    theta2, ys2 = bench.datasets(p, 3)
    assert np.array_equal(theta, theta2) and all(np.array_equal(a, b) for a, b in zip(ys, ys2, strict=True))
    assert ys[0].shape == bench.TIMES.shape and binomial_region(bench.K, 0.9) == (82, 97)


@pytest.mark.slow
@pytest.mark.sbi_gate
def test_usde_sbi_benchmark_gate(tmp_path: Path) -> None:
    """The WP-S4 gate: ABC rejection and NPE pass SBC coverage on SIR on BA (run with -m sbi_gate, about 2 h).

    In the WP-S4 run (commit 0697c3b) ABC rejection passed and NPE failed for beta (81 of 100 at 90 %); the
    NPE part is therefore an expected failure until NPE is changed, and D24 results from NPE carry the
    warning ``npe-coverage-failed``.
    """
    from usde.benchmarks import sbi as bench

    r = bench.run(jobs=4, cache_root=tmp_path)
    assert r["abc_rejection"]["gate"]["passed"], bench.to_markdown(r)
    if not r["npe"].get("gate", {}).get("passed"):
        pytest.xfail("NPE fails the coverage gate (recorded in docs/BENCHMARKS_DISCOVERY.md):\n"
                     + bench.to_markdown(r))
    assert r["passed"]
