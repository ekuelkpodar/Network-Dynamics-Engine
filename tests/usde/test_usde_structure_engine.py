"""D16 structure model selection: acceptance, parsimony, engine runs, refusals, store, API, CLI and candidates."""

from __future__ import annotations

import ast
import json
import random
import time
from pathlib import Path
from typing import Any

import igraph as ig
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from unde.api import create_app
from unde.substrates.generators import barabasi_albert, erdos_renyi, watts_strogatz
from unde.substrates.static import StaticGraph
from usde.benchmarks import structure as bench
from usde.candidates import CandidateModel
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.structure.engine import OPTIONS, StructureSelectionEngine
from usde.expressions import ExpressionError
from usde.ingestion.readers import LoadedData
from usde.schemas import (
    DataSchema,
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    GeneratorEnsemble,
)
from usde.simulation.candidate import simulate_generator
from usde.structure import graph_tool_nsbm, selection
from usde.structure.generators import check_spec

FAST = {"n_members": 8, "n_boot": 2, "n_null": 4, "abc": False}


def _cfg(options: dict[str, Any] | None = None, seed: int = 0, task: str = "structure-selection") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="graph-data"),
                                  objective=DiscoveryObjective(task=task), seed=seed,  # type: ignore[arg-type]
                                  options=dict(FAST if options is None else options))


def _data(g: StaticGraph) -> LoadedData:
    return LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g)


ENGINE = StructureSelectionEngine()


# ------------------------------------------------------------------ acceptance and parsimony
def test_usde_structure_band_miss_rate_and_threshold() -> None:
    assert selection.band_miss_rate(30) == pytest.approx(2 * 1.725 / 31)
    assert selection.band_miss_rate(10_000) == pytest.approx(0.05, abs=1e-3)
    assert selection.failure_threshold(0, 30) == 0
    # the threshold is the 95 % quantile of Binomial(P, a): a true model fails more than it at most 5 % of the time
    from scipy import stats

    for p in (5, 28, 40):
        t = selection.failure_threshold(p, 30)
        assert stats.binom.sf(t, p, selection.band_miss_rate(30)) <= 0.05 < stats.binom.sf(t - 1, p, 0.111)
    with pytest.raises(ValueError):
        selection.band_miss_rate(1)


def _ens(quantiles: dict[str, tuple[float, float]], m: int = 30) -> GeneratorEnsemble:
    return GeneratorEnsemble(fit_spec={}, n_members=m, seed=0,
                             quantiles={k: {"2.5": lo, "50": (lo + hi) / 2, "97.5": hi} for k, (lo, hi) in quantiles.items()})


def test_usde_structure_acceptance_lists_failed_patterns() -> None:
    bands = {f"p{i}": (0.0, 1.0) for i in range(28)}
    t = selection.failure_threshold(28, 30)
    obs = {f"p{i}": (2.0 if i < t else 0.5) for i in range(28)}
    ok = selection.check_patterns(obs, _ens(bands))
    assert ok["accepted"] and ok["n_failed"] == t and ok["n_patterns"] == 28
    assert [f["pattern"] for f in ok["failed_patterns"]] == sorted(f"p{i}" for i in range(t))
    obs["p27"] = -1.0
    bad = selection.check_patterns(obs, _ens(bands))
    assert not bad["accepted"] and bad["n_failed"] == t + 1
    # edges of the band are inside; patterns the observed graph lacks are not tested
    edge = selection.check_patterns({"a": 1.0, "zz": 5.0}, _ens({"a": (1.0, 1.0), "b": (0, 1)}))
    assert edge["accepted"] and edge["n_patterns"] == 1


def test_usde_structure_parsimony_rule() -> None:
    rows = [{"generator": "power_law_configuration_es", "accepted": True, "distance": 1.00, "n_params": 2},
            {"generator": "barabasi_albert", "accepted": True, "distance": 1.04, "n_params": 1},
            {"generator": "erdos_renyi", "accepted": False, "distance": 0.5, "n_params": 1}]
    s = selection.select(rows)
    assert s["recommended"] == "barabasi_albert" and s["within"] == ["power_law_configuration_es", "barabasi_albert"]
    assert s["ranking"][-1] == "erdos_renyi"  # rejected generators rank last whatever their distance
    rows[1]["distance"] = 1.06  # outside 5 %: the better fit wins
    assert selection.select(rows)["recommended"] == "power_law_configuration_es"
    none = selection.select([{**r, "accepted": False} for r in rows])
    assert none["recommended"] is None and len(none["ranking"]) == 3


def test_usde_structure_free_parameters() -> None:
    from usde.schemas import FittedParameter, GeneratorFit

    def fit(name: str, k: int | None = None) -> GeneratorFit:
        params = [FittedParameter(name="K", kind="integer", value=k)] if k else []
        return GeneratorFit(generator=name, status="fitted", params=params)  # type: ignore[arg-type]

    assert selection.n_free_parameters(fit("erdos_renyi")) == 1
    assert selection.n_free_parameters(fit("watts_strogatz")) == 2
    assert selection.n_free_parameters(fit("stochastic_block_model", 2)) == 4
    assert selection.n_free_parameters(fit("stochastic_block_model", 3)) == 8


# ------------------------------------------------------------------ the engine
def test_usde_structure_engine_metadata_and_catalogue() -> None:
    s = spec("D16")
    assert s.status == "implemented" and s.data_kinds == ["network"] and set(OPTIONS) <= set(s.options)
    assert any(b.startswith("graph-tool-nsbm") for b in s.backends)
    assert isinstance(get_engine("D16"), StructureSelectionEngine)


def test_usde_structure_engine_tells_er_from_ba(tmp_path: Path) -> None:
    for g, truth in ((barabasi_albert(200, 3, seed=1), "barabasi_albert"), (erdos_renyi(200, 6, seed=1), "erdos_renyi")):
        res = ENGINE.run(_data(g), _cfg({**FAST, "generators": ["er", "ba"]}), RunContext(data_root=tmp_path))
        assert res.recommended_id == truth, res.details["acceptance"]
        d = res.details
        assert {"method", "null_model", "seed", "assumptions", "fits", "ensembles", "acceptance", "selection", "abc",
                "nested_sbm", "candidate_models"} <= set(d)
        assert d["evidence_status"] == "candidate" and res.candidates == []
        models = [CandidateModel.model_validate(m) for m in d["candidate_models"]]
        assert truth in {m.generator_spec["generator"] for m in models}
        assert all(m.kind == "graph-generator" and m.evidence_status == "candidate" for m in models)
        assert d["abc"]["status"] == "skipped" and d["nested_sbm"]["status"] in ("unavailable", "ok")


@pytest.mark.slow
@pytest.mark.parametrize("truth", [t for t, _ in bench.TRUTHS])
def test_usde_structure_engine_small_graphs(truth: str, tmp_path: Path) -> None:
    g = bench.make(truth, 200, 0) if truth != "stochastic_block_model" else _sbm200()
    res = ENGINE.run(_data(g), _cfg({"n_members": 12, "n_boot": 2, "abc": False}), RunContext(data_root=tmp_path))
    assert res.recommended_id == truth, res.details["acceptance"]


def _sbm200() -> StaticGraph:
    from unde.substrates.generators import stochastic_block_model

    return stochastic_block_model([100, 100], [[0.1, 0.01], [0.01, 0.1]], seed=0)


def test_usde_structure_no_generator_accepted() -> None:
    res = ENGINE.run(_data(watts_strogatz(200, 6, 0.05, seed=0)), _cfg({**FAST, "generators": ["er"]}), RunContext())
    assert res.recommended_id is None
    assert "no-generator-accepted" in {w.code for w in res.warnings}
    assert res.details["candidate_models"][0]["provenance"]["accepted"] is False


def test_usde_structure_one_block_sbm_does_not_compete() -> None:
    res = ENGINE.run(_data(erdos_renyi(150, 6, seed=2)), _cfg({**FAST, "generators": ["er", "sbm"]}), RunContext())
    assert "stochastic_block_model" in res.details["not_contested"]
    assert [r["generator"] for r in res.details["acceptance"]] == ["erdos_renyi"]


def test_usde_structure_refusals() -> None:
    table = LoadedData(kind="table", schema=DataSchema(kind="table"))
    c = ENGINE.check_compatibility(table, _cfg())
    assert not c.compatible and "needs a graph" in c.reasons[0]
    g = barabasi_albert(60, 2, seed=0)
    for opts, msg in (({"n_members": 1}, "n_members"), ({"what": 1}, "unknown option"),
                      ({"generators": ["xx"]}, "unknown generator"), ({"abc": "yes"}, "true or false")):
        c = ENGINE.check_compatibility(_data(g), _cfg(opts))
        assert not c.compatible and any(msg in r for r in c.reasons), c.reasons
    c = ENGINE.check_compatibility(_data(g), _cfg(task="symbolic-regression"))
    assert not c.compatible
    with pytest.raises(ValueError, match="needs a graph"):
        ENGINE.run(table, _cfg(), RunContext())
    small = ENGINE.check_compatibility(_data(barabasi_albert(30, 2, seed=0)), _cfg())
    assert small.compatible and "only 30 nodes" in small.warnings[0]
    assert ENGINE.estimate_resources(_data(g), _cfg()).seconds > 0


def test_usde_structure_cancellation_and_deadline() -> None:
    g = barabasi_albert(150, 2, seed=0)
    with pytest.raises(Cancelled):
        ENGINE.run(_data(g), _cfg(), RunContext(cancelled=lambda: True))
    with pytest.raises(Cancelled):
        ENGINE.run(_data(g), _cfg(), RunContext(deadline=time.monotonic() - 1))


def _strip(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("seconds", "created")}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def test_usde_structure_same_seed_same_result() -> None:
    g = barabasi_albert(120, 2, seed=3)
    a = ENGINE.run(_data(g), _cfg({**FAST, "generators": ["er", "ba", "pl"]}, seed=5), RunContext())
    b = ENGINE.run(_data(g), _cfg({**FAST, "generators": ["er", "ba", "pl"]}, seed=5), RunContext())
    assert _strip(a.details) == _strip(b.details) and a.recommended_id == b.recommended_id


def test_usde_structure_nested_sbm_unavailable_without_graph_tool() -> None:
    ok, why = graph_tool_nsbm.available()
    out = graph_tool_nsbm.nested_sbm(erdos_renyi(50, 4, seed=0))
    if not ok:
        assert out["status"] == "unavailable" and "conda" in out["reason"] and why == out["reason"]
    else:  # pragma: no cover - graph-tool is not installed in the test environment
        assert out["status"] == "ok"


# ------------------------------------------------------------------ graph-generator candidates
def test_usde_structure_generator_spec_check() -> None:
    check_spec({"generator": "barabasi_albert", "args": {"n": 100, "m": 2}, "seed": None})
    check_spec({"generator": "stochastic_block_model", "args": {"sizes": [5, 5], "p": [[0.5, 0.1], [0.1, 0.5]]}})
    for bad, msg in (({"generator": "nope", "args": {}}, "unknown generator"),
                     ({"generator": "barabasi_albert", "args": {"n": 100}}, "takes the arguments"),
                     ({"generator": "barabasi_albert", "args": {"n": 100, "m": 2.5}}, "integer"),
                     ({"generator": "watts_strogatz", "args": {"n": 100, "k": 4, "p": 2}}, "between"),
                     ({"generator": "random_regular", "args": {"n": 5, "k": 3}}, "even"),
                     ({"generator": "stochastic_block_model", "args": {"sizes": [5, 5], "p": [[0.5, 0.2], [0.1, 0.5]]}},
                      "symmetric"),
                     ({"generator": "erdos_renyi", "args": {"n": 10, "mean_degree": "__import__('os')"}}, "number"),
                     ({"generator": "erdos_renyi", "args": {"n": 10, "mean_degree": 2}, "code": "x"}, "spec is")):
        with pytest.raises(ValueError, match=msg):
            check_spec(bad)


def test_usde_structure_graph_generator_candidate_validation() -> None:
    ok = CandidateModel(id="cand-abc", kind="graph-generator", states=[],
                        generator_spec={"generator": "erdos_renyi", "args": {"n": 50, "mean_degree": 4.0}})
    assert ok.describe() == {"graph": "erdos_renyi(n=50, mean_degree=4.0)"}
    out = simulate_generator(ok, seed=3)
    assert out["n_nodes"] == 50 and out["n_edges"] == 100 and "mean_degree" in out["patterns"]
    assert simulate_generator(ok, seed=3) == out
    for kw in ({"generator_spec": {"generator": "erdos_renyi", "args": {"n": 50}}},
               {"generator_spec": {"generator": "erdos_renyi", "args": {"n": 50, "mean_degree": 4.0}},
                "equations": {"y": {"op": "var", "name": "x"}}}):
        with pytest.raises((ExpressionError, ValueError)):
            CandidateModel(id="cand-bad", kind="graph-generator", states=[], **kw)
    with pytest.raises((ExpressionError, ValueError)):
        CandidateModel(id="cand-bad", kind="ode", states=["x"], equations={},
                       generator_spec={"generator": "erdos_renyi", "args": {"n": 50, "mean_degree": 4.0}})


# ------------------------------------------------------------------ store, API and CLI


def _seeded_ba_edges(seed: int) -> bytes:
    """BA(120, 2) from a seeded igraph generator; unseeded draws gave no recommendation about 1 time in 12."""
    ig.set_random_number_generator(random.Random(seed))
    try:
        return "".join(f"{u} {v}\n" for u, v in ig.Graph.Barabasi(120, 2).get_edgelist()).encode()
    finally:
        ig.set_random_number_generator(random)


_EDGES = _seeded_ba_edges(0)


def test_usde_structure_job_api_and_candidate(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))
    assert client.post("/api/usde/datasets?filename=g.edgelist&dataset_id=ba-graph", content=_EDGES).status_code == 200
    cfg = {"engine_id": "D16", "dataset": {"dataset_id": "ba-graph"}, "objective": {"task": "structure-selection"},
           "options": {**FAST, "generators": ["er", "ba"]}, "time_limit_s": 300}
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
    assert exp["result"]["recommended_id"] == "barabasi_albert"
    assert client.get(f"/api/usde/experiments/{job['id']}/report?format=md").status_code == 200
    r = client.post("/api/usde/candidates", json={"experiment_id": job["id"]})
    assert r.status_code == 200, r.text
    cand = r.json()
    assert cand["kind"] == "graph-generator" and cand["generator_spec"]["generator"] == "barabasi_albert"
    assert cand["source_experiment"] == job["id"] and cand["label"] == "candidate (not a verified UNDE model)"
    sim = client.post(f"/api/usde/candidates/{cand['id']}/simulate", json={"seed": 4})
    assert sim.status_code == 200 and sim.json()["n_nodes"] == 120 and sim.json()["n_edges"] == 237
    stored = client.get(f"/api/usde/candidates/{cand['id']}").json()
    assert stored["generator_spec"] == cand["generator_spec"] and stored["equations_text"]["graph"].startswith("barabasi")


def test_usde_structure_cli(tmp_path: Path) -> None:
    from usde.cli import app

    p = tmp_path / "g.edgelist"
    p.write_bytes(_EDGES)
    runner = CliRunner()
    assert runner.invoke(app, ["dataset", "import", str(p), "--id", "ba-graph", "--data-dir", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["discover", "structure", "ba-graph", "--generator", "er", "--generator", "ba",
                            "--members", "6", "--n-boot", "2", "--no-abc", "--json", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    body = json.loads(r.output[r.output.index("{"):])
    assert body["result"]["recommended_id"] == "barabasi_albert"
    exp_id = body["experiment"]["id"] if "experiment" in body else body["id"]
    r = runner.invoke(app, ["candidates", "add", exp_id, "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    cand_id = r.output.split(":")[0]
    r = runner.invoke(app, ["candidates", "simulate", cand_id, "--seed", "2", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0 and json.loads(r.output)["n_nodes"] == 120


def test_usde_structure_bench_helpers() -> None:
    g = bench.make("erdos_renyi", 100, 0)
    h = bench.move_edges(g, 0.1, 0)
    assert h.n_edges == g.n_edges and h.fingerprint() != g.fingerprint()
    assert bench.move_edges(g, 0.1, 0).fingerprint() == h.fingerprint()
    rows = [bench.Row(t, s, 0.0, t, [t], t, 0.9, {t: 1.0}, [], 1.0) for t, _ in bench.TRUTHS for s in bench.SEEDS]
    assert bench.summary(rows)["gate_passed"] and "30 of 30" in bench.to_markdown(rows)
    rows[0].recommended = None
    rows[1].recommended = None
    rows[2].recommended = "barabasi_albert"
    rows[3].recommended = "barabasi_albert"
    assert not bench.summary(rows)["gate_passed"]


def test_usde_structure_engines_never_import_the_synthetic_factory() -> None:
    import usde

    base = Path(usde.__file__).parent
    files = list((base / "discovery" / "structure").rglob("*.py")) + list((base / "structure").rglob("*.py"))
    assert {"engine.py", "abc_rf.py", "selection.py", "graph_tool_nsbm.py"} <= {p.name for p in files}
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


@pytest.mark.slow
@pytest.mark.structure_gate
def test_usde_structure_benchmark_gate(tmp_path: Path) -> None:
    """The WP-S3 gate: at least 27 of the 30 noise-free n = 500 cases correct (run with -m structure_gate)."""
    rows = bench.run(jobs=4, cache_root=tmp_path)
    s = bench.summary(rows)
    assert s["clean_total"] == 30 and s["clean_correct"] >= bench.GATE, bench.to_markdown(rows)
