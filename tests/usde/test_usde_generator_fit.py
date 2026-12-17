"""WP-S2: generator fitting with parametric bootstrap, ensembles, cache, API and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import igraph as ig
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from unde.api import create_app
from unde.substrates.generators import (
    barabasi_albert,
    erdos_renyi,
    random_regular,
    ring,
    watts_strogatz,
)
from unde.substrates.static import StaticGraph
from usde.benchmarks.generators import CASES, check
from usde.discovery.base import Cancelled, RunContext
from usde.schemas import GeneratorFits
from usde.structure import generators as gen
from usde.structure.ensemble import generator_ensemble
from usde.structure.generators import (
    build_from_spec,
    fit_all,
    fit_generator,
    power_law_configuration_es,
    resolve_names,
)


# ------------------------------------------------------------------ the recovery gate
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", CASES, ids=[f"{c.generator}-{i}" for i, c in enumerate(CASES)])
def test_usde_generator_recovery_n200(case: object, seed: int) -> None:
    graph = case.make(200, seed)  # type: ignore[attr-defined]
    fit = fit_generator(graph, case.generator, n_boot=30, seed=seed)  # type: ignore[attr-defined]
    ok, detail = check(case, 200, fit, graph)  # type: ignore[arg-type]
    assert ok, detail
    assert fit.evidence_status == "candidate"


@pytest.mark.slow
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("case", CASES, ids=[f"{c.generator}-{i}" for i, c in enumerate(CASES)])
def test_usde_generator_recovery_n1000(case: object, seed: int) -> None:
    graph = case.make(1000, seed)  # type: ignore[attr-defined]
    fit = fit_generator(graph, case.generator, n_boot=30, seed=seed)  # type: ignore[attr-defined]
    ok, detail = check(case, 1000, fit, graph)  # type: ignore[arg-type]
    assert ok, detail


# ------------------------------------------------------------------ estimators
def test_usde_generator_ba_edge_count_formula() -> None:
    for n in (10, 57, 300):
        for m in (1, 2, 3, 7):
            assert barabasi_albert(n, m, seed=1).n_edges == gen._ba_edges(n, m)


def test_usde_generator_power_law_es_terminates_where_unde_hangs() -> None:
    """UNDE's rejection sampler does not finish on these; the edge-switching version does."""
    for k_min, seed in ((2, 0), (1, 1)):
        g = power_law_configuration_es(200, 2.5, k_min, seed=seed)
        assert 0 < g.n_nodes <= 200
        g2 = power_law_configuration_es(200, 2.5, k_min, seed=seed)
        assert np.array_equal(g.indices, g2.indices) and np.array_equal(g.indptr, g2.indptr)
    deg = np.diff(power_law_configuration_es(300, 2.2, 1, giant_only=False, seed=3).indptr)
    assert ig.is_graphical(deg.tolist())
    with pytest.raises(ValueError):
        power_law_configuration_es(10, 0.5, 1)


def test_usde_generator_build_from_spec_rebuilds_each_fit() -> None:
    graphs = {"erdos_renyi": erdos_renyi(120, 6, seed=0), "barabasi_albert": barabasi_albert(120, 3, seed=0),
              "watts_strogatz": watts_strogatz(120, 6, 0.1, seed=0), "random_regular": random_regular(120, 4, seed=0),
              "power_law_configuration_es": power_law_configuration_es(120, 2.5, 2, seed=0)}
    for name, g in graphs.items():
        fit = fit_generator(g, name, n_boot=0)
        h = build_from_spec({**fit.spec, "seed": 9})
        assert h.n_nodes <= g.n_nodes and h.n_nodes >= 0.5 * g.n_nodes, name
        assert h.fingerprint() == build_from_spec({**fit.spec, "seed": 9}).fingerprint()


# ------------------------------------------------------------------ refusals and warnings
def test_usde_generator_not_applicable_cases() -> None:
    directed = StaticGraph.from_edges(5, [0, 1, 2, 3], [1, 2, 3, 4], directed=True)
    f = fit_generator(directed, "erdos_renyi", n_boot=0)
    assert f.status == "not-applicable" and "directed" in f.reason and f.params == []
    assert fit_generator(erdos_renyi(50, 4, seed=0), "directed_random", n_boot=0).status == "not-applicable"
    assert "equal degrees" in fit_generator(erdos_renyi(50, 4, seed=0), "random_regular", n_boot=0).reason
    assert "no triangles" in fit_generator(ring(30), "watts_strogatz", n_boot=0).reason
    with pytest.raises(ValueError, match="at least 3 nodes"):
        fit_all(StaticGraph.from_edges(2, [0], [1]))
    with pytest.raises(ValueError, match="at least one edge"):
        fit_all(StaticGraph.from_edges(5, [], []))
    with pytest.raises(ValueError, match="unknown generator"):
        resolve_names(["nope"])
    assert resolve_names(["er", "ba", "er"]) == ["erdos_renyi", "barabasi_albert"]


def test_usde_generator_named_warnings() -> None:
    codes = lambda f: {w.code for w in f.warnings}  # noqa: E731
    assert "few-samples" in codes(fit_generator(erdos_renyi(30, 4, seed=0), "erdos_renyi", n_boot=0))
    assert "boundary-estimate" in codes(fit_generator(watts_strogatz(200, 6, 0.0, seed=0), "watts_strogatz", n_boot=0))
    assert "not-exact" in codes(fit_generator(erdos_renyi(200, 7, seed=0), "barabasi_albert", n_boot=0))
    two = StaticGraph.from_edges(8, [0, 1, 2, 4, 5, 6], [1, 2, 0, 5, 6, 4])
    assert "disconnected" in codes(fit_generator(two, "barabasi_albert", n_boot=0))
    w = StaticGraph.from_edges(60, list(range(60)), [(i + 1) % 60 for i in range(60)], weights=np.ones(60))
    assert "weights-ignored" in codes(fit_generator(w, "erdos_renyi", n_boot=0))


def test_usde_generator_biased_estimator_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refits that land systematically above the estimate raise biased-estimator."""
    real = gen._simulate
    monkeypatch.setattr(gen, "_simulate", lambda name, args, seed: real(
        name, {**args, "mean_degree": 8.0 + (seed % 5) * 0.2}, seed))
    f = fit_generator(erdos_renyi(200, 6, seed=0), "erdos_renyi", n_boot=20)
    p = f.params[0]
    assert p.bias is not None and p.bias > 1.5 and "biased-estimator" in {w.code for w in f.warnings}


def test_usde_generator_bootstrap_summaries() -> None:
    f = fit_generator(watts_strogatz(200, 6, 0.1, seed=1), "watts_strogatz", n_boot=20, seed=1)
    k, p = f.params
    assert k.recovery_share == 1.0 and k.se == 0.0
    assert p.se is not None and p.se > 0 and p.ci_low is not None and p.ci_high is not None
    assert p.ci_low <= p.value <= p.ci_high
    assert "SeedSequence" in f.method and f.n_boot == 20


def test_usde_generator_cancellation() -> None:
    with pytest.raises(Cancelled):
        fit_generator(erdos_renyi(100, 4, seed=0), "erdos_renyi", n_boot=5, ctx=RunContext(cancelled=lambda: True))


# ------------------------------------------------------------------ determinism
def _strip(d: dict) -> dict:
    d = json.loads(json.dumps(d))
    for f in d["fits"]:
        f.pop("seconds")
    return d


def test_usde_generator_same_seed_same_fits() -> None:
    g = barabasi_albert(150, 3, seed=0)
    a = fit_all(g, ["ws", "sbm", "pl"], n_boot=5, seed=3).model_dump(mode="json")
    b = fit_all(g, ["ws", "sbm", "pl"], n_boot=5, seed=3).model_dump(mode="json")
    assert _strip(a) == _strip(b)


_SUB = """
import json, sys
from unde.substrates.generators import stochastic_block_model
from usde.structure.generators import fit_all
g = stochastic_block_model([250, 250], [[0.04, 0.004], [0.004, 0.04]], seed=1)
d = fit_all(g, ["sbm", "ws"], n_boot=3, seed=2).model_dump(mode="json")
for f in d["fits"]:
    f.pop("seconds")
sys.stdout.write(json.dumps(d))
"""


def test_usde_generator_same_across_blas_thread_counts() -> None:
    """500 nodes: above the dense limit of the SBM embedding, so ARPACK runs."""
    outs = []
    for t in ("1", "4"):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": t, "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t}
        r = subprocess.run([sys.executable, "-c", _SUB], env=env, capture_output=True, text=True, timeout=600,
                           check=True)
        outs.append(json.loads(r.stdout))
    assert outs[0]["fits"][0]["labels"] == outs[1]["fits"][0]["labels"]
    for fa, fb in zip(outs[0]["fits"], outs[1]["fits"], strict=True):
        for pa, pb in zip(fa["params"], fb["params"], strict=True):
            if isinstance(pa["value"], float):
                assert pb["value"] == pytest.approx(pa["value"], rel=1e-9)
            else:
                assert pa["value"] == pb["value"]


# ------------------------------------------------------------------ ensembles
def test_usde_generator_ensemble_places_the_observed_graph() -> None:
    g = barabasi_albert(200, 3, seed=0)
    own = generator_ensemble(g, fit_generator(g, "barabasi_albert", n_boot=0), n_members=12, seed=1)
    assert own.n_members == 12 and len(own.members) == 12
    for q in own.quantiles.values():
        assert q["2.5"] <= q["50"] <= q["97.5"]
    inside = [p for p in own.observed_percentile.values() if p is not None and 0.025 <= p <= 0.975]
    assert len(inside) >= 0.8 * len(own.observed_percentile)
    er = generator_ensemble(g, fit_generator(g, "erdos_renyi", n_boot=0), n_members=12, seed=1)
    assert er.observed_percentile["degree_cv"] == 1.0
    assert er.distance is not None and own.distance is not None and er.distance > 3 * own.distance
    assert er.fingerprint_settings == {"n_null": 10, "n_boot": 0}


def test_usde_generator_ensemble_refusals() -> None:
    g = erdos_renyi(60, 4, seed=0)
    with pytest.raises(ValueError, match="not-applicable"):
        generator_ensemble(g, fit_generator(g, "random_regular", n_boot=0))
    with pytest.raises(ValueError, match="at least 2"):
        generator_ensemble(g, fit_generator(g, "erdos_renyi", n_boot=0), n_members=1)


# ------------------------------------------------------------------ cache, API and CLI
_EDGES = "".join(f"{u} {v}\n" for u, v in ig.Graph.Barabasi(120, 2).get_edgelist()).encode()


def test_usde_generator_fits_api(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))
    assert client.post("/api/usde/datasets?filename=g.edgelist&dataset_id=ba-graph", content=_EDGES).status_code == 200
    r = client.get("/api/usde/datasets/ba-graph/generator-fits?generators=er,ba&n_boot=3")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cached"] is False and [f["generator"] for f in body["fits"]] == ["erdos_renyi", "barabasi_albert"]
    GeneratorFits.model_validate({k: v for k, v in body.items() if k not in ("cached", "dataset_version")})
    assert client.get("/api/usde/datasets/ba-graph/generator-fits?generators=er,ba&n_boot=3").json()["cached"] is True
    assert client.get("/api/usde/datasets/ba-graph/generator-fits?n_boot=51").status_code == 422
    assert client.get("/api/usde/datasets/ba-graph/generator-fits?generators=xx").status_code == 422
    client.post("/api/usde/datasets?filename=t.csv&dataset_id=table-data", content=b"x,y\n1,2\n3,4\n5,6\n")
    r = client.get("/api/usde/datasets/table-data/generator-fits?generators=er")
    assert r.status_code == 422 and "not a network" in r.text
    assert client.get("/api/usde/datasets/no-such/generator-fits").status_code == 404


def test_usde_generator_fits_cli(tmp_path: Path) -> None:
    from usde.cli import app

    p = tmp_path / "g.edgelist"
    p.write_bytes(_EDGES)
    runner = CliRunner()
    assert runner.invoke(app, ["dataset", "import", str(p), "--id", "ba-graph", "--data-dir", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["dataset", "fit-generators", "ba-graph", "--generators", "er,ba,rr", "--n-boot", "3",
                            "--ensemble", "3", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "barabasi_albert | fitted" in r.output and "not applicable" in r.output and "distance" in r.output
    r = runner.invoke(app, ["dataset", "fit-generators", "ba-graph", "--generators", "ba", "--n-boot", "2", "--json",
                            "--data-dir", str(tmp_path)])
    assert r.exit_code == 0 and json.loads(r.output)["fits"][0]["params"][0]["value"] == 2


def test_usde_generator_modules_are_covered_by_the_no_synthetic_check() -> None:
    import usde

    names = {p.name for p in (Path(usde.__file__).parent / "structure").glob("*.py")}
    assert {"generators.py", "ensemble.py", "sbm.py"} <= names
