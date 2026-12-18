"""Laplacian renormalization group: specific heat, Kadanoff steps, verdict, engine, CLI, API (WP-S7, D-27)."""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits
from typer.testing import CliRunner

from unde.api import create_app
from unde.substrates.generators import barabasi_albert, erdos_renyi, lattice
from unde.substrates.static import StaticGraph
from usde.benchmarks import lrg as bench
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.structure.engine import StructureSelectionEngine
from usde.ingestion.readers import LoadedData
from usde.schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective
from usde.structure import lrg

ENGINE = StructureSelectionEngine()


def _cfg(options: dict[str, Any] | None = None, seed: int = 0) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="graph-data"),
                                  objective=DiscoveryObjective(task="laplacian-rg"), seed=seed,
                                  options={"n_null": 2} if options is None else options)


def _data(g: StaticGraph) -> LoadedData:
    return LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g)


def _spectrum(g: StaticGraph) -> tuple[np.ndarray, np.ndarray]:
    return lrg.laplacian_spectrum(lrg.undirected_simple(g))


# ------------------------------------------------------------------ entropy and specific heat


def test_usde_lrg_specific_heat_is_minus_the_entropy_derivative() -> None:
    lam, _ = _spectrum(barabasi_albert(200, 2, seed=1))
    taus = np.logspace(-2, 2, 4001)
    c = lrg.heat_curve(lam, taus)
    num = -np.gradient(c.entropy, np.log(taus))
    inner = slice(5, -5)
    assert np.allclose(c.specific_heat[inner], num[inner], rtol=1e-3, atol=1e-5)
    assert c.entropy_norm[0] == pytest.approx(1.0, abs=1e-3)  # tau -> 0: rho = I / N
    assert lrg.heat_curve(lam, np.array([1e4])).entropy_norm[0] == pytest.approx(0.0, abs=1e-9)  # one mode left


def test_usde_lrg_complete_graph_closed_form() -> None:
    # K_n: eigenvalues 0 (once) and n (n - 1 times); C = tau^2 n^2 p (1 - p), p = (n-1) e^{-n tau} / Z
    n = 30
    a = sp.csr_array(np.ones((n, n)) - np.eye(n))
    lam, _ = lrg.laplacian_spectrum(a)
    taus = np.logspace(-3, 1, 50)
    c = lrg.heat_curve(lam, taus)
    w = (n - 1) * np.exp(-n * taus)
    p = w / (1 + w)
    assert np.allclose(c.specific_heat, taus**2 * n**2 * p * (1 - p), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize(("shape", "expected"), [((1000,), 0.5), ((32, 32), 1.0)])
def test_usde_lrg_lattice_plateau_is_half_the_dimension(shape: tuple[int, ...], expected: float) -> None:
    lam, _ = _spectrum(lattice(shape))
    pl = lrg.heat_curve(lam).plateau
    assert pl is not None and pl["scale_invariant"]
    assert pl["c1"] == pytest.approx(expected, rel=0.1)
    assert pl["gamma"] == pytest.approx(pl["c1"] - 1)


def _ring(n: int) -> np.ndarray:
    return 2 - 2 * np.cos(2 * np.pi * np.arange(n) / n)


def test_usde_lrg_torus_finite_size() -> None:
    # D-27 diagnosis of the 3D gate item: the torus is a product of rings, so C_3D = 3 C_ring exactly,
    # and C1 approaches d/2 = 1.5 only as the torus grows (the 1 + 3/(8 tau) shoulder of the infinite lattice).
    lam, _ = _spectrum(lattice((11, 11, 11)))
    r = _ring(11)
    product = np.sort((r[:, None, None] + r[None, :, None] + r[None, None, :]).ravel())
    assert np.allclose(np.sort(lam), product, atol=1e-10)
    c3 = lrg.heat_curve(lam)
    assert np.allclose(c3.specific_heat, 3 * lrg.heat_curve(r, c3.taus).specific_heat, atol=1e-10)
    c1 = []
    for n in (11, 22, 40):
        r = _ring(n)
        pl = lrg.heat_curve((r[:, None, None] + r[None, :, None] + r[None, None, :]).ravel()).plateau
        assert pl is not None
        c1.append(pl["c1"])
    assert c1[0] > 1.8 and c1[0] > c1[1] > c1[2] and c1[2] == pytest.approx(1.5, rel=0.05)


def test_usde_lrg_er_has_no_plateau() -> None:
    lam, _ = _spectrum(erdos_renyi(400, 6, seed=2))
    pl = lrg.heat_curve(lam).plateau
    assert pl is None or not pl["scale_invariant"]


def test_usde_lrg_refuses_large_and_empty() -> None:
    with pytest.raises(ValueError, match="limited to 5000 nodes"):
        lrg.laplacian_spectrum(sp.csr_array((5001, 5001)))
    with pytest.raises(ValueError, match="no links"):
        lrg.flow(StaticGraph.from_edges(5, [], []))
    with pytest.raises(ValueError, match="no links"):
        lrg.tau_grid(np.zeros(4))


# ------------------------------------------------------------------ coarse-graining


def test_usde_lrg_blocks_partition_and_contraction() -> None:
    g = barabasi_albert(300, 1, seed=4)
    a = lrg.undirected_simple(g)
    lam, vec = lrg.laplacian_spectrum(a)
    st = lrg.coarse_grain(lam, vec, lrg.heat_curve(lam))
    assert st is not None and st.reached_target and st.n_blocks <= 150
    assert st.labels.shape == (300,) and set(st.labels.tolist()) == set(range(st.n_blocks))
    b = lrg.contract(a, st.labels, st.n_blocks)
    assert b.shape == (st.n_blocks, st.n_blocks) and b.diagonal().sum() == 0
    assert (b != b.T).nnz == 0
    coo = sp.triu(a, k=1).tocoo()
    expected = {(min(x, y), max(x, y)) for x, y in zip(st.labels[coo.row], st.labels[coo.col], strict=True) if x != y}
    got = {(int(i), int(j)) for i, j in zip(*sp.triu(b, k=1).nonzero(), strict=True)}
    assert got == expected


def test_usde_lrg_vertex_transitive_graphs_do_not_coarse_grain() -> None:
    # every rho_ii is equal and rho_ij < rho_ii (rho is positive definite): no pair reaches rho' >= 1
    fl = lrg.flow(lattice((12, 12)), steps=2)
    assert len(fl.scales) == 1 and fl.stopped == "no tau merges any nodes"
    assert [c for c, _ in fl.warnings] == ["no-reduction"]


def test_usde_lrg_flow_records_and_peak_rule() -> None:
    fl = lrg.flow(barabasi_albert(400, 1, seed=3), steps=3)
    assert [s.step for s in fl.scales] == [0, 1, 2, 3]
    assert all(b.n_nodes <= a.n_nodes / 2 for a, b in zip(fl.scales, fl.scales[1:], strict=False))
    assert all(s.coarse is not None for s in fl.scales[:-1]) and fl.scales[-1].coarse is None
    d = fl.scales[0].as_dict()
    assert {"curve", "plateau", "next", "mean_degree", "degree_cv", "average_clustering"} <= set(d)
    pk = lrg.flow(erdos_renyi(300, 6, seed=1), steps=2, rule="peak")
    assert pk.scales[0].coarse is None or pk.scales[0].coarse.rule == "peak"
    with pytest.raises(ValueError, match="unknown rule"):
        lrg.coarse_grain(*_spectrum(barabasi_albert(50, 1, seed=0)), lrg.heat_curve(_spectrum(
            barabasi_albert(50, 1, seed=0))[0]), rule="median")


def test_usde_lrg_same_result_for_one_and_four_threads() -> None:
    gs = [barabasi_albert(400, 2, seed=5), lattice((20, 20), periodic=False)]
    for g in gs:
        with threadpool_limits(1):
            a = lrg.flow(g, steps=2)
        with threadpool_limits(4):
            b = lrg.flow(g, steps=2)
        assert [s.n_nodes for s in a.scales] == [s.n_nodes for s in b.scales]
        for x, y in zip(a.scales, b.scales, strict=True):
            if x.coarse is not None:
                assert y.coarse is not None and np.array_equal(x.coarse.labels, y.coarse.labels)


def test_usde_lrg_node_order_does_not_matter() -> None:
    g = barabasi_albert(300, 1, seed=6)
    perm = np.random.default_rng(0).permutation(g.n_nodes)
    coo = g.to_scipy().tocoo()
    h = StaticGraph.from_edges(g.n_nodes, perm[coo.row], perm[coo.col])
    a, b = lrg.flow(g, steps=2), lrg.flow(h, steps=2)
    assert [s.n_nodes for s in a.scales] == [s.n_nodes for s in b.scales]
    assert [s.n_edges for s in a.scales] == [s.n_edges for s in b.scales]
    # the same blocks, relabelled: node i of g is node perm[i] of h
    assert a.scales[0].coarse is not None and b.scales[0].coarse is not None
    la, lb = a.scales[0].coarse.labels, b.scales[0].coarse.labels[perm]
    pairs = set(zip(la.tolist(), lb.tolist(), strict=True))
    assert len(pairs) == len(set(la.tolist())) == len(set(lb.tolist()))


def test_usde_lrg_verdicts() -> None:
    assert lrg.invariance(lrg.flow(lattice((32, 32), periodic=False), steps=3))["label"] == "invariant under LRG"
    v = lrg.invariance(lrg.flow(barabasi_albert(1000, 1, seed=100), steps=3))
    assert v["label"] == "invariant under LRG" and v["degree_invariant"] and v["spectral_invariant"]
    er = lrg.invariance(lrg.flow(erdos_renyi(1000, 4, seed=100), steps=3))
    assert er["label"] == "not invariant" and any("mean degree drifts" in r for r in er["reasons"])
    assert lrg.degree_shape_distance(lrg.undirected_simple(lattice((10, 10))),
                                     lrg.undirected_simple(lattice((10, 10)))) == 0.0


# ------------------------------------------------------------------ engine


@pytest.fixture(scope="module")
def result() -> Any:
    return ENGINE.run(_data(barabasi_albert(300, 1, seed=3)), _cfg(), RunContext())


def test_usde_lrg_engine_result(result: Any) -> None:
    d = result.details
    assert result.engine_id == "D16" and d["task"] == "laplacian-rg" and d["evidence_status"] == "candidate"
    for k in ("method", "null_model", "seed", "assumptions", "options", "observed", "scales", "membership",
              "specific_heat", "invariance", "thresholds", "fingerprint_drift"):
        assert k in d, k
    assert "Villegas" in d["method"] and d["seed"] == 0 and result.candidates == []
    assert d["invariance"]["label"] in ("invariant under LRG", "not invariant", "mixed")
    n0 = d["observed"]["analysed_nodes"]
    assert all(len(m) == n0 for m in d["membership"]) and len(d["membership"]) == len(d["scales"]) - 1
    assert all("edges" in s for s in d["scales"][1:]) and "edges" not in d["scales"][0]
    assert d["scales"][1]["patterns"] and "1" in d["fingerprint_drift"]
    assert "lrg-gate-failed" in {w.code for w in result.warnings}
    assert json.dumps(result.model_dump(mode="json"))


def test_usde_lrg_engine_is_deterministic(result: Any) -> None:
    again = ENGINE.run(_data(barabasi_albert(300, 1, seed=3)), _cfg(), RunContext())
    strip = ("seconds",)
    a = {k: v for k, v in result.details.items() if k not in strip}
    b = {k: v for k, v in again.details.items() if k not in strip}
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_usde_lrg_engine_warnings_and_refusals() -> None:
    two = StaticGraph.from_edges(80, list(range(0, 39)) + list(range(40, 79)), list(range(1, 40)) + list(range(41, 80)))
    r = ENGINE.run(_data(two), _cfg({"fingerprint": 0, "steps": 1}), RunContext())
    codes = {w.code for w in r.warnings}
    assert {"disconnected", "few-nodes"} <= codes  # a path: 40 of 80 nodes analysed
    w = StaticGraph.from_edges(60, np.arange(59), np.arange(1, 60), np.ones(59) * 2.0, directed=True)
    r = ENGINE.run(_data(w), _cfg({"fingerprint": 0, "steps": 1}), RunContext())
    assert {"weights-ignored", "directed-ignored"} <= {x.code for x in r.warnings}
    ring = ENGINE.run(_data(lattice((150,))), _cfg({"fingerprint": 0}), RunContext())
    assert {"no-reduction", "few-scales"} <= {x.code for x in ring.warnings}
    for opts, msg in [({"steps": 0}, "between 1 and 8"), ({"rule": "median"}, "rule"),
                      ({"frobnicate": 1}, "unknown option")]:
        c = ENGINE.check_compatibility(_data(barabasi_albert(50, 1, seed=0)), _cfg(opts))
        assert not c.compatible and any(msg in x for x in c.reasons), c.reasons
    assert not ENGINE.check_compatibility(_data(StaticGraph.from_edges(5, [], [])), _cfg()).compatible
    big = StaticGraph.from_edges(5002, np.arange(5001), np.arange(1, 5002))
    c = ENGINE.check_compatibility(_data(big), _cfg())
    assert not c.compatible and any("5000 nodes" in x for x in c.reasons)
    with pytest.raises(ValueError):
        ENGINE.run(_data(big), _cfg(), RunContext())


def test_usde_lrg_engine_cancellation() -> None:
    with pytest.raises(Cancelled):
        ENGINE.run(_data(barabasi_albert(200, 1, seed=1)), _cfg(), RunContext(cancelled=lambda: True))


def test_usde_lrg_metadata_lists_the_task() -> None:
    m = ENGINE.metadata()
    assert "lrg-kadanoff" in m.backends and "laplacian-rg" in m.summary
    assert {"steps", "rule", "reduction", "fingerprint"} <= set(m.options)
    assert any(x.startswith("laplacian-rg:") for x in m.limitations)


def _edges(g: StaticGraph) -> bytes:
    coo = sp.triu(g.to_scipy(), k=1).tocoo()
    return "".join(f"{u}\t{v}\n" for u, v in zip(coo.row, coo.col, strict=True)).encode()


def _wait(client: TestClient, job_id: str, timeout: float = 300) -> dict[str, Any]:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/usde/discovery/jobs/{job_id}").json()
        if s["status"] in ("succeeded", "failed", "cancelled"):
            return s
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_usde_lrg_job_api(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))
    data = _edges(barabasi_albert(200, 1, seed=2))
    assert client.post("/api/usde/datasets?filename=g.edgelist&dataset_id=tree", content=data).status_code == 200
    cfg = {"engine_id": "D16", "dataset": {"dataset_id": "tree"}, "objective": {"task": "laplacian-rg"},
           "options": {"fingerprint": 0, "steps": 2}, "time_limit_s": 300}
    assert client.post("/api/usde/discovery/compatibility", json=cfg).json()["compatible"]
    job = client.post("/api/usde/discovery/jobs", json={"configuration": cfg}).json()
    assert _wait(client, job["id"])["status"] == "succeeded"
    exp = client.get(f"/api/usde/experiments/{job['id']}").json()
    assert exp["result"]["details"]["task"] == "laplacian-rg"
    assert client.get(f"/api/usde/experiments/{job['id']}/report?format=md").status_code == 200


def test_usde_lrg_cli_and_saved_scales(tmp_path: Path) -> None:
    from usde.cli import app
    from usde.datasets import DatasetStore

    p = tmp_path / "g.edgelist"
    p.write_bytes(_edges(barabasi_albert(200, 1, seed=2)))
    runner = CliRunner()
    assert runner.invoke(app, ["dataset", "import", str(p), "--id", "tree", "--data-dir", str(tmp_path)]).exit_code == 0
    r = runner.invoke(app, ["discover", "laplacian-rg", "tree", "--steps", "2", "--no-fingerprint", "--save-scales",
                            "--json", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    body = json.loads(r.stdout[r.stdout.index("{"):])
    scales = body["result"]["details"]["scales"]
    assert len(scales) == 3
    store = DatasetStore(tmp_path / "datasets")
    saved = [d for d in store.list() if d.id != "tree"]
    assert len(saved) == 2
    for ds in saved:
        assert ds.provenance["evidence_status"] == "inferred" and ds.provenance["derived_from"] == "tree"
    sizes = sorted(s["n_nodes"] for s in scales[1:])
    loaded = sorted(store.load(d.id).graph.n_nodes for d in saved)  # type: ignore[union-attr]
    assert loaded == sizes


# ------------------------------------------------------------------ benchmark helpers and house rules


def test_usde_lrg_bench_helpers() -> None:
    g = bench.make("grid_2d", 3)
    assert g.n_nodes == 1521 and g.n_edges == 2 * 39 * 38
    assert bench.make("ba_m1", 0).n_nodes == bench.N and bench.make("ba_m1 (peak rule)", 0).n_edges == bench.N - 1
    rows = [bench.Row("er_k4", s, "not invariant", label="not invariant") for s in range(4)]
    rows.append(bench.Row("er_k4", 4, "not invariant", label="mixed"))
    tori = [bench.TorusRow("torus_39x39", 1.0, 1.05, 1.2, 0.1), bench.TorusRow("torus_11x11x11", 1.5, 1.86, 0.8, 0.1)]
    s = bench.summary({"rows": rows, "tori": tori})
    assert s["er_k4"] == {"passed": 4, "of": 5} and not s["tori"] and not s["gate"]
    assert not bench.Row("ba_m2", 0, None).gated and math.isclose(bench.C1_TOL, 0.1)


def test_usde_lrg_never_imports_the_synthetic_factory() -> None:
    import usde

    base = Path(usde.__file__).parent
    for path in (base / "discovery" / "structure" / "lrg_engine.py", base / "structure" / "lrg.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                mods = [node.module or ""] + [a.name for a in node.names]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for mod in mods:
                assert "synthetic" not in mod and "manifest" not in mod and "benchmarks" not in mod, f"{path}: {mod}"


@pytest.mark.slow
def test_usde_lrg_3d_lattice_plateau_is_reported() -> None:
    # 10^3 torus: the stretch between the lattice spacing and the system size is short, so the plateau is
    # neither long nor at d/2 = 1.5 (D-27); this records what the code reports, it is not the gate
    lam, _ = _spectrum(lattice((10, 10, 10)))
    pl = lrg.heat_curve(lam).plateau
    assert pl is not None and pl["decades"] < lrg.PLATEAU_DECADES and pl["c1"] > 1.5


@pytest.mark.slow
def test_usde_lrg_benchmark_gate() -> None:
    """The WP-S7 gate (about 4 min): 4 of 5 per invariance class, and both lattice specific heats within 10 %.

    Recorded at commit 46c51a3: every invariance class 5 of 5, the 39 x 39 torus C1 = 1.030 (pass), the 11^3
    torus C1 = 1.856 (fail; expected 1.5). The invariance classes and the 2D torus are asserted; the 3D torus is an
    expected failure until a new, stated run passes it (D-27).
    """
    res = bench.run()
    s = bench.summary(res)
    table = bench.to_markdown(res)
    for kind in bench.EXPECTED:
        assert s[kind]["passed"] >= bench.GATE, table
    tori = {t.kind: t for t in res["tori"]}
    assert tori["torus_39x39"].passed, table
    if not tori["torus_11x11x11"].passed:
        pytest.xfail(f"3D torus C1 = {tori['torus_11x11x11'].c1:.3f}, not 1.5 (recorded failure, D-27)")
    assert s["gate"], table
