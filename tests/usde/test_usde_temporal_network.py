"""D17 temporal network inference: segment costs, partition, engine, refusals, warnings, CLI, API (WP-S8, D-28).

Data are simulated here with USDE's own integrator (graph diffusion, the equations of the
reference system ``graph-diffusion``) on seeded UNDE graphs, piece by piece across a graph
switch, so the tests are fast; the gate (``usde.benchmarks.temporal``) uses the
synthetic-data factory and UNDE's Kuramoto.

Stated tolerances (fixed before running): on 20 nodes, 20 noise-free runs, one switch at
t = 0.5, D17 finds exactly that switch (to one block) and edge F1 >= 0.9 in both segments;
on the same data without a switch it finds none.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits
from typer.testing import CliRunner

from usde.benchmarks import temporal as bench
from usde.benchmarks.network_recovery import edge_metrics
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.network import temporal as tn
from usde.discovery.network.reconstruction import NetworkReconstructionEngine, _lstsq
from usde.expressions import parse
from usde.ingestion.readers import LoadedData, read
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, ReaderConfig
from usde.simulation.ode import NetworkTerms, integrate, network_rhs

ENGINE = tn.TemporalNetworkEngine()
OPTS: dict[str, Any] = {"coupling_term": "x_j - x_i", "trajectory_column": "run"}


def _graph(n: int, seed: int) -> Any:
    import unde

    return unde.graphs.erdos_renyi(n, 4.0, seed=seed)


def _pairs(g: Any) -> set[tuple[str, str]]:
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    return {(str(int(j)), str(int(i))) for i, j in zip(rows, g.indices, strict=True)}


def switching_table(graphs: list[Any], switch_at: list[float], runs: int = 20, t_end: float = 1.0,
                    n_samples: int = 201, seed: int = 0, shift: float = 0.0) -> LoadedData:
    """Graph diffusion that switches graph at ``switch_at`` (state carried over), runs in column ``run``."""
    rng = np.random.default_rng(seed)
    n = graphs[0].n_nodes
    t = np.linspace(0.0, t_end, n_samples)
    cuts = [0, *[int(np.argmin(np.abs(t - s))) for s in switch_at], n_samples - 1]
    frames = []
    for r in range(runs):
        y = rng.normal(0.0, 1.0, n)
        pieces = []
        for k, g in enumerate(graphs):
            f = network_rhs({"x": NetworkTerms(None, parse("x_j - x_i"))}, ["x"], {}, g)
            x = integrate(f, y, t[cuts[k]:cuts[k + 1] + 1], ["x"], n_nodes=n).series["x"]
            y = x[-1]
            pieces.append(x if k == 0 else x[1:])
        x = np.vstack(pieces)
        df = pd.DataFrame(x, columns=[f"x_{k}" for k in range(n)])
        df.insert(0, "run", r)
        df.insert(0, "t", t + (shift if r == 0 else 0.0))
        frames.append(df)
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
    return read(csv, "nodes.csv", ReaderConfig(time_column="t"))


def _cfg(options: dict[str, Any], task: str = "temporal-network") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D17", dataset=DatasetRef(dataset_id="any-data"),
                                  objective=DiscoveryObjective(task=task, time_column="t"),  # type: ignore[arg-type]
                                  options=options, seed=3)


@pytest.fixture(scope="module")
def graphs() -> list[Any]:
    return [_graph(20, 1), _graph(20, 2)]


@pytest.fixture(scope="module")
def switched(graphs: list[Any]) -> LoadedData:
    return switching_table(graphs, [0.5])


@pytest.fixture(scope="module")
def steady(graphs: list[Any]) -> LoadedData:
    return switching_table(graphs[:1], [])


@pytest.fixture(scope="module")
def switched_result(switched: LoadedData) -> Any:
    return ENGINE.run(switched, _cfg(OPTS), RunContext())


# ------------------------------------------------------------------ numerics


def test_usde_temporal_segment_rss_equals_direct_fit() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(300, 6)) * np.array([1, 10, 0.1, 1, 1, 5])
    y = z @ rng.normal(size=6) + 0.1 * rng.normal(size=300)
    block = np.repeat(np.arange(10), 30)
    g = tn.block_grams(tn.Design([z], [y]), block, 10)
    for lo, hi in ((0, 10), (2, 7), (4, 5)):
        sel = (block >= lo) & (block < hi)
        coef = _lstsq(z[sel], y[sel], tn.rec.RIDGE)
        resid = y[sel] - z[sel] @ coef
        assert tn.segment_rss(g, 0, lo, hi) == pytest.approx(float(resid @ resid), rel=1e-6)


def _linear(switch: bool, seed: int = 0) -> tuple[tn.Design, np.ndarray]:
    rng = np.random.default_rng(seed)
    block = np.repeat(np.arange(20), 40)
    zs, ys = [], []
    for _ in range(4):
        z = rng.normal(size=(800, 5))
        w1, w2 = rng.normal(size=5), rng.normal(size=5)
        w = np.where((block >= 12)[:, None] & switch, w2, w1)
        zs.append(z)
        ys.append((z * w).sum(axis=1) + 0.05 * rng.normal(size=800))
    return tn.Design(zs, ys), block


@pytest.mark.parametrize("switch", [True, False])
def test_usde_temporal_partition_finds_the_switch(switch: bool) -> None:
    design, block = _linear(switch)
    g = tn.block_grams(design, block, 20)
    sigma2, phi, chunks = tn.noise_scale(design, block, 20, np.zeros(block.size, np.int64))
    assert chunks > 1 and np.all(sigma2 > 0) and np.all(phi >= 1)
    cost = tn.cost_matrix(g, sigma2 * phi, min_rows=30)
    pen = float(sum(design.p)) * np.log(block.size)
    bounds, totals = tn.partition(cost, pen, max_changes=3)
    assert bounds == ([0, 12, 20] if switch else [0, 20])
    assert len(totals) == 4
    if switch:
        (sw,) = tn.switch_report(cost, pen, bounds)
        assert sw["block"] == 12 and sw["delta_bic"] > 0
        assert sw["interval_blocks"][0] <= 12 <= sw["interval_blocks"][1]


def test_usde_temporal_partition_respects_min_rows() -> None:
    design, block = _linear(True)
    g = tn.block_grams(design, block, 20)
    cost = tn.cost_matrix(g, np.ones(4), min_rows=500)
    assert tn.partition(cost, 1.0, 5)[0] == [0, 20]  # 480 rows after block 12 is too few
    with pytest.raises(ValueError, match="min_rows"):
        tn.partition(tn.cost_matrix(g, np.ones(4), min_rows=10_000), 1.0, 5)


# ------------------------------------------------------------------ engine


def test_usde_temporal_finds_switch_and_segment_networks(switched_result: Any, graphs: list[Any]) -> None:
    d = switched_result.details
    assert d["n_change_points"] == 1
    (cp,) = d["change_points"]
    assert abs(cp["t"] - 0.5) <= 0.025 and cp["delta_bic"] > 0
    assert cp["interval"][0] <= cp["t"] <= cp["interval"][1]
    assert [s["t_from"] for s in d["segments"]] == [0.0, cp["t"]]
    for seg, g in zip(d["segments"], graphs, strict=True):
        found = {(e["source"], e["target"]) for e in d["inferred_edges"] if e["t_from"] == seg["t_from"]}
        assert edge_metrics(found, _pairs(g))["f1"] >= 0.9
    for e in d["inferred_edges"]:
        assert e["evidence_status"] == "inferred" and e["t_from"] is not None and e["t_to"] > e["t_from"]
    (ch,) = d["changes"]
    assert ch["added"] and ch["removed"]
    assert d["evidence_status"] == "inferred" and switched_result.candidates == []
    assert d["seed"] == 3 and "piecewise constant" in " ".join(d["assumptions"])
    assert d["method"].startswith("optimal partitioning") and d["null_model"].startswith("none")


def test_usde_temporal_no_switch_on_steady_network(steady: LoadedData, graphs: list[Any]) -> None:
    res = ENGINE.run(steady, _cfg(OPTS), RunContext())
    d = res.details
    assert d["n_change_points"] == 0 and len(d["segments"]) == 1
    assert "no-change-found" in {w.code for w in res.warnings}
    found = {(e["source"], e["target"]) for e in d["inferred_edges"]}
    assert edge_metrics(found, _pairs(graphs[0]))["f1"] >= 0.9


def test_usde_temporal_deterministic_and_thread_independent(switched: LoadedData, switched_result: Any) -> None:
    def strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "seconds"}

    with threadpool_limits(4):
        b = ENGINE.run(switched, _cfg(OPTS), RunContext())
    with threadpool_limits(1):
        c = ENGINE.run(switched, _cfg(OPTS), RunContext())
    assert strip(b.details)["change_points"] == strip(c.details)["change_points"] \
        == switched_result.details["change_points"]
    assert {(e["source"], e["target"], e["t_from"]) for e in b.details["inferred_edges"]} == \
        {(e["source"], e["target"], e["t_from"]) for e in c.details["inferred_edges"]}
    assert strip(ENGINE.run(switched, _cfg(OPTS), RunContext()).details) == strip(switched_result.details)


def test_usde_temporal_windows_mode(switched: LoadedData) -> None:
    res = ENGINE.run(switched, _cfg({**OPTS, "mode": "windows", "window": 10, "step": 5}), RunContext())
    d = res.details
    assert d["mode"] == "windows" and len(d["windows"]) == 7
    assert "windows-not-switches" in {w.code for w in res.warnings}
    assert d["pair_series"] and all(len(v["score"]) == 7 for v in d["pair_series"].values())
    assert all(e["t_from"] < e["t_to"] for e in d["inferred_edges"])
    with pytest.raises(ValueError, match="longer than blocks"):
        ENGINE.run(switched, _cfg({**OPTS, "mode": "windows", "window": 50, "blocks": 40}), RunContext())


def test_usde_temporal_warnings(switched: LoadedData) -> None:
    res = ENGINE.run(switched, _cfg({**OPTS, "max_changes": 1}), RunContext())
    codes = {w.code for w in res.warnings}
    assert "max-changes-reached" in codes and res.details["n_change_points"] == 1
    assert {"inferred-not-observed", "partial-observation"} <= codes


def test_usde_temporal_cancellation(switched: LoadedData) -> None:
    with pytest.raises(Cancelled):
        ENGINE.run(switched, _cfg(OPTS), RunContext(cancelled=lambda: True))
    with pytest.raises(Cancelled):
        ENGINE.run(switched, _cfg(OPTS), RunContext(deadline=0.0))


def test_usde_temporal_refusals(switched: LoadedData, graphs: list[Any]) -> None:
    def reasons(opts: dict[str, Any], task: str = "temporal-network", data: LoadedData = switched) -> str:
        c = ENGINE.check_compatibility(data, _cfg(opts, task))
        assert not c.compatible
        return "; ".join(c.reasons)

    assert "coupling_term" in reasons({"trajectory_column": "run"})
    assert "unknown option" in reasons({**OPTS, "bogus": 1}) and "D17 options" in reasons({**OPTS, "bogus": 1})
    assert "task" in reasons(OPTS, task="network-reconstruction")
    assert "max_nodes" in reasons({**OPTS, "max_nodes": 10})
    assert "max_nodes" in reasons({**OPTS, "max_nodes": 500})
    assert "mode" in reasons({**OPTS, "mode": "drift"})
    assert "blocks" in reasons({**OPTS, "blocks": 2})
    edges = read(b"0,1\n1,2\n", "g.edgelist", ReaderConfig())
    assert "node time series" in reasons(OPTS, data=edges)
    with pytest.raises(ValueError, match="min_rows"):
        ENGINE.run(switched, _cfg({**OPTS, "min_rows": 10**7}), RunContext())
    shifted = switching_table(graphs, [0.5], runs=3, shift=0.4)
    with pytest.raises(ValueError, match="shared"):
        ENGINE.run(shifted, _cfg(OPTS), RunContext())


def test_usde_temporal_d15_unchanged(switched: LoadedData) -> None:
    d15 = NetworkReconstructionEngine()
    cfg = DiscoveryConfiguration(engine_id="D15", dataset=DatasetRef(dataset_id="x"),
                                 objective=DiscoveryObjective(task="network-reconstruction", time_column="t"),
                                 options=OPTS)
    res = d15.run(switched, cfg, RunContext())
    assert all(e["t_from"] is None and e["t_to"] is None for e in res.details["inferred_edges"])
    bad = cfg.model_copy(update={"options": {**OPTS, "blocks": 4}})
    c = d15.check_compatibility(switched, bad)
    assert not c.compatible and "D15 options" in "; ".join(c.reasons)


def test_usde_temporal_catalogue_and_metadata() -> None:
    assert spec("D17").status == "implemented"
    eng = get_engine("D17")
    assert isinstance(eng, tn.TemporalNetworkEngine)
    md = eng.metadata()
    assert md.id == "D17" and "mode" in md.options and "penalty" in md.options and md.limitations


def test_usde_temporal_never_imports_the_synthetic_factory() -> None:
    import usde

    path = Path(usde.__file__).parent / "discovery" / "network" / "temporal.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        else:
            continue
        for mod in mods:
            assert "synthetic" not in mod and "manifest" not in mod and "benchmarks" not in mod, mod


# ------------------------------------------------------------------ synthetic switches


def test_usde_temporal_synthetic_switches() -> None:
    from usde.synthetic.generator import GraphRecipe, GraphSwitch, SyntheticSpec, simulate_clean

    g1 = GraphRecipe(generator="erdos_renyi", n=10, args={"mean_degree": 4.0}, seed=1)
    g2 = GraphRecipe(generator="erdos_renyi", n=10, args={"mean_degree": 4.0}, seed=2)
    spec_sw = SyntheticSpec(system="graph-diffusion", graph=g1, switches=[GraphSwitch(t=0.5, graph=g2)], t_end=1.0,
                            n_samples=101)
    tr, truth, _ = simulate_clean(spec_sw, None, np.random.default_rng(0))
    plain, _, _ = simulate_clean(spec_sw.model_copy(update={"switches": [], "t_end": 0.5, "n_samples": 51}), None,
                                 np.random.default_rng(0))
    assert np.array_equal(tr.series["x"][:51], plain.series["x"])  # same start, same first piece
    assert [(s["t_from"], s["t_to"]) for s in truth["segments"]] == [(0.0, 0.5), (0.5, 1.0)]
    assert truth["segments"][0]["edges"] != truth["segments"][1]["edges"]
    with pytest.raises(ValueError, match="time grid"):
        simulate_clean(spec_sw.model_copy(update={"switches": [GraphSwitch(t=0.503, graph=g2)]}), None,
                       np.random.default_rng(0))
    with pytest.raises(ValueError, match="regular"):
        simulate_clean(spec_sw.model_copy(update={"irregular": True}), None, np.random.default_rng(0))
    with pytest.raises(ValueError, match="network ODEs"):
        simulate_clean(SyntheticSpec(system="logistic", switches=[GraphSwitch(t=0.5, graph=g2)]), None,
                       np.random.default_rng(0))


# ------------------------------------------------------------------ CLI, API, bench helpers


def test_usde_temporal_cli_and_job(tmp_path: Path, switched: LoadedData) -> None:
    from usde.cli import app
    from usde.datasets import DatasetStore
    from usde.experiments import ExperimentStore

    assert switched.frame is not None
    p = tmp_path / "nodes.csv"
    switched.frame.to_csv(p, index=False)
    runner = CliRunner()
    r = runner.invoke(app, ["dataset", "import", str(p), "--id", "nodes", "--time-column", "t",
                            "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["discover", "temporal-network", "nodes", "--coupling-term", "x_j - x_i",
                            "--trajectory-column", "run", "--json", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    body = json.loads(r.output[r.output.index("{"):])
    assert body["result"]["details"]["n_change_points"] == 1
    store = DatasetStore(tmp_path / "datasets")
    exps = ExperimentStore(tmp_path, datasets=store)
    cfg = _cfg(OPTS).model_copy(update={"dataset": DatasetRef(dataset_id="nodes")})
    exp = exps.execute(exps.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    assert exps.result(exp.id).details["change_points"] == body["result"]["details"]["change_points"]


def test_usde_temporal_bench_helpers() -> None:
    rows = [bench.Row("graph-diffusion", kind, nz, s, True, passed=(s != 0 or kind == "control"))
            for kind in ("switch", "control") for nz in bench.NOISE_LEVELS for s in bench.SEEDS]
    rows += [bench.Row("unde-kuramoto", kind, nz, s, True, passed=True)
             for kind in ("switch", "control") for nz in bench.NOISE_LEVELS for s in bench.SEEDS]
    s = bench.summary({"rows": rows})
    assert s["groups"]["graph-diffusion switch noise 0"] == {"passed": 4, "of": 5}
    assert s["gate"] and not s["quick"]
    rows[5].passed = False  # diffusion switch, noise 0.01, seeds 0 and 1: 3 of 5
    rows[6].passed = False
    assert not bench.summary({"rows": rows})["gate"]
    md = bench.to_markdown({"rows": rows})
    assert "Gate: failed" in md and "| graph-diffusion | switch |" in md
    assert bench.SYSTEMS["graph-diffusion"]["runs"] == 20 and bench.LOC_TOL == 0.05


@pytest.mark.slow
@pytest.mark.temporal_gate
def test_usde_temporal_benchmark_gate() -> None:
    """The WP-S8 gate (run with -m temporal_gate): every system and noise level, switch cases and controls,
    at least 4 of 5 seeds."""
    res = bench.run()
    s = bench.summary(res)
    assert s["gate"], bench.to_markdown(res)
