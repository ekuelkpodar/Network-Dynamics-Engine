"""D18 higher-order interaction inference: simulator term, fit, order test, engine, refusals, CLI, API (WP-S9, D-29).

Data are simulated here with USDE's own integrator (:func:`usde.simulation.ode.hyper_network_rhs`,
the higher-order Kuramoto model of Skardal and Arenas) on 10 nodes, so the tests are fast;
the gate (``usde.benchmarks.higher_order``) uses the synthetic-data factory on 15 nodes.

Stated tolerances (fixed before running): on 10 nodes, 12 noise-free runs, an Erdos-Renyi
pairwise graph and 4 triangles, D18 finds every triangle and no other (F1 = 1) and pairwise
edge F1 >= 0.9; on the same data without triangles it reports ``pairwise-suffices`` and no
triangle.
"""

from __future__ import annotations

import ast
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits
from typer.testing import CliRunner

from usde.benchmarks import higher_order as bench
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.network import higher_order as ho
from usde.discovery.network.reconstruction import NetworkReconstructionEngine
from usde.expressions import parse
from usde.ingestion.readers import LoadedData, read
from usde.schemas import (
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    InferredHyperedge,
    ReaderConfig,
)
from usde.simulation.ode import hyper_network_rhs, integrate

ENGINE = ho.HigherOrderInteractionEngine()
N = 10
TRIANGLES = [(0, 1, 2), (2, 5, 7), (3, 4, 8), (1, 6, 9)]
OPTS: dict[str, Any] = {"coupling_term": "sin(theta_j - theta_i)", "triadic_term": "sin(theta_j + theta_k - 2*theta_i)",
                        "node_intercept": True, "trajectory_column": "run"}


def _edges(seed: int = 4) -> list[tuple[int, int]]:
    import unde

    g = unde.graphs.erdos_renyi(N, 3.0, seed=seed)
    rows = np.repeat(np.arange(N), np.diff(g.indptr))
    return sorted({(int(min(a, b)), int(max(a, b))) for a, b in zip(rows, g.indices, strict=True)})


def hyper_table(triangles: list[tuple[int, int, int]], runs: int = 12, t_end: float = 2.0, n_samples: int = 101,
                seed: int = 0) -> LoadedData:
    """Higher-order Kuramoto (K1 = K2 = 1) on the ER graph plus ``triangles``, runs in column ``run``."""
    rng = np.random.default_rng(seed)
    und = _edges()
    edges = np.array([(a, b, 1.0) for a, b in und] + [(b, a, 1.0) for a, b in und])
    triads = np.array([r for a, b, c in triangles for r in ((a, b, c, 1.0), (b, a, c, 1.0), (c, a, b, 1.0))])
    omega = np.random.default_rng(58).normal(0.0, 1.0, N)
    f = hyper_network_rhs({"theta": (parse("omega"), parse("sin(theta_j - theta_i)"),
                                     parse("sin(theta_j + theta_k - 2*theta_i)"))},
                          ["theta"], {"omega": omega}, N, edges, triads.reshape(-1, 4))
    t = np.linspace(0.0, t_end, n_samples)
    frames = []
    for r in range(runs):
        x = integrate(f, rng.uniform(-np.pi, np.pi, N), t, ["theta"], n_nodes=N).series["theta"]
        df = pd.DataFrame(x, columns=[f"theta_{k}" for k in range(N)])
        df.insert(0, "run", r)
        df.insert(0, "t", t)
        frames.append(df)
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
    return read(csv, "nodes.csv", ReaderConfig(time_column="t"))


def _cfg(options: dict[str, Any], task: str = "higher-order-network") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D18", dataset=DatasetRef(dataset_id="any-data"),
                                  objective=DiscoveryObjective(task=task, time_column="t"),  # type: ignore[arg-type]
                                  options=options, seed=3)


def _found(res: Any) -> tuple[set[frozenset[str]], set[frozenset[str]]]:
    d = res.details
    return ({frozenset((e["source"], e["target"])) for e in d["inferred_edges"]},
            {frozenset(h["nodes"]) for h in d["inferred_hyperedges"]})


TRUE_E = {frozenset((str(a), str(b))) for a, b in _edges()}
TRUE_T = {frozenset(str(x) for x in tr) for tr in TRIANGLES}


@pytest.fixture(scope="module")
def tri_data() -> LoadedData:
    return hyper_table(TRIANGLES)


@pytest.fixture(scope="module")
def plain_data() -> LoadedData:
    return hyper_table([])


@pytest.fixture(scope="module")
def tri_result(tri_data: LoadedData) -> Any:
    return ENGINE.run(tri_data, _cfg(OPTS), RunContext())


# ------------------------------------------------------------------ simulator and fit


def test_usde_ho_rhs_matches_loop() -> None:
    rng = np.random.default_rng(1)
    n = 6
    edges = np.array([(0, 1, 0.5), (1, 0, 0.5), (2, 3, 1.0), (4, 2, 2.0)])
    triads = np.array([(0, 2, 3, 1.5), (5, 1, 4, -0.7)])
    p = rng.uniform(0.5, 1.5, n)
    f = hyper_network_rhs({"x": (parse("-a*x"), parse("x_j - x_i"), parse("a_i*x_j*x_k"))}, ["x"], {"a": p}, n,
                          edges, triads)
    x = rng.normal(size=n)
    want = -p * x
    for i, j, w in edges:
        want[int(i)] += w * (x[int(j)] - x[int(i)])
    for i, j, k, w in triads:
        want[int(i)] += w * p[int(i)] * x[int(j)] * x[int(k)]
    assert np.allclose(f(0.0, x), want)
    with pytest.raises(ValueError, match="out of range"):
        hyper_network_rhs({"x": (None, None, parse("x_j*x_k"))}, ["x"], {}, n, edges, np.array([(0, 1, 9, 1.0)]))


def test_usde_ho_fit_recovers_known_support() -> None:
    """Noise-free linear data from hand-made columns: the directed support is recovered exactly."""
    rng = np.random.default_rng(2)
    n, m = 5, 400
    designs = []
    truth_e, truth_h = set(), set()
    for i in range(n):
        others = [j for j in range(n) if j != i]
        triads = list(combinations(others, 2))
        g = rng.normal(size=(m, len(others) + len(triads)))
        coef = np.zeros(g.shape[1])
        coef[0] = 1.0
        truth_e.add((i, others[0]))
        if i % 2 == 0:
            coef[len(others) + 1] = 0.8
            truth_h.add((i, *triads[1]))
        designs.append(ho.NodeDesign(g=g, y=g @ coef, pair_nodes=others, triads=triads))
    fit = ho.fit_model(designs, n, True, False, None, None)
    assert set(fit.edges) == truth_e and set(fit.hyper) == truth_h
    pair = ho.fit_model(designs, n, False, False, None, None)
    assert not pair.hyper and pair.threshold_triple is None
    rows = ho.Rows(traj=np.zeros(m, np.int64), m=m)
    out = ho.infer(designs, rows, n, ho._HOpts(base=None, triadic=parse("x_j*x_k"), triadic_text="", form="integral",  # type: ignore[arg-type]
                                                steps=2, threshold_pair=None, threshold_triple=None,
                                                min_delta_bic=10.0, precision=1e-6, symmetrise=False, max_nodes=30))
    assert out.kept_triads and out.delta_bic > 1e3 and set(out.fit.hyper) == truth_h


# ------------------------------------------------------------------ engine


def test_usde_ho_finds_triangles(tri_result: Any) -> None:
    edges, tris = _found(tri_result)
    d = tri_result.details
    assert tris == TRUE_T
    assert bench.f1(edges, TRUE_E) >= 0.9
    assert d["higher_order_kept"] and d["delta_bic_higher_order"] > 10
    assert d["evidence_status"] == "inferred" and d["method"] == ho.METHOD and d["null_model"] == ho.NULL_MODEL
    assert d["seed"] == 3 and d["assumptions"] and d["options"]["form"] == "derivative"
    h = InferredHyperedge.model_validate(d["inferred_hyperedges"][0])
    assert h.target is None and h.evidence_status == "inferred" and len(h.nodes) == 3 and h.weight is not None
    assert abs(h.weight - 1.0) < 0.2


def test_usde_ho_control_pairwise_suffices(plain_data: LoadedData) -> None:
    res = ENGINE.run(plain_data, _cfg(OPTS), RunContext())
    edges, tris = _found(res)
    assert not tris and not res.details["higher_order_kept"]
    assert "pairwise-suffices" in {w.code for w in res.warnings}
    assert bench.f1(edges, TRUE_E) >= 0.9


def test_usde_ho_directed_and_integral(tri_data: LoadedData) -> None:
    res = ENGINE.run(tri_data, _cfg({**OPTS, "symmetrise": False}), RunContext())
    hs = res.details["inferred_hyperedges"]
    assert hs and all(h["target"] in h["nodes"] for h in hs)
    assert {frozenset(h["nodes"]) for h in hs} == TRUE_T
    assert all(e["directed"] for e in res.details["inferred_edges"])
    res = ENGINE.run(tri_data, _cfg({**OPTS, "form": "integral"}), RunContext())
    assert _found(res)[1] == TRUE_T and res.details["options"]["form"] == "integral"


def test_usde_ho_deterministic_and_thread_independent(tri_data: LoadedData, tri_result: Any) -> None:
    def strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "seconds"}

    with threadpool_limits(4):
        b = ENGINE.run(tri_data, _cfg(OPTS), RunContext())
    with threadpool_limits(1):
        c = ENGINE.run(tri_data, _cfg(OPTS), RunContext())
    assert _found(b) == _found(c) == _found(tri_result)
    assert strip(ENGINE.run(tri_data, _cfg(OPTS), RunContext()).details) == strip(tri_result.details)


def test_usde_ho_warnings(tri_result: Any) -> None:
    codes = {w.code for w in tri_result.warnings}
    assert {"inferred-not-observed", "partial-observation"} <= codes
    assert "inside-triangle" in codes  # triangle (0, 1, 2) shares nodes with pairwise edges of the ER graph
    few = hyper_table(TRIANGLES, runs=3, n_samples=61)
    res = ENGINE.run(few, _cfg(OPTS), RunContext())
    assert "few-samples" in {w.code for w in res.warnings}


def test_usde_ho_cancellation(tri_data: LoadedData) -> None:
    with pytest.raises(Cancelled):
        ENGINE.run(tri_data, _cfg(OPTS), RunContext(cancelled=lambda: True))
    with pytest.raises(Cancelled):
        ENGINE.run(tri_data, _cfg(OPTS), RunContext(deadline=0.0))


def test_usde_ho_refusals(tri_data: LoadedData) -> None:
    def reasons(opts: dict[str, Any], task: str = "higher-order-network", data: LoadedData = tri_data) -> str:
        c = ENGINE.check_compatibility(data, _cfg(opts, task))
        assert not c.compatible
        return "; ".join(c.reasons)

    no_tri = {k: v for k, v in OPTS.items() if k != "triadic_term"}
    assert "triadic_term" in reasons(no_tri)
    assert "coupling_term" in reasons({k: v for k, v in OPTS.items() if k != "coupling_term"})
    assert "<state>_k" in reasons({**OPTS, "triadic_term": "sin(theta_j - theta_i)"})
    assert "unknown names" in reasons({**OPTS, "triadic_term": "sin(theta_j + phi_k)"})
    assert "threshold_pair" in reasons({**OPTS, "threshold": 0.5})
    assert "unknown option" in reasons({**OPTS, "bogus": 1}) and "D18 options" in reasons({**OPTS, "bogus": 1})
    assert "task" in reasons(OPTS, task="network-reconstruction")
    assert "max_nodes" in reasons({**OPTS, "max_nodes": 50})
    assert "even" in reasons({**OPTS, "steps": 3})
    assert "form" in reasons({**OPTS, "form": "spectral"})
    edges = read(b"0,1\n1,2\n", "g.edgelist", ReaderConfig())
    assert "node time series" in reasons(OPTS, data=edges)
    with pytest.raises(ValueError, match="not symmetric in j and k"):
        ENGINE.run(tri_data, _cfg({**OPTS, "triadic_term": "sin(2*theta_j - theta_k - theta_i)"}), RunContext())
    short = hyper_table(TRIANGLES, runs=1, n_samples=41)
    with pytest.raises(ValueError, match="rows per node"):
        ENGINE.run(short, _cfg(OPTS), RunContext())


def test_usde_ho_d15_unchanged(plain_data: LoadedData) -> None:
    d15 = NetworkReconstructionEngine()
    opts = {k: v for k, v in OPTS.items() if k != "triadic_term"}
    cfg = DiscoveryConfiguration(engine_id="D15", dataset=DatasetRef(dataset_id="x"),
                                 objective=DiscoveryObjective(task="network-reconstruction", time_column="t"),
                                 options={**opts, "symmetrise": True})
    res = d15.run(plain_data, cfg, RunContext())
    found = {frozenset((e["source"], e["target"])) for e in res.details["inferred_edges"]}
    assert bench.f1(found, TRUE_E) >= 0.9
    c = d15.check_compatibility(plain_data, cfg.model_copy(update={"options": OPTS}))
    assert not c.compatible and "D15 options" in "; ".join(c.reasons)


def test_usde_ho_catalogue_and_metadata() -> None:
    assert spec("D18").status == "implemented"
    eng = get_engine("D18")
    assert isinstance(eng, ho.HigherOrderInteractionEngine)
    md = eng.metadata()
    assert md.id == "D18" and "triadic_term" in md.options and "min_delta_bic" in md.options and md.limitations
    assert "threshold" not in md.options


def test_usde_ho_never_imports_the_synthetic_factory() -> None:
    import usde

    path = Path(usde.__file__).parent / "discovery" / "network" / "higher_order.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        else:
            continue
        for mod in mods:
            assert "synthetic" not in mod and "manifest" not in mod and "benchmarks" not in mod, mod


# ------------------------------------------------------------------ synthetic higher-order systems


def test_usde_ho_synthetic_triangles() -> None:
    from usde.synthetic.generator import (
        GraphRecipe,
        SyntheticSpec,
        TriangleRecipe,
        draw_triangles,
        simulate_clean,
    )

    g = GraphRecipe(generator="erdos_renyi", n=12, args={"mean_degree": 3.0}, seed=1)
    base = SyntheticSpec(system="simplicial-contagion", graph=g, triangles=TriangleRecipe(n_triangles=5, seed=1),
                         t_end=0.5, n_samples=11)
    tr, truth, _ = simulate_clean(base, None, np.random.default_rng(0))
    assert tr.success and len(truth["triangles"]) == 5
    assert all(a < b < c for a, b, c in truth["triangles"])
    assert truth["triangles"] == draw_triangles(12, TriangleRecipe(n_triangles=5, seed=1))
    simp = base.model_copy(update={"triangles": TriangleRecipe(n_triangles=5, seed=1, simplicial=True)})
    _, truth_s, _ = simulate_clean(simp, None, np.random.default_rng(0))
    es = {tuple(int(v) for v in e) for e in truth_s["edges"]}
    assert all({(a, b), (a, c), (b, c)} <= es for a, b, c in truth_s["triangles"])
    assert {tuple(int(v) for v in e) for e in truth["edges"]} <= es
    none, truth_0, _ = simulate_clean(base.model_copy(update={"triangles": None}), None, np.random.default_rng(0))
    assert truth_0["triangles"] == [] and not np.allclose(none.series["x"], tr.series["x"])
    with pytest.raises(ValueError, match="only supported"):
        simulate_clean(SyntheticSpec(system="graph-diffusion", graph=g, triangles=TriangleRecipe(n_triangles=1)),
                       None, np.random.default_rng(0))
    with pytest.raises(ValueError, match="have only"):
        draw_triangles(4, TriangleRecipe(n_triangles=5))


# ------------------------------------------------------------------ CLI, API, bench helpers


def test_usde_ho_cli_and_job(tmp_path: Path, tri_data: LoadedData, tri_result: Any) -> None:
    from usde.cli import app
    from usde.datasets import DatasetStore
    from usde.experiments import ExperimentStore

    assert tri_data.frame is not None
    p = tmp_path / "nodes.csv"
    tri_data.frame.to_csv(p, index=False)
    runner = CliRunner()
    r = runner.invoke(app, ["dataset", "import", str(p), "--id", "nodes", "--time-column", "t",
                            "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["discover", "higher-order", "nodes", "--coupling-term", OPTS["coupling_term"],
                            "--triadic-term", OPTS["triadic_term"], "--node-intercept", "--trajectory-column", "run",
                            "--json", "--data-dir", str(tmp_path)])
    assert r.exit_code == 0, r.output
    body = json.loads(r.output[r.output.index("{"):])
    assert body["result"]["details"]["n_inferred_hyperedges"] == len(TRIANGLES)
    store = DatasetStore(tmp_path / "datasets")
    exps = ExperimentStore(tmp_path, datasets=store)
    cfg = _cfg(OPTS).model_copy(update={"dataset": DatasetRef(dataset_id="nodes")})
    exp = exps.execute(exps.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    got = exps.result(exp.id).details["inferred_hyperedges"]
    assert [h["nodes"] for h in got] == [h["nodes"] for h in tri_result.details["inferred_hyperedges"]]


def test_usde_ho_bench_helpers() -> None:
    rows = [bench.Row(sysm, kind, nz, s, True, passed=(s != 0 or kind == "control"))
            for sysm in bench.SYSTEMS for kind in ("triangles", "control") for nz in bench.NOISE_LEVELS
            for s in bench.SEEDS]
    s = bench.summary({"rows": rows})
    assert s["groups"]["higher-order-kuramoto triangles noise 0"] == {"passed": 4, "of": 5}
    assert s["gate"] and not s["quick"]
    rows[1].passed = False  # kuramoto triangles noise 0: seeds 0 and 1 fail
    assert not bench.summary({"rows": rows})["gate"]
    md = bench.to_markdown({"rows": rows})
    assert "Gate: failed" in md and "| higher-order-kuramoto | triangles |" in md
    assert bench.f1(set(), set()) == 1.0 and bench.f1({frozenset("ab")}, set()) == 0.0
    assert bench.SYSTEMS["simplicial-contagion"]["runs"] == 120 and bench.F1_MIN == 0.9


@pytest.mark.slow
@pytest.mark.higher_order_gate
def test_usde_ho_benchmark_gate() -> None:
    """The WP-S9 gate (run with -m higher_order_gate): every system and noise level, triangle cases and controls,
    at least 4 of 5 seeds."""
    res = bench.run()
    s = bench.summary(res)
    assert s["gate"], bench.to_markdown(res)
