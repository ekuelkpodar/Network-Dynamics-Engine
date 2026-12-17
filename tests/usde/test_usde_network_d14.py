"""D14 network dynamics discovery: term recovery, graph handling, candidate model, refusals, determinism.

Stated tolerances (fixed before running):

* graph diffusion (Erdős–Rényi n = 20, one noise-free run): the recommendation has no
  node term and exactly the coupling term ``x_j - x_i`` with coefficient within 2 % of D = 1;
* Kuramoto (Erdős–Rényi n = 20, one noise-free run, per-node constants): exactly the
  coupling term ``sin(theta_j - theta_i)`` with K within 2 % of 1, per-node constants
  within 0.02 of the natural frequencies.
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import usde
from usde.candidates import CandidateModel
from usde.datasets import DatasetStore
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.network.common import graph_from_edges, graph_from_loaded
from usde.discovery.network.dynamics import NetworkDynamicsEngine
from usde.discovery.network.nd2 import ENV_VAR, ND2Adapter, ND2Unavailable
from usde.expressions import parse
from usde.ingestion.readers import LoadedData, read
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective, ReaderConfig
from usde.simulation.candidate import simulate_candidate
from usde.simulation.ode import NetworkTerms, integrate, network_rhs

ENGINE = NetworkDynamicsEngine()


def _graph(n: int, seed: int = 1) -> Any:
    import unde

    return unde.graphs.erdos_renyi(n, 4.0, seed=seed)


def _edges(g: Any) -> list[list[int]]:
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    return [[int(a), int(b)] for a, b in zip(rows, g.indices, strict=True) if a < b]


def _series(system: str, g: Any, t_end: float = 10.0, n_samples: int = 201, seed: int = 0
            ) -> tuple[pd.DataFrame, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = g.n_nodes
    t = np.linspace(0.0, t_end, n_samples)
    omega = rng.normal(0.0, 1.0, n)
    if system == "diffusion":
        state, terms, params = "x", NetworkTerms(None, parse("D*(x_j - x_i)")), {"D": 1.0}
        y0 = rng.normal(0.0, 1.0, n)
    else:
        state, terms, params = "theta", NetworkTerms(parse("omega"), parse("K*sin(theta_j - theta_i)")), \
            {"omega": omega, "K": 1.0}
        y0 = rng.uniform(-np.pi, np.pi, n)
    x = integrate(network_rhs({state: terms}, [state], params, g), y0, t, [state], n_nodes=n).series[state]
    df = pd.DataFrame(x, columns=[f"{state}_{k}" for k in range(n)])
    df.insert(0, "t", t)
    return df, {"omega": omega}


def _load(df: pd.DataFrame) -> LoadedData:
    return read(df.to_csv(index=False).encode(), "nodes.csv", ReaderConfig(time_column="t"))


def _cfg(options: dict[str, Any], task: str = "network-dynamics", backends: list[str] | None = None
         ) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D14", dataset=DatasetRef(dataset_id="any-data"),
                                  objective=DiscoveryObjective(task=task, time_column="t"),  # type: ignore[arg-type]
                                  options=options, backends=backends or [])


@pytest.fixture(scope="module")
def diffusion() -> tuple[LoadedData, Any]:
    g = _graph(20)
    df, _ = _series("diffusion", g)
    return _load(df), g


def test_usde_network_d14_diffusion_recovers_coupling(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    res = ENGINE.run(data, _cfg({"edges": _edges(g)}), RunContext())
    terms = res.details["recommended_terms"]["x"]
    assert terms["node"] == {}
    assert set(terms["coupling"]) == {"x_j - x_i"}
    assert terms["coupling"]["x_j - x_i"] == pytest.approx(1.0, rel=0.02)
    cm = CandidateModel.model_validate(res.details["candidate_model"])
    assert cm.kind == "network-ode" and cm.evidence_status == "candidate"
    assert set(cm.coupling_terms) == {"x"} and cm.node_terms == {}
    # the candidate simulates on the same graph (in the series' node order) and reproduces the data
    graph, _, _ = graph_from_edges(_edges(g), [str(k) for k in range(20)], directed=False)
    assert data.frame is not None
    obs = data.frame[[f"x_{k}" for k in range(20)]].to_numpy()
    tr = simulate_candidate(cm, data.frame["t"].to_numpy(), y0={"x": obs[0]}, graph=graph)
    assert np.sqrt(np.mean((tr.series["x"] - obs) ** 2)) / obs.std() < 0.01
    assert res.details["test"]["error"] < 0.01


def test_usde_network_d14_kuramoto_recovers_sine_coupling() -> None:
    g = _graph(20)
    df, truth = _series("kuramoto", g)
    res = ENGINE.run(_load(df), _cfg({"edges": _edges(g), "node_intercepts": "per-node"}), RunContext())
    terms = res.details["recommended_terms"]["theta"]
    assert terms["node"] == {}
    assert set(terms["coupling"]) == {"sin(theta_j - theta_i)"}
    assert terms["coupling"]["sin(theta_j - theta_i)"] == pytest.approx(1.0, rel=0.02)
    const = res.details["per_node_constants"]["theta"]
    assert max(abs(const[str(k)] - truth["omega"][k]) for k in range(20)) < 0.02
    cm = CandidateModel.model_validate(res.details["candidate_model"])
    per_node = [p for p in cm.parameters if isinstance(p.value, list)]
    assert len(per_node) == 1 and len(per_node[0].value or []) == 20  # type: ignore[arg-type]


def test_usde_network_d14_graph_dataset_and_untouched(tmp_path: Path) -> None:
    """The graph comes from a stored graph dataset (labels matched as text); the dataset is not modified."""
    g = _graph(15, seed=4)
    df, _ = _series("diffusion", g, t_end=3.0, n_samples=151)
    store = DatasetStore(tmp_path / "datasets")
    # an edge list whose node order differs from the series' order, without one node
    edges = _edges(g)[::-1]
    lines = "".join(f"{a},{b}\n" for a, b in edges)
    store.import_bytes(lines.encode(), "net.edgelist", dataset_id="net-graph")
    blobs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "datasets").rglob("*")
             if p.is_file()}
    loaded = store.load("net-graph")
    assert loaded.node_labels != sorted(loaded.node_labels, key=int)  # the graph's own order differs
    graph, warns, _ = graph_from_loaded(loaded, [str(k) for k in range(15)])
    assert warns == []
    a = np.zeros((15, 15))
    a[graph.rows, graph.indices] = 1
    expected = np.zeros((15, 15))
    for i, j in edges:
        expected[i, j] = expected[j, i] = 1
    assert np.array_equal(a, expected)
    engine = NetworkDynamicsEngine(datasets=store)
    res = engine.run(_load(df), _cfg({"graph_dataset": "net-graph"}), RunContext())
    assert set(res.details["recommended_terms"]["x"]["coupling"]) == {"x_j - x_i"}
    assert res.details["graph"]["dataset_id"] == "net-graph"
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "datasets").rglob("*")
             if p.is_file()}
    assert after == blobs


def test_usde_network_d14_settled_validation_is_flagged() -> None:
    """A network that has reached consensus before the validation block cannot rank candidates: say so."""
    g = _graph(15, seed=4)
    df, _ = _series("diffusion", g, t_end=10.0, n_samples=151)
    res = ENGINE.run(_load(df), _cfg({"edges": _edges(g)}), RunContext())
    assert "uninformative-validation" in {w.code for w in res.warnings}


def test_usde_network_d14_partial_observation_warning(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    extra = [*_edges(g), [0, 99], [5, 98]]  # graph nodes without a time series
    res = ENGINE.run(data, _cfg({"edges": extra}), RunContext())
    msgs = [w for w in res.warnings if w.code == "partial-observation"]
    assert msgs and msgs[0].severity == "serious"


def test_usde_network_d14_through_experiments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """option graph_dataset resolves against the USDE data root, as experiments do."""
    from usde.experiments import ExperimentStore

    monkeypatch.setenv("USDE_DATA_DIR", str(tmp_path))
    g = _graph(12, seed=2)
    df, _ = _series("diffusion", g, t_end=3.0, n_samples=121)
    store = DatasetStore()
    store.import_bytes(df.to_csv(index=False).encode(), "nodes.csv", dataset_id="nodes-12",
                       reader=ReaderConfig(time_column="t"))
    store.import_bytes("".join(f"{a} {b}\n" for a, b in _edges(g)).encode(), "g.edgelist", dataset_id="nodes-12-graph")
    exps = ExperimentStore()
    cfg = _cfg({"graph_dataset": "nodes-12-graph"}).model_copy(update={"dataset": DatasetRef(dataset_id="nodes-12")})
    exp = exps.execute(exps.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    res = exps.result(exp.id)
    assert res.engine_id == "D14" and res.recommended_id is not None


def test_usde_network_d14_refusals(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion

    def reasons(d: LoadedData, opts: dict[str, Any], task: str = "network-dynamics",
                backends: list[str] | None = None) -> str:
        c = ENGINE.check_compatibility(d, _cfg(opts, task, backends))
        assert not c.compatible
        return "; ".join(c.reasons)

    assert "needs the known graph" in reasons(data, {})
    assert "either" in reasons(data, {"edges": _edges(g), "graph_dataset": "x-graph"})
    assert "max_nodes" in reasons(data, {"edges": _edges(g), "max_nodes": 5})
    assert "neighbour" in reasons(data, {"edges": _edges(g), "coupling_terms": ["x_i**2"]})
    assert "task" in reasons(data, {"edges": _edges(g)}, task="symbolic-regression")
    assert "unknown option" in reasons(data, {"edges": _edges(g), "colour": "red"})
    assert "nd2 is unavailable" in reasons(data, {"edges": _edges(g)}, backends=["nd2"])
    frame = data.frame
    assert frame is not None
    bad = frame.copy()
    bad["x_2"] = "high"
    assert "not numeric" in reasons(_load(bad), {"edges": _edges(g)})
    network = read(b"0,1\n1,2\n", "g.edgelist", ReaderConfig())
    assert "graph_dataset" in reasons(network, {"edges": [[0, 1]]})
    with pytest.raises(ValueError, match="edge"):
        ENGINE.run(data, _cfg({"edges": [[0]]}), RunContext())


def test_usde_network_d14_deterministic_and_cancellable(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    opts = {"edges": _edges(g)}
    a = ENGINE.run(data, _cfg(opts), RunContext())
    b = ENGINE.run(data, _cfg(opts), RunContext())
    assert a.details["recommended_terms"] == b.details["recommended_terms"]
    assert a.details["all_systems"] == b.details["all_systems"]
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(opts), RunContext(cancelled=lambda: True))
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(opts), RunContext(deadline=0.0))


def test_usde_network_d14_nd2_backend_reported_unavailable(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    res = ENGINE.run(data, _cfg({"edges": _edges(g)}, backends=["builtin-stlsq", "nd2"]), RunContext())
    runs = {r.backend: r for r in res.backends}
    assert runs["nd2"].status == "unavailable" and runs["builtin-stlsq"].status == "ok"


def test_usde_network_nd2_adapter_never_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    ok, why = ND2Adapter().available()
    assert not ok and ENV_VAR in why and "approve" in why
    missing = tmp_path / "nd2.ckpt"
    monkeypatch.setenv(ENV_VAR, str(missing))
    ok, why = ND2Adapter().available()
    assert not ok and "does not exist" in why
    assert ND2Adapter().status().status == "unavailable"
    ok, why = ND2Adapter(tmp_path / "other.ckpt").available()
    assert not ok and "other.ckpt" in why
    with pytest.raises(ND2Unavailable):
        ND2Adapter().load()
    with pytest.raises(ND2Unavailable):
        ND2Adapter().infer(np.arange(3.0), np.zeros((3, 1, 2)), ["x"], ["0", "1"])
    with pytest.raises(ValueError):
        ND2Adapter().infer(np.arange(3.0), np.zeros((3, 2)), ["x"], ["0", "1"])
    # a checkpoint that exists is still not run: there is no integrated implementation
    missing.write_bytes(b"not a model")
    ok, why = ND2Adapter().available()
    assert not ok and "interface only" in why
    assert not list(tmp_path.glob("*.part"))  # nothing was fetched
    # the adapter module has no network client
    src = (Path(usde.__file__).parent / "discovery" / "network" / "nd2.py").read_text()
    for name in ("urllib", "requests", "httpx", "socket", "huggingface"):
        assert f"import {name}" not in src and f"from {name}" not in src


def test_usde_network_engines_never_import_the_factory() -> None:
    base = Path(usde.__file__).parent / "discovery" / "network"
    files = sorted(base.glob("*.py"))
    assert len(files) >= 5
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert "synthetic" not in (node.module or ""), path
            elif isinstance(node, ast.Import):
                assert not any("synthetic" in a.name or a.name.startswith("pysr") for a in node.names), path
    code = ("import sys, usde.discovery.network as m; m.NetworkDynamicsEngine().metadata(); "
            "m.NetworkReconstructionEngine().metadata(); "
            "print([k for k in sys.modules if k.startswith(('usde.synthetic', 'pysr', 'sklearn', 'sympy'))])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_usde_network_d14_catalogue() -> None:
    assert spec("D14").status == "implemented"
    assert isinstance(get_engine("D14"), NetworkDynamicsEngine)
    assert any("nd2" in b for b in spec("D14").backends)
