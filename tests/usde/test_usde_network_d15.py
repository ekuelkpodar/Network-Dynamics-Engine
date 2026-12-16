"""D15 network reconstruction: recovery on graph diffusion and Kuramoto, evidence records, refusals, determinism.

Data are simulated here with USDE's own integrator (:mod:`usde.simulation.ode`, the same
equations as the reference system ``graph-diffusion`` and UNDE PM-058 Kuramoto) on seeded
UNDE graphs, so the tests are fast; the benchmark (``usde.benchmarks.network_recovery``)
uses the synthetic-data factory and UNDE's Kuramoto.

Stated tolerances (fixed before running):

* diffusion, Erdős–Rényi n = 20, five noise-free runs: every true directed edge found
  (recall 1) and precision >= 0.9;
* Kuramoto, Erdős–Rényi n = 12, three noise-free runs, per-node intercepts: PR-AUC >= 0.9.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from usde.benchmarks.network_recovery import average_precision, edge_metrics
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.catalogue import get_engine, spec
from usde.discovery.network.reconstruction import NetworkReconstructionEngine, otsu_threshold
from usde.expressions import parse
from usde.ingestion.readers import LoadedData, read
from usde.schemas import (
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    DiscoveryResult,
    InferredEdge,
    ReaderConfig,
)
from usde.simulation.ode import NetworkTerms, integrate, network_rhs

ENGINE = NetworkReconstructionEngine()


def _graph(n: int, seed: int = 1) -> Any:
    import unde

    return unde.graphs.erdos_renyi(n, 4.0, seed=seed)


def _truth(g: Any) -> set[tuple[str, str]]:
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    return {(str(int(j)), str(int(i))) for i, j in zip(rows, g.indices, strict=True)}


def node_table(system: str, g: Any, runs: int, t_end: float, n_samples: int, noise: float = 0.0,
               seed: int = 0) -> tuple[LoadedData, dict[str, Any]]:
    """Node series ``<state>_<node>`` of several runs (column ``run``) as loaded CSV data."""
    rng = np.random.default_rng(seed)
    n = g.n_nodes
    t = np.linspace(0.0, t_end, n_samples)
    omega = rng.normal(0.0, 1.0, n)
    if system == "diffusion":
        state, terms, params = "x", NetworkTerms(None, parse("D*(x_j - x_i)")), {"D": 1.0}
    else:
        state, terms, params = "theta", NetworkTerms(parse("omega"), parse("K*sin(theta_j - theta_i)")), \
            {"omega": omega, "K": 1.0}
    f = network_rhs({state: terms}, [state], params, g)
    frames = []
    for r in range(runs):
        y0 = rng.normal(0.0, 1.0, n) if system == "diffusion" else rng.uniform(-np.pi, np.pi, n)
        x = integrate(f, y0, t, [state], n_nodes=n).series[state]
        x = x + noise * x.std(axis=0) * rng.normal(size=x.shape)
        df = pd.DataFrame(x, columns=[f"{state}_{k}" for k in range(n)])
        df.insert(0, "run", r)
        df.insert(0, "t", t)
        frames.append(df)
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
    return read(csv, "nodes.csv", ReaderConfig(time_column="t")), {"omega": omega}


def _cfg(options: dict[str, Any], task: str = "network-reconstruction") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D15", dataset=DatasetRef(dataset_id="any-data"),
                                  objective=DiscoveryObjective(task=task, time_column="t"),  # type: ignore[arg-type]
                                  options=options)


@pytest.fixture(scope="module")
def diffusion() -> tuple[LoadedData, Any]:
    g = _graph(20)
    data, _ = node_table("diffusion", g, runs=5, t_end=1.0, n_samples=101)
    return data, g


DIFF_OPTS = {"coupling_term": "x_j - x_i", "trajectory_column": "run"}


def _found(res: DiscoveryResult) -> set[tuple[str, str]]:
    return {(e["source"], e["target"]) for e in res.details["inferred_edges"]}


def test_usde_network_d15_diffusion_recovers_every_edge(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    res = ENGINE.run(data, _cfg(DIFF_OPTS), RunContext())
    truth = _truth(g)
    m = edge_metrics(_found(res), truth)
    assert m["recall"] == 1.0
    assert m["precision"] >= 0.9
    rows = res.details["candidate_scores"]
    assert len(rows) == 20 * 19
    ap = average_precision([r[2] for r in rows], [(r[0], r[1]) in truth for r in rows])
    assert ap >= 0.9
    # weights estimate D = 1 on the true edges
    weights = [e["weight"] for e in res.details["inferred_edges"] if (e["source"], e["target"]) in truth]
    assert np.allclose(weights, 1.0, atol=0.05)


def test_usde_network_d15_single_linear_trajectory_is_flagged() -> None:
    """One trajectory of graph diffusion does not identify the links: the engine says so."""
    g = _graph(20)
    data, _ = node_table("diffusion", g, runs=1, t_end=2.0, n_samples=201)
    res = ENGINE.run(data, _cfg({"coupling_term": "x_j - x_i"}), RunContext())
    assert "non-identifiable" in {w.code for w in res.warnings}


def test_usde_network_d15_kuramoto_pr_auc() -> None:
    g = _graph(12, seed=3)
    data, truth_params = node_table("kuramoto", g, runs=3, t_end=5.0, n_samples=101)
    res = ENGINE.run(data, _cfg({"coupling_term": "sin(theta_j - theta_i)", "node_intercept": True,
                                 "trajectory_column": "run"}), RunContext())
    truth = _truth(g)
    rows = res.details["candidate_scores"]
    ap = average_precision([r[2] for r in rows], [(r[0], r[1]) in truth for r in rows])
    assert ap >= 0.9
    # the per-node intercepts estimate the natural frequencies
    est = np.array([res.details["node_intercepts"][str(i)] for i in range(12)])
    assert np.max(np.abs(est - truth_params["omega"])) < 0.05


def test_usde_network_d15_edges_are_inferred_evidence(diffusion: tuple[LoadedData, Any]) -> None:
    data, _ = diffusion
    res = ENGINE.run(data, _cfg(DIFF_OPTS), RunContext())
    d = res.details
    assert d["evidence_status"] == "inferred"
    assert {"inferred_edges", "threshold", "assumptions", "candidate_scores", "method"} <= set(d)
    assert d["threshold"] > 0
    assert any("all nodes" in a for a in d["assumptions"])
    assert any("pairwise" in a for a in d["assumptions"])
    for raw in d["inferred_edges"]:
        e = InferredEdge.model_validate(raw)
        assert e.evidence_status == "inferred"
        assert e.method and e.assumptions and e.score is not None and e.score >= d["threshold"]
    # the scores are sorted, and no candidate equation pretends to be a model
    scores = [e["score"] for e in d["inferred_edges"]]
    assert scores == sorted(scores, reverse=True)
    assert res.candidates == []
    assert "inferred-not-observed" in {w.code for w in res.warnings}
    assert "reads no graph" in d["observed_graph"]
    with pytest.raises(ValueError):
        InferredEdge(source="a", target="b", method="m", evidence_status="observed")  # type: ignore[arg-type]


def test_usde_network_d15_symmetrise_and_threshold(diffusion: tuple[LoadedData, Any]) -> None:
    data, g = diffusion
    res = ENGINE.run(data, _cfg({**DIFF_OPTS, "symmetrise": True}), RunContext())
    assert all(not e["directed"] for e in res.details["inferred_edges"])
    und = {tuple(sorted((int(a), int(b)))) for a, b in _truth(g)}
    found = {tuple(sorted((int(e["source"]), int(e["target"])))) for e in res.details["inferred_edges"]}
    assert und <= found
    strict = ENGINE.run(data, _cfg({**DIFF_OPTS, "threshold": 50.0}), RunContext())
    assert strict.details["inferred_edges"] == []
    assert strict.details["threshold"] == 50.0


def test_usde_network_d15_deterministic(diffusion: tuple[LoadedData, Any]) -> None:
    data, _ = diffusion
    a = ENGINE.run(data, _cfg(DIFF_OPTS), RunContext())
    b = ENGINE.run(data, _cfg(DIFF_OPTS), RunContext())
    assert a.details == b.details


def test_usde_network_d15_cancellation(diffusion: tuple[LoadedData, Any]) -> None:
    data, _ = diffusion
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(DIFF_OPTS), RunContext(cancelled=lambda: True))
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg(DIFF_OPTS), RunContext(deadline=0.0))


def test_usde_network_d15_refusals(diffusion: tuple[LoadedData, Any]) -> None:
    data, _ = diffusion

    def reasons(d: LoadedData, opts: dict[str, Any], task: str = "network-reconstruction") -> str:
        c = ENGINE.check_compatibility(d, _cfg(opts, task))
        assert not c.compatible
        return "; ".join(c.reasons)

    assert "coupling_term" in reasons(data, {"trajectory_column": "run"})
    assert "unknown names" in reasons(data, {**DIFF_OPTS, "coupling_term": "K*(x_j - x_i)"})
    assert "neighbour" in reasons(data, {**DIFF_OPTS, "coupling_term": "x_i"})
    assert "max_nodes" in reasons(data, {**DIFF_OPTS, "max_nodes": 10})
    assert "unknown option" in reasons(data, {**DIFF_OPTS, "bogus": 1})
    assert "task" in reasons(data, DIFF_OPTS, task="dynamics")
    # non-numeric node column
    frame = data.frame
    assert frame is not None
    bad = frame.copy()
    bad["x_3"] = "high"
    csv = bad.to_csv(index=False).encode()
    assert "not numeric" in reasons(read(csv, "bad.csv", ReaderConfig(time_column="t")), DIFF_OPTS)
    # a graph is not node time series
    edges = read(b"0,1\n1,2\n", "g.edgelist", ReaderConfig())
    assert "node time series" in reasons(edges, DIFF_OPTS)
    # repeated times without a trajectory column
    with pytest.raises(ValueError, match="trajectory_column"):
        ENGINE.run(data, _cfg({"coupling_term": "x_j - x_i"}), RunContext())


def test_usde_network_d15_scores_helpers() -> None:
    # hand-made precision-recall example: ranks 1..4 with labels 1, 0, 1, 0
    assert average_precision([0.9, 0.8, 0.7, 0.6], [True, False, True, False]) == pytest.approx(0.5 + 0.5 * 2 / 3)
    # a tie is one step: the top two share a score (precision 1/2 at recall 1/2), then 2/3 at recall 1
    assert average_precision([1.0, 1.0, 0.0], [True, False, True]) == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)
    assert average_precision([0.3, 0.2], [True, True]) == pytest.approx(1.0)
    assert np.isnan(average_precision([0.3, 0.2], [False, False]))
    m = edge_metrics({("a", "b"), ("b", "c")}, {("a", "b"), ("c", "d")})
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.5, 0.5)
    assert otsu_threshold(np.array([0.0, 0.01, 0.02, 0.98, 1.0, 1.01])) == pytest.approx(0.5)


def test_usde_network_d15_catalogue() -> None:
    assert spec("D15").status == "implemented"
    assert isinstance(get_engine("D15"), NetworkReconstructionEngine)


def test_usde_network_d15_through_experiments(tmp_path: Path, diffusion: tuple[LoadedData, Any]) -> None:
    """A stored experiment keeps the inferred edges as data; no dataset is added or changed."""
    from usde.datasets import DatasetStore
    from usde.experiments import ExperimentStore

    data, _ = diffusion
    store = DatasetStore(tmp_path / "datasets")
    assert data.frame is not None
    store.import_bytes(data.frame.to_csv(index=False).encode(), "nodes.csv", dataset_id="nodes-diff",
                       reader=ReaderConfig(time_column="t"))
    before = [(d.id, [v.version for v in d.versions]) for d in store.list()]
    exps = ExperimentStore(tmp_path, datasets=store)
    cfg = _cfg(DIFF_OPTS).model_copy(update={"dataset": DatasetRef(dataset_id="nodes-diff")})
    exp = exps.execute(exps.create(cfg).id)
    assert exp.status == "succeeded", exp.error
    res = exps.result(exp.id)
    assert res.details["evidence_status"] == "inferred"
    assert [(d.id, [v.version for v in d.versions]) for d in store.list()] == before
