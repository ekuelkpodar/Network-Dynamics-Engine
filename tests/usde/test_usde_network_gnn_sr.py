"""D14 backend gnn-sr (WP-S6 part C): graph network, then symbolic regression of its dominant message.

Stated tolerance (fixed before running): on noise-free graph diffusion (n = 15, known
graph) the proposed coupling term behaves like x_j - x_i (correlation >= 0.99 in absolute
value on sampled states) and D14 recommends it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from usde.benchmarks import task4
from usde.discovery.base import RunContext
from usde.discovery.network import gnn_sr
from usde.discovery.network.dynamics import NetworkDynamicsEngine
from usde.expressions import evaluate, parse, to_infix
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

ENGINE = NetworkDynamicsEngine()


def _cfg(edges: list[list[str]], backends: list[str], extra: dict[str, Any] | None = None) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D14", dataset=DatasetRef(dataset_id="any"),
                                  objective=DiscoveryObjective(task="network-dynamics"), backends=backends, seed=0,
                                  options={"trajectory_column": "run", "edges": edges, **(extra or {})})


@pytest.fixture(scope="module")
def diffusion() -> tuple[Any, list[list[str]]]:
    data, truth = task4.simulate("graph-diffusion", 0)
    return data, [list(e) for e in sorted(truth)]


def test_usde_gnn_sr_shape() -> None:
    for text, want in [("0.02 + 0.03*d - 0.004*d**2 + 1", "0.03*d - 0.004*d**2"), ("-(0.5*sin(d))", "sin(d)"),
                       ("3*(x - y)/2 + 7", "x - y"), ("x", "x")]:
        assert to_infix(gnn_sr.shape(parse(text))) == want


def test_usde_gnn_sr_recovers_diffusion_coupling(diffusion: tuple[Any, list[list[str]]]) -> None:
    pytest.importorskip("torch")
    data, edges = diffusion
    res = ENGINE.run(data, _cfg(edges, ["gnn-sr"]), RunContext())
    g = res.details["gnn_sr"]
    assert g["status"] == "ok" and g["proposal"] is not None and g["sparse"]
    rng = np.random.default_rng(0)
    xi, xj = rng.normal(size=500), rng.normal(size=500)
    val = evaluate(parse(g["proposal"]), {"x_i": xi, "x_j": xj})
    assert abs(np.corrcoef(val, xj - xi)[0, 1]) >= 0.99
    assert g["proposal_selected"] and list(res.details["recommended_terms"]["x"]["coupling"]) == [g["proposal"]]
    assert any(b.backend == "gnn-sr" and b.status == "ok" for b in res.backends)
    assert {"method", "settings", "message_variance_share", "sr_candidates"} <= set(g)
    # with the standard library beside it the proposal is compared, not forced
    both = ENGINE.run(data, _cfg(edges, ["builtin-stlsq", "gnn-sr"]), RunContext())
    assert both.details["gnn_sr"]["proposal"] == g["proposal"]
    assert "x_j - x_i" in both.details["library"]["coupling"]


def test_usde_gnn_sr_is_deterministic_and_restores_torch_state(diffusion: tuple[Any, list[list[str]]]) -> None:
    torch = pytest.importorskip("torch")
    import unde
    from usde.discovery.network.common import NodeGraph

    data, _ = diffusion
    g = unde.graphs.erdos_renyi(15, 4.0, seed=1)
    graph = NodeGraph(g.n_nodes, np.asarray(g.indptr, np.int64), np.asarray(g.indices, np.int64), None)
    x = data.frame[[f"x_{k}" for k in range(15)]].to_numpy()[:100]
    xdot = np.gradient(x, axis=0) / 0.01
    before = (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled())
    a = gnn_sr.propose(x, xdot, graph, "x", per_node=False, seed=3, steps=200)
    torch.set_num_threads(4)
    b = gnn_sr.propose(x, xdot, graph, "x", per_node=False, seed=3, steps=200)
    torch.set_num_threads(before[0])
    assert a.message_variance_share == b.message_variance_share and a.proposal == b.proposal
    assert a.train_loss == b.train_loss
    assert (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()) == before


def test_usde_gnn_sr_unavailable_without_torch(monkeypatch: pytest.MonkeyPatch,
                                               diffusion: tuple[Any, list[list[str]]]) -> None:
    import builtins

    real = builtins.__import__

    def no_torch(name: str, *a: object, **k: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch'")
        return real(name, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", no_torch)
    ok, why = gnn_sr.available()
    assert not ok and "optional extra 'gnn'" in why
    data, edges = diffusion
    comp = ENGINE.check_compatibility(data, _cfg(edges, ["gnn-sr"]))
    assert not comp.compatible and any("gnn-sr is unavailable" in r for r in comp.reasons)
    res = ENGINE.run(data, _cfg(edges, ["builtin-stlsq", "gnn-sr"]), RunContext())
    assert res.details["gnn_sr"]["status"] == "unavailable"
    assert any(b.backend == "gnn-sr" and b.status == "unavailable" for b in res.backends)
    assert "gnn-sr (unavailable" in " ".join(ENGINE.metadata().backends)


def test_usde_gnn_sr_refuses_several_states() -> None:
    from usde.ingestion.readers import read
    from usde.schemas import ReaderConfig

    two = read(b"t,x_0,x_1,x_2,y_0,y_1,y_2\n" + b"".join(f"{i},{i},1,2,3,4,{i}\n".encode() for i in range(40)),
               "two.csv", ReaderConfig(time_column="t"))
    cfg = DiscoveryConfiguration(engine_id="D14", dataset=DatasetRef(dataset_id="any"),
                                 objective=DiscoveryObjective(task="network-dynamics"), backends=["gnn-sr"],
                                 options={"edges": [["0", "1"], ["1", "2"]]})
    comp = ENGINE.check_compatibility(two, cfg)
    assert not comp.compatible and any("one state only" in r for r in comp.reasons)
