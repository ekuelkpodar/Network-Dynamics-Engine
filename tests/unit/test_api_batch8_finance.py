"""The finance models of batch 8 through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end with its
results, and a small ensemble.  Also unit tests of their parameter checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.substrates.static import StaticGraph


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _uploaded(client: TestClient, edges: list[tuple[int, int, float]]) -> str:
    text = "\n".join(f"{u} {v} {w}" for u, v, w in edges)
    r = client.post("/api/networks/upload", json={"text": text, "directed": True, "weighted": True})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _play(client: TestClient, run_id: str) -> tuple[dict[str, Any], int, dict[str, Any]]:
    n = 0
    with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                return init, n, msg
            assert msg["type"] == "frame", msg
            n += 1


#: shares held: 0 is held 40% by 1, 1 is held 50% by 2, 2 is held 30% by 0, 3 is held 20% by 0
_SHARES = [(0, 1, 0.4), (1, 2, 0.5), (2, 0, 0.3), (3, 0, 0.2)]
#: three banks owing each other on a ring, each owing deposits to node 3
_DEBTS = [(0, 1, 30.0), (1, 2, 30.0), (2, 0, 30.0), (0, 3, 61.0), (1, 3, 61.0), (2, 3, 61.0)]
#: banks 0-2 holding assets 3-5
_HELD = [(0, 3, 50.0), (0, 4, 50.0), (1, 4, 80.0), (1, 5, 20.0), (2, 3, 10.0), (2, 5, 90.0)]

# model, network edges, request fields, a scalar the finished run must report
CASES: list[tuple[str, list[tuple[int, int, float]], dict[str, Any], str]] = [
    ("PM-091", _SHARES, {"params": {}, "initial": {"mode": "nodes", "nodes": [0]}}, "n_failed"),
    ("PM-091", _SHARES, {"params": {"holdings": "edge-weights", "threshold": 0.9,
                                    "failure_cost_rule": "share-of-threshold", "failure_cost": 0.5},
                         "initial": {"mode": "random", "count": 1}}, "failure_costs"),
    ("PM-135", _DEBTS, {"params": {"illiquid_assets": [60, 60, 60, 0], "liquid_assets": [5, 5, 5, 0],
                                   "price_impact": 0.0005}}, "price"),
    ("PM-137", _HELD, {"params": {"leverage": [9, 19, 4, 0, 0, 0], "price_impact": 0.0001},
                       "initial": {"mode": "nodes", "nodes": [3]}}, "n_steps"),
]


@pytest.mark.parametrize(("model", "edges", "fields", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_finance_model_through_the_service(client: TestClient, model: str,
                                           edges: list[tuple[int, int, float]],
                                           fields: dict[str, Any], scalar: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert all(p["default_origin"] == "none" or p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": _uploaded(client, edges), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames >= 1 and done["stop_reason"] and scalar in done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_run_equals_library_run(client: TestClient) -> None:
    """The streamed run of the one-round model ends after one iteration with
    the same node values as ``simulate``."""
    body = {"model": "PM-137", "network_id": _uploaded(client, _HELD), "seed": 1,
            "params": {"leverage": [9, 19, 4, 0, 0, 0], "price_impact": 0.0001},
            "initial": {"mode": "nodes", "nodes": [3]}}
    job = client.post("/api/runs", json=body).json()
    _init, n_frames, done = _play(client, job["id"])
    assert n_frames == 1 and done["scalars"]["n_steps"] == 1 and done["stop_reason"] == "step-limit"
    u, v, w = (np.array(x) for x in zip(*_HELD, strict=True))
    g = StaticGraph.from_edges(6, u.astype(int), v.astype(int), w.astype(float), directed=True)
    r = simulate("PM-137", g, leverage=[9, 19, 4, 0, 0, 0], price_impact=0.0001, initial=[3])
    assert r.scalars["n_steps"] == 1
    m = unde.analytic.fire_sale_measures(g, [9, 19, 4, 0, 0, 0], 0.0001, [0, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(r.node["final_value"][:3], m["fire_sale_return"][:3], rtol=1e-12)
    np.testing.assert_allclose(r.node["final_value"][3:], m["price_change"][3:], rtol=1e-12)


def test_checks_refuse_what_the_models_do_not_define(client: TestClient) -> None:
    def errors(model: str, edges: list[tuple[int, int, float]], params: dict[str, Any]) -> list[str]:
        out = client.post("/api/experiments/check",
                          json={"model": model, "network_id": _uploaded(client, edges), "params": params})
        return list(out.json()["errors"])

    # a node that both holds and is held is not a bank-asset network
    assert errors("PM-137", [(0, 1, 5.0), (1, 2, 5.0)], {"leverage": 5, "price_impact": 0.001})
    assert errors("PM-091", _SHARES, {"integration": 1.0})
    assert errors("PM-135", _DEBTS, {"illiquid_assets": 1, "liquid_assets": 1, "price_impact": 0.1,
                                     "capital_ratio": 0.0})
    assert not errors("PM-135", _DEBTS, {"illiquid_assets": 1, "liquid_assets": 1, "price_impact": 0.1})


def test_library_refuses_bad_networks() -> None:
    def graph(edges: list[tuple[int, int, float]], n: int, directed: bool = True) -> StaticGraph:
        u, v, w = (np.array(x) for x in zip(*edges, strict=True))
        return StaticGraph.from_edges(n, u.astype(int), v.astype(int), w.astype(float), directed=directed)

    with pytest.raises(ValueError, match="less than 1"):
        simulate("PM-091", graph([(0, 1, 0.6), (0, 2, 0.5)], 3), holdings="edge-weights")
    with pytest.raises(ValueError, match="either holds or is held"):
        simulate("PM-137", graph([(0, 1, 5.0), (1, 2, 5.0)], 3), leverage=5.0, price_impact=0.001)
    with pytest.raises(ValueError, match="directed"):
        simulate("PM-137", graph([(0, 1, 5.0)], 2, directed=False), leverage=5.0, price_impact=0.001)
    with pytest.raises(ValueError, match="one number per node"):
        simulate("PM-135", graph(_DEBTS, 4), illiquid_assets=[1.0, 2.0], liquid_assets=0.0, price_impact=0.1)


def test_specs_are_complete() -> None:
    for model in ("PM-091", "PM-135", "PM-137"):
        spec = models.get(model)
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert not spec.source.substitute
        for p in spec.params:
            assert p.default_origin in ("source", "none")
    assert all(m not in models.BLOCKED for m in ("PM-091", "PM-135", "PM-137"))
