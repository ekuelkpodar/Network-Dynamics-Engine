"""Core, directed and invasion percolation through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


_NETWORKS: dict[str, tuple[str, dict[str, Any]]] = {
    "er": ("erdos_renyi", {"n": 300, "mean_degree": 3.5}),
    "arrows": ("directed_lattice", {"width": 21, "steps": 20}),
    "grid": ("lattice", {"shape": [6, 5], "periodic": False}),
}
_ENDS = {"sink": [24, 25, 26, 27, 28, 29]}
_START = {"mode": "nodes", "nodes": [0, 1, 2, 3, 4, 5]}

# model, network, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-243", "er", {"params": {}}),
    ("PM-075", "arrows", {"params": {"p": 0.7}, "initial": {"mode": "nodes", "nodes": [10]}}),
    ("PM-075", "arrows", {"params": {"p": 0.75}, "variant": "site",
                          "initial": {"mode": "random", "count": 3}}),
    ("PM-077", "grid", {"params": _ENDS, "initial": _START}),
    ("PM-077", "grid", {"params": {**_ENDS, "trapping": "on", "stop_at": "end"}, "initial": _START}),
    ("PM-077", "grid", {"params": {**_ENDS, "stop_at": "end"}, "variant": "bond", "initial": _START}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _n, _f) in enumerate(CASES)])
def test_percolation_model_through_the_service(client: TestClient, model: str, network: str,
                                               fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    variant = fields.get("variant")
    rule = spec["variants"][variant] if variant else spec["rule"]
    assert rule["time_label"] and rule["states"] and spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, "network_id": _network(client, *_NETWORKS[network]), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == rule["states"] and job["time_label"] == rule["time_label"]
    n_frames = 0
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
            assert msg["type"] == "frame", msg
            n_frames += 1
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert msg["stop_reason"] == "absorbed" and msg["scalars"] and n_frames >= 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_check_refuses_what_the_models_do_not_define(client: TestClient) -> None:
    """Directed percolation needs arrows; invasion percolation and core percolation need a
    network without them; the bond version of invasion percolation has no trapping rule."""
    grid = _network(client, *_NETWORKS["grid"])
    arrows = _network(client, *_NETWORKS["arrows"])

    def errors(body: dict[str, Any]) -> list[str]:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"]
        return list(out["errors"])

    assert "directed networks" in errors({"model": "PM-075", "network_id": grid, "params": {"p": 0.5}})[0]
    assert "undirected" in errors({"model": "PM-243", "network_id": arrows, "params": {}})[0]
    assert "undirected" in errors({"model": "PM-077", "network_id": arrows, "params": {"sink": [3]}})[0]
    assert "site version" in errors({"model": "PM-077", "network_id": grid, "variant": "bond",
                                     "params": {"sink": [3], "trapping": "on"}})[0]
    assert "no default" in errors({"model": "PM-077", "network_id": grid, "params": {}})[0]


def test_directed_lattice_hint_names_the_critical_points(client: TestClient) -> None:
    arrows = _network(client, *_NETWORKS["arrows"])
    out = client.post("/api/experiments/check",
                      json={"model": "PM-075", "network_id": arrows, "params": {"p": 0.6}}).json()
    assert out["ok"] and any("0.6447" in h["text"] and "0.7055" in h["text"] for h in out["hints"])
    er = _network(client, *_NETWORKS["er"])
    core = client.post("/api/experiments/check", json={"model": "PM-243", "network_id": er, "params": {}}).json()
    assert core["ok"] and any("2.718" in h["text"] for h in core["hints"])
