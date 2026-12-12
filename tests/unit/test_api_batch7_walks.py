"""The walk models of batch 7 (communicability, maximal entropy random walk,
Lévy random walk) through the web service: catalogue entry, check before the
run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "barabasi_albert",
                                           "args": {"n": 120, "m": 2}, "seed": 3})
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


_ONE = {"mode": "nodes", "nodes": [4]}
# model, request fields, expected time label, whether a time limit is required
CASES: list[tuple[str, dict[str, Any], str]] = [
    ("PM-169", {"params": {}, "initial": _ONE}, "Time"),
    ("PM-169", {"params": {"beta": 0.5}, "initial": {"mode": "random", "count": 3}}, "Time"),
    ("PM-166", {"params": {}, "initial": _ONE, "max_steps": 400}, "Step"),
    ("PM-166", {"params": {}, "initial": _ONE, "variant": "distribution"}, "Iteration"),
    ("PM-030", {"params": {"alpha": 2.0}, "initial": _ONE, "max_steps": 400}, "Step"),
    ("PM-030", {"params": {"alpha": 1.0}, "initial": _ONE, "variant": "distribution"}, "Iteration"),
]


@pytest.mark.parametrize(("model", "fields", "label"), CASES,
                         ids=[f"{m}-{f.get('variant', 'main')}-{i}" for i, (m, f, _) in enumerate(CASES)])
def test_walk_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                        label: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["source"]["read"] == "full" and not spec["source"]["substitute"]
    # none of these needs a time limit: communicability ends at its own horizon
    assert spec["rule"]["needs_max_time"] is False

    body = {"model": model, "seed": 5, "network_id": _network(client), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] and done["scalars"]
    if model == "PM-169":
        assert done["stop_reason"] == "time-limit" and done["scalars"]["duration"] == 1.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_walk_models_report_what_they_cannot_run(client: TestClient) -> None:
    """A missing exponent and a disconnected network are reported by the check,
    not by a failed run."""
    net = _network(client)
    missing = client.post("/api/experiments/check", json={
        "model": "PM-030", "network_id": net, "params": {}, "initial": _ONE}).json()
    assert not missing["ok"] and any("alpha" in e for e in missing["errors"])

    r = client.post("/api/networks/upload", json={"text": "0 1\n2 3\n3 4", "directed": False,
                                                  "weighted": False})
    assert r.status_code == 200, r.text
    pieces = str(r.json()["id"])
    for model, params in (("PM-166", {}), ("PM-030", {"alpha": 1.0})):
        out = client.post("/api/experiments/check", json={
            "model": model, "network_id": pieces, "params": params,
            "initial": {"mode": "nodes", "nodes": [0]}}).json()
        assert not out["ok"] and any("connected" in e for e in out["errors"]), out
