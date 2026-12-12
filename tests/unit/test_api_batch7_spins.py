"""Random-field Ising avalanches and the Hopfield network through the web
service: catalogue entry, check before the run, explanation, a streamed single
run to its end, and a small ensemble.  PM-213 is listed as blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


_WEIGHTED = "\n".join(f"{u} {v} {w}" for u, v, w in
                      [(0, 1, 1.0), (1, 2, -0.5), (2, 3, 0.8), (3, 0, -0.3), (0, 2, 0.6), (1, 3, 0.4)])


def _network(client: TestClient, which: str) -> str:
    if which == "weighted":
        r = client.post("/api/networks/upload", json={"text": _WEIGHTED, "directed": False, "weighted": True})
    else:
        args: dict[str, Any] = {"n": 30} if which == "complete" else {"shape": [8, 8], "periodic": True}
        r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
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


# model, network, request fields, time label, node states
CASES: list[tuple[str, str, dict[str, Any], str, list[str]]] = [
    ("PM-181", "lattice", {}, "Avalanche", ["down", "up"]),
    ("PM-181", "lattice", {"params": {"sweep": "loop", "disorder": 3.5}}, "Avalanche", ["down", "up"]),
    ("PM-181", "lattice", {"params": {"sweep": "path", "turning_fields": [1.0, -1.0, 1.0]}},
     "Avalanche", ["down", "up"]),
    ("PM-120", "complete", {"params": {"start_errors": 5}}, "Time", ["not firing", "firing"]),
    ("PM-120", "complete", {"params": {"memories": 3, "start": "random"}}, "Time", ["not firing", "firing"]),
    ("PM-120", "weighted", {"params": {"memories": 0, "start": "random"}}, "Time", ["not firing", "firing"]),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "states"), CASES,
                         ids=[f"{m}-{n}-{i}" for i, (m, n, _, _, _) in enumerate(CASES)])
def test_local_field_model_through_the_service(client: TestClient, model: str, network: str,
                                               fields: dict[str, Any], label: str, states: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["states"] == states
    assert spec["init_modes"] == [] and spec["source"]["implemented_from"]
    assert all(v["test"] and v["file"] == "tests/verification/test_e1_local_field.py"
               for v in spec["verification"]) and spec["verification"]
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": _network(client, network), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"][:2] == states and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert done["stop_reason"] == "absorbed" and done["scalars"] and done["result_id"]
    if model == "PM-181":
        assert n_frames >= 2 and done["scalars"]["largest_avalanche"] >= 1
    else:
        assert done["scalars"]["stable"] == 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"]
        return " ".join(out["errors"])

    lattice, weighted = _network(client, "lattice"), _network(client, "weighted")
    assert "network" in errors({"model": "PM-181"}) and "network" in errors({"model": "PM-120"})
    assert ">= 0" in errors({"model": "PM-181", "network_id": lattice, "params": {"coupling": -1}})
    assert "stored state" in errors({"model": "PM-120", "network_id": lattice, "params": {"memories": 0}})
    refused = client.post("/api/runs", json={"model": "PM-181", "network_id": weighted})
    assert refused.status_code == 422 and "negative" in refused.text
    refused = client.post("/api/runs", json={"model": "PM-120", "network_id": weighted})
    assert refused.status_code == 422 and "link weights" in refused.text


def test_the_blocked_model_is_listed_with_its_reason(client: TestClient) -> None:
    detail = client.get("/api/models/PM-213")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert "no threshold" in body["blocked_reason"] and "10.F.1" in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": "PM-213", "network_id": _network(client, "lattice")})
    assert started.status_code == 422 and "not implemented" in started.text
