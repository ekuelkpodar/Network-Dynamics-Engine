"""The voter-type models (q-voter, noisy voter, zealot voter) through the web
service: catalogue entry, check before the run, explanation, a streamed single
run to its end, and a small ensemble."""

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


def _play(client: TestClient, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    frames = []
    with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                return init, frames, msg
            assert msg["type"] == "frame", msg
            frames.append(msg)


# model, network generator and arguments, request fields, states
CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], list[str]]] = [
    ("PM-105", "lattice", {"shape": [6, 5], "periodic": True},
     {"params": {"q": 2, "epsilon": 0.1}, "initial": {"mode": "random", "count": 15}}, ["-1", "+1"]),
    ("PM-105", "complete", {"n": 40},
     {"params": {"q": 4, "epsilon": 0.2}, "initial": {"mode": "random", "count": 20}, "max_time": 30.0},
     ["-1", "+1"]),
    ("PM-109", "erdos_renyi", {"n": 200, "mean_degree": 6},
     {"params": {"noise_rate": 0.02}, "initial": {"mode": "random", "count": 100}, "max_time": 25.0},
     ["0", "1"]),
    ("PM-174", "lattice", {"shape": [7, 7], "periodic": True},
     {"params": {"zealot_rate": 2.0}, "initial": {"mode": "random", "count": 24}, "max_time": 40.0},
     ["-1", "+1"]),
    ("PM-174", "ring", {"n": 30},
     {"params": {"zealot_rate": 1.0, "zealots": [0, 15], "copy_rate": 2.0},
      "initial": {"mode": "nodes", "nodes": [3, 4, 5]}}, ["-1", "+1"]),
]


@pytest.mark.parametrize(("model", "generator", "args", "fields", "states"), CASES,
                         ids=[f"{m}-{g}" for m, g, _, _, _ in CASES])
def test_voter_type_model_through_the_service(client: TestClient, model: str, generator: str,
                                              args: dict[str, Any], fields: dict[str, Any],
                                              states: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["kind"] == "imitation" and spec["rule"]["time_label"] == "Time"
    assert spec["states"] == states and spec["init_modes"] == ["random", "nodes"]
    assert spec["source"]["implemented_from"] and spec["substrates"] == ["static"]
    assert spec["rule"]["needs_max_time"] == (model == "PM-109")

    body = {"model": model, "seed": 5, "network_id": _network(client, generator, args), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == [*states, "active links"] and job["time_label"] == "Time"
    assert job["states"] == states and job["frame_kind"] == "states"
    init, frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == "states"
    assert frames and done["stop_reason"] in ("absorbed", "time-limit")
    assert done["scalars"]["n_nodes"] == done["scalars"][f"final_{states[0]}"] + done["scalars"][f"final_{states[1]}"]
    if "max_time" in fields and done["stop_reason"] == "time-limit":
        assert done["scalars"]["duration"] == fields["max_time"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_what_the_service_refuses(client: TestClient) -> None:
    net = _network(client, "ring", {"n": 20})
    # the noisy voter has no end state: a time limit is required
    body = {"model": "PM-109", "network_id": net, "params": {"noise_rate": 0.1},
            "initial": {"mode": "random", "count": 10}}
    checked = client.post("/api/experiments/check", json=body).json()
    assert not checked["ok"] and "time limit" in checked["errors"][0]
    # q must be positive; a zealot must be a node of the network
    body = {"model": "PM-105", "network_id": net, "params": {"q": 0, "epsilon": 0.1}}
    checked = client.post("/api/experiments/check", json=body).json()
    assert not checked["ok"] and "greater than 0" in checked["errors"][0]
    body = {"model": "PM-174", "network_id": net, "params": {"zealot_rate": 1.0, "zealots": [25]}}
    assert client.post("/api/runs", json=body).status_code in (400, 422)
