"""PM-012, PM-013 and PM-122 through the web service: catalogue entry, check
before the run, explanation, a streamed single run to its end, and a small
ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "erdos_renyi",
                                           "args": {"n": 200, "mean_degree": 6}, "seed": 3})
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


# model, request fields, states, a scalar the finished run must report
CASES: list[tuple[str, dict[str, Any], list[str], str]] = [
    ("PM-012", {"params": {"T_red": 0.5, "T_blue": 0.7, "alpha": 0.5},
                "initial": {"mode": "random", "count": 2}},
     ["susceptible", "red", "recovered from red", "blue", "recovered from blue"], "fraction_red"),
    ("PM-012", {"params": {"T_red": 0.5, "T_blue": 0.7, "alpha": 1.0, "tie": "blue"},
                "initial": {"mode": "nodes", "nodes": [0, 1]}},
     ["susceptible", "red", "recovered from red", "blue", "recovered from blue"], "total_blue"),
    ("PM-013", {"params": {"beta": 0.3, "cooperativity": 4.0}, "initial": {"mode": "random", "count": 6}},
     ["S", "A", "B", "AB", "a", "b", "aB", "Ab", "ab"], "final_ab"),
    ("PM-122", {"params": {"sigma": 1.2, "r": 0.01}, "initial": {"mode": "random", "count": 5},
                "max_steps": 80},
     ["resting", "excited", "refractory"], "mean_activity"),
    ("PM-122", {"params": {"sigma": 0.6, "n_states": 3, "link_probabilities": "equal"},
                "initial": {"mode": "random", "count": 20}},
     ["resting", "excited", "refractory"], "total_excited"),
]


@pytest.mark.parametrize(("model", "fields", "states", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, network: str, model: str, fields: dict[str, Any],
                                   states: list[str], scalar: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["source"]["implemented_from"]
    assert spec["states"] == states
    assert spec["init_modes"] == ["random", "nodes"]
    assert all(p["default"] is None or p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": network, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["states"] == states and job["series_labels"] and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert n_frames >= 1
    assert done["stop_reason"] in ("absorbed", "step-limit") and scalar in done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_bad_parameters_are_refused_before_the_run(client: TestClient, network: str) -> None:
    for model, params in (("PM-012", {"T_red": 0.5, "T_blue": 0.7}),  # no time step given
                          ("PM-012", {"T_red": 1.5, "T_blue": 0.7, "alpha": 0.5}),
                          ("PM-122", {"sigma": 4.0}),  # 2 sigma / K above 1 on a network of mean degree 6
                          ("PM-013", {"beta": 0.3})):  # no cooperativity given
        body = {"model": model, "network_id": network, "params": params}
        checked = client.post("/api/experiments/check", json=body).json()
        started = client.post("/api/runs", json=body)
        assert not checked["ok"] or started.status_code == 422, (model, params, checked)
        assert started.status_code == 422, (model, params)
