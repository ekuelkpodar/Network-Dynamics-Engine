"""The minority game, CODA and the kinetic exchange opinion model through the
web service: catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    r = client.post("/api/networks", json={"generator": "lattice", "args": {"shape": [8, 8], "periodic": True},
                                           "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _play(client: TestClient, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                return init, frames, msg
            assert msg["type"] == "frame", msg
            frames.append(msg)


# model, network, request fields, stop reason of the single run
CASES: list[tuple[str, str, dict[str, Any], str]] = [
    ("PM-116", "none", {"params": {"M": 3}, "initial": {"mode": "random", "count": 101}, "max_steps": 30},
     "step-limit"),
    ("PM-173", "lattice", {"max_steps": 20}, "step-limit"),
    ("PM-173", "lattice", {"params": {"alpha": 0.6, "interaction": "sznajd"}, "max_steps": 20}, "step-limit"),
    ("PM-176", "none", {"params": {"p": 0.1}, "initial": {"mode": "random", "count": 200}, "max_steps": 25},
     "step-limit"),
    ("PM-176", "none", {"params": {"p": 0.4, "interaction": "continuous", "start": "all +1"},
                        "initial": {"mode": "random", "count": 100}, "max_steps": 25}, "step-limit"),
    ("PM-176", "none", {"params": {"p": 0.0, "start": "all +1"}, "initial": {"mode": "random", "count": 50}},
     "absorbed"),
]


@pytest.mark.parametrize(("model", "network", "fields", "ends"), CASES,
                         ids=[f"{m}-{n}-{'-'.join(str(v) for v in f.get('params', {}).values()) or 'defaults'}"
                              for m, n, f, _ in CASES])
def test_agent_model_through_the_service(client: TestClient, model: str, network: str,
                                         fields: dict[str, Any], ends: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Step" and spec["source"]["implemented_from"]
    assert all(v["test"] and v["file"] == "tests/verification/test_batch7_agents.py"
               for v in spec["verification"]) and spec["verification"]
    assert spec["substrates"] == (["static"] if model == "PM-173" else ["none"])

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Step"
    init, frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == ends and done["scalars"]
    if ends == "step-limit":
        assert frames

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

    lattice = _network(client, "lattice")
    players = {"mode": "random", "count": 11}
    # the minority game and the kinetic exchange model have no network; CODA needs one
    assert "no network" in errors({"model": "PM-116", "network_id": lattice, "params": {"M": 2}})
    assert "no network" in errors({"model": "PM-176", "network_id": lattice, "params": {"p": 0.2}})
    assert "network" in errors({"model": "PM-173"})
    assert "no default" in errors({"model": "PM-116", "initial": players})
    assert "whole number" in errors({"model": "PM-116", "initial": players, "params": {"M": 2.5}})
    assert "<= 16" in errors({"model": "PM-116", "initial": players, "params": {"M": 20}})
    assert "differ from 0.5" in errors({"model": "PM-173", "network_id": lattice, "params": {"alpha": 0.5}})
    assert "no default" in errors({"model": "PM-176", "initial": players})
    assert "at most 1" in errors({"model": "PM-176", "initial": players, "params": {"p": 0.8, "q": 0.5}})
    assert "discrete" in errors({"model": "PM-176", "initial": players,
                                 "params": {"p": 0.2, "q": 0.1, "interaction": "continuous"}})
    even = client.post("/api/runs", json={"model": "PM-116", "params": {"M": 2},
                                          "initial": {"mode": "random", "count": 10}})
    assert even.status_code == 422 and "odd" in even.text
