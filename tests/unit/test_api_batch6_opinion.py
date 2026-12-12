"""Deffuant-Weisbuch, the naming game and Sznajd through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble."""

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
    args: dict[str, Any] = ({"n": 30} if which == "path" else {"shape": [8, 8], "periodic": False})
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


# model, network, request fields, time label, stop reason of the single run
CASES: list[tuple[str, str, dict[str, Any], str, str]] = [
    ("PM-048", "none", {"params": {"epsilon": 0.5}, "initial": {"mode": "random", "count": 100}},
     "Step", "absorbed"),
    ("PM-048", "lattice", {"params": {"epsilon": 0.3, "mu": 0.3}, "max_steps": 40}, "Step", "step-limit"),
    ("PM-111", "none", {"initial": {"mode": "random", "count": 60}}, "Step", "absorbed"),
    ("PM-106", "path", {"initial": {"mode": "random", "count": 15}}, "Monte Carlo step", "absorbed"),
    ("PM-106", "path", {"initial": {"mode": "nodes", "nodes": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]},
                        "variant": "agreement-only"}, "Monte Carlo step", "absorbed"),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "ends"), CASES,
                         ids=[f"{m}-{n}-{f.get('variant', 'main')}" for m, n, f, _, _ in CASES])
def test_opinion_model_through_the_service(client: TestClient, model: str, network: str,
                                           fields: dict[str, Any], label: str, ends: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["source"]["implemented_from"]
    assert all(v["test"] and v["file"] == "tests/verification/test_batch6_opinion.py"
               for v in spec["verification"]) and spec["verification"]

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
    assert job["series_labels"] and job["time_label"] == label
    init, _n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert init["kind"] == ("states" if model == "PM-106" else "series")
    assert done["stop_reason"] == ends and done["scalars"]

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
    # Sznajd needs a chain; the naming game has no network; the Deffuant parameters are bounded
    assert "chain" not in errors({"model": "PM-106"}) and "network" in errors({"model": "PM-106"})
    assert "no network" in errors({"model": "PM-111", "network_id": lattice})
    assert "no default" in errors({"model": "PM-048"})
    assert "<= 0.5" in errors({"model": "PM-048", "params": {"epsilon": 0.2, "mu": 0.7}})
    assert "positive" in errors({"model": "PM-048", "params": {"epsilon": 0.0}})
    refused = client.post("/api/runs", json={"model": "PM-106", "network_id": lattice,
                                            "initial": {"mode": "random", "count": 5}})
    assert refused.status_code == 422 and "chain" in refused.text
