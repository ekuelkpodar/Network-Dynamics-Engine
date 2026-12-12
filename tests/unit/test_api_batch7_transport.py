"""The exclusion process (PM-040), the zero-range process (PM-039) and the
loss network (PM-282) through the web service: catalogue entry, check before
the run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _generated(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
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


_CYCLE = "\n".join(f"{i} {(i + 1) % 12}" for i in range(12))


def _network_for(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    if which == "ring":
        return _generated(client, "ring", {"n": 30})
    if which == "ba":
        return _generated(client, "barabasi_albert", {"n": 60, "m": 2})
    if which == "path":
        return _generated(client, "path", {"n": 6})
    assert which == "cycle"
    r = client.post("/api/networks/upload", json={"text": _CYCLE, "directed": True, "weighted": False})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-040", "none", {"params": {}, "max_time": 200.0}),
    ("PM-040", "none", {"params": {"sites": 40, "alpha": 0.3, "beta": 0.7, "warmup": 20.0}, "max_time": 100.0}),
    ("PM-040", "none", {"params": {"boundary": "ring", "sites": 20, "particles": 8}, "max_time": 100.0}),
    ("PM-039", "ring", {"params": {}, "max_time": 200.0}),
    ("PM-039", "ba", {"params": {"density": 1.0, "b": 3.0}, "max_time": 100.0}),
    ("PM-039", "cycle", {"params": {"density": 2.0, "b": 1.0}, "max_time": 100.0}),
    ("PM-282", "path", {"params": {"circuits": [4], "arrival_rate": [1.0]}, "max_time": 100.0}),
    ("PM-282", "path", {"params": {"circuits": [2, 3, 4, 3, 2], "arrival_rate": [0.8], "routes": "listed",
                                   "route_nodes": [0, 1, 2, -1, 2, 3, 4, 5, -1, 1, 2]}, "max_time": 100.0}),
    ("PM-282", "ba", {"params": {"circuits": [5], "arrival_rate": [0.05]}, "max_time": 50.0}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{n}-{i}" for i, (m, n, _) in enumerate(CASES)])
def test_transport_model_through_the_service(client: TestClient, model: str, network: str,
                                             fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["source"]["implemented_from"]
    assert spec["rule"]["needs_max_time"] and spec["init_modes"] == [] and spec["states"] == []

    body = {"model": model, "seed": 5, **fields}
    net = _network_for(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert any(h["level"] == "info" for h in checked["hints"]), checked  # a closed-form statement

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert len(job["series_labels"]) >= 3 and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 10 and done["stop_reason"] == "time-limit" and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_checks_refuse_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    ring = _network_for(client, "ring")
    assert "time limit" in errors({"model": "PM-040"})
    assert "no network" in errors({"model": "PM-040", "network_id": ring, "max_time": 10.0})
    assert "network" in errors({"model": "PM-039", "max_time": 10.0})
    assert "between 1 and" in errors({"model": "PM-040", "max_time": 10.0,
                                      "params": {"boundary": "ring", "particles": 99}})
    assert "no default" in errors({"model": "PM-282", "network_id": ring, "max_time": 10.0})
    assert "whole numbers" in errors({"model": "PM-282", "network_id": ring, "max_time": 10.0,
                                      "params": {"circuits": [1.5], "arrival_rate": [1.0]}})
