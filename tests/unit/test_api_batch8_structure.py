"""The three structural models of batch 8 (PM-193, PM-277, PM-162) through the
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
    args = ({"n": 300, "mean_degree": 3} if which == "erdos_renyi" else {"n": 60, "mean_degree": 3})
    r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network generator, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-193", "none", {"params": {"agents": 500, "orders": 50}, "max_time": 12.0}),
    ("PM-277", "erdos_renyi", {"params": {"occupation": 0.8, "length_factor": 1.5, "origins": 20}}),
    ("PM-162", "directed_random", {"params": {}}),
    ("PM-162", "directed_random", {"params": {"order": "random"}}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_structure_model_through_the_service(client: TestClient, model: str, network: str,
                                             fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    # the food web needs arrows
    net = _network(client, "erdos_renyi")
    bad = client.post("/api/experiments/check", json={"model": "PM-162", "network_id": net}).json()
    assert not bad["ok"] and "directed" in bad["errors"][0]
    # herding has no end of its own and cannot have more traders active than there are
    bad = client.post("/api/experiments/check", json={"model": "PM-193"}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    bad = client.post("/api/experiments/check", json={
        "model": "PM-193", "max_time": 5.0, "params": {"agents": 100, "orders": 500}}).json()
    assert not bad["ok"]
