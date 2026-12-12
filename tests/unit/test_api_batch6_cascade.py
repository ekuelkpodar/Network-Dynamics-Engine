"""The fibre bundle (PM-079), the efficiency cascade (PM-125) and default
contagion between banks (PM-090) through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end, and a
small ensemble."""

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


_OWES = "\n".join(f"{u} {v}" for u, v in [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 6), (6, 0), (6, 1)])


def _network_for(client: TestClient, which: str) -> str:
    if which == "er":
        return _generated(client, "erdos_renyi", {"n": 200, "mean_degree": 6})
    if which == "ba":
        return _generated(client, "barabasi_albert", {"n": 120, "m": 2})
    if which == "banks":
        return _generated(client, "directed_random", {"n": 300, "mean_degree": 3.0})
    assert which == "owes"
    r = client.post("/api/networks/upload", json={"text": _OWES, "directed": True, "weighted": False})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-079", "er", {"params": {}}),
    ("PM-079", "er", {"params": {"stress": 0.15, "sharing": "local"}}),
    ("PM-079", "ba", {"params": {"stress": 0.4, "thresholds": "weibull", "weibull_index": 10.0}}),
    ("PM-125", "ba", {"params": {"alpha": 1.05, "removal": "load-based"}}),
    ("PM-125", "er", {"params": {"alpha": 1.2, "endpoints": "counted"},
                      "initial": {"mode": "nodes", "nodes": [7]}}),
    ("PM-090", "banks", {"params": {}}),
    ("PM-090", "banks", {"params": {"capital_buffer": 0.05, "loss_equal_to_buffer": "default"},
                         "initial": {"mode": "random", "count": 3}}),
    ("PM-090", "owes", {"params": {"loss_equal_to_buffer": "default"},
                        "initial": {"mode": "nodes", "nodes": [0]}}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{n}-{i}" for i, (m, n, _) in enumerate(CASES)])
def test_cascade_model_through_the_service(client: TestClient, model: str, network: str,
                                           fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["verification"]

    body = {"model": model, "seed": 5, "network_id": _network_for(client, network), **fields}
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
    init, _n_frames, done = _play(client, job["id"])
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


def test_known_outcomes_through_the_service(client: TestClient) -> None:
    """The service returns what the model defines on a case worked by hand:
    bank 5 has five debtors, one defaults, and the loss equals its buffer."""
    net = _network_for(client, "owes")
    sizes = {}
    for tie in ("survive", "default"):
        body = {"model": "PM-090", "seed": 1, "network_id": net, "params": {"loss_equal_to_buffer": tie},
                "initial": {"mode": "nodes", "nodes": [0]}}
        job = client.post("/api/runs", json=body).json()
        _init, _n, done = _play(client, job["id"])
        sizes[tie] = done["scalars"]["cascade_size"]
    # survive: only bank 0.  default: 0 -> 5 -> 6 -> 1 (bank 1's only debtor is 6)
    assert sizes == {"survive": 1, "default": 4}


def test_a_tolerance_below_one_is_refused(client: TestClient) -> None:
    body = {"model": "PM-125", "seed": 1, "network_id": _network_for(client, "ba"), "params": {"alpha": 0.9}}
    checked = client.post("/api/experiments/check", json=body).json()
    assert not checked["ok"]
