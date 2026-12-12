"""Every Phase 5 model through the web service: catalogue entry, check before
the run, a streamed single run to its end, and a small ensemble."""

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


def _uploaded(client: TestClient, text: str, *, directed: bool, weighted: bool) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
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


_DEBTS = "\n".join(f"{u} {v} {w}" for u, v, w in
                   [(0, 1, 4), (1, 2, 3), (2, 0, 2), (2, 3, 2), (3, 4, 1), (4, 0, 1), (1, 4, 1)])
_VALUES = "\n".join(f"{i} {3 + j} {1 + (i * 3 + j * 5) % 7}" for i in range(3) for j in range(3))


def _network_for(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    if which == "er":
        return _generated(client, "erdos_renyi", {"n": 200, "mean_degree": 6})
    if which == "lattice":
        return _generated(client, "lattice", {"shape": [6, 5], "periodic": False})
    if which == "groups":
        return _generated(client, "equal_groups", {"n": 300, "size": 3})
    if which == "activity":
        return _generated(client, "activity_driven", {"n": 150, "m": 5, "gamma": 2.1, "epsilon": 0.05})
    if which == "debts":
        return _uploaded(client, _DEBTS, directed=True, weighted=True)
    if which == "assignment":
        return _generated(client, "assignment_problem", {"n": 8, "max_value": 20})
    assert which == "values"
    return _uploaded(client, _VALUES, directed=False, weighted=True)


# model, network, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-112", "activity", {"params": {"K": 3.0, "alpha": 3.0, "beta": 1.0}, "max_time": 1.0}),
    ("PM-107", "groups", {"initial": {"mode": "random", "count": 200}}),
    ("PM-064", "none", {"params": {"eta": 1.0, "L": 5.0}, "initial": {"mode": "random", "count": 100},
                        "max_steps": 60}),
    ("PM-049", "none", {"params": {"epsilon": 0.2}, "initial": {"mode": "random", "count": 100}}),
    ("PM-094", "none", {"params": {}, "max_time": 20.0}),
    ("PM-094", "er", {"params": {"alpha_cross": 0.1}, "max_time": 5.0}),
    ("PM-058", "er", {"params": {"coupling": 0.5}, "max_time": 5.0}),
    ("PM-283", "none", {"params": {"servers": 30, "arrival_rate": 0.8, "choices": 2}, "max_time": 40.0}),
    ("PM-214", "none", {"params": {"list_length": 5, "p": 0.9}, "max_time": 700}),
    ("PM-086", "lattice", {"params": {"piles": 3}}),
    ("PM-149", "lattice", {"params": {"injections": [1.0] + [0.0] * 28 + [-1.0]}}),
    ("PM-188", "lattice", {"params": {"p": 0.9, "positive": [0, 1, 2, 3, 4, 5],
                                      "negative": [24, 25, 26, 27, 28, 29]}}),
    ("PM-296", "values", {"params": {"epsilon": 0.2}}),
    ("PM-296", "assignment", {"params": {"epsilon": 0.1}}),
    ("PM-088", "debts", {"params": {"external_assets": 0.5}}),
    ("PM-134", "debts", {"params": {"external_assets": 0.5, "alpha": 0.5, "beta": 0.8}}),
    ("PM-089", "debts", {"params": {"equity": 5.0}, "initial": {"mode": "nodes", "nodes": [0]}}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{n}" for m, n, _ in CASES])
def test_phase5_model_through_the_service(client: TestClient, model: str, network: str,
                                          fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, **fields}
    net = _network_for(client, network)
    if net is not None:
        body["network_id"] = net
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


def test_whole_number_node_names_are_kept_on_upload() -> None:
    from unde.api.networks import parse_edgelist

    g, names = parse_edgelist("0 3\n0 2\n1 3", directed=False, weighted=False)
    assert names == ["0", "1", "2", "3"]
    adj = g.to_scipy().toarray()
    assert adj[0].nonzero()[0].tolist() == [2, 3] and adj[1].nonzero()[0].tolist() == [3]
    # names that are not exactly 0..N-1 are numbered in order of first appearance
    g, names = parse_edgelist("5 3\n5 2", directed=False, weighted=False)
    assert names == ["5", "3", "2"] and g.to_scipy().toarray()[0].nonzero()[0].tolist() == [1, 2]
