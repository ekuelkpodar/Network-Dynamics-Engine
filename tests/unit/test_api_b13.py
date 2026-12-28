"""Batch B13 models through the web service: catalogue entry, check before
the run, explanation, a streamed single run to its end, and a small
ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str, args: dict[str, Any]) -> str:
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


# model, network generator and args, request fields, stop reason
CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], str]] = [
    ("PM-324", "none", {}, {"params": {"cell": 2.5, "duration": 20, "steps": 5}}, "time-limit"),
    ("PM-324", "none", {}, {"variant": "around_pillar",
                            "params": {"cell": 2.5, "duration": 20, "steps": 5}}, "time-limit"),
    ("PM-324", "none", {}, {"variant": "corridor",
                            "params": {"width": 5, "cell": 1, "duration": 20, "steps": 5}},
     "time-limit"),
    ("PM-324", "none", {}, {"variant": "discomfort",
                            "params": {"cell": 2.5, "duration": 20, "steps": 5}}, "time-limit"),
    ("PM-438", "erdos_renyi", {"n": 12, "mean_degree": 3}, {"params": {"time_steps": 50}},
     "absorbed"),
    ("PM-438", "erdos_renyi", {"n": 12, "mean_degree": 3},
     {"variant": "spread_start", "params": {"time_steps": 50}}, "absorbed"),
    ("PM-370", "none", {}, {"params": {"start_side": 4, "divisions": 3}}, "absorbed"),
    ("PM-370", "none", {}, {"params": {"start_side": 4, "divisions": 3, "tension": -0.85,
                                       "contractility": 0.1}}, "absorbed"),
]
# the time axis of each model's engine
TIME: dict[str, str] = {
    "PM-324": "Seconds",
    "PM-438": "Iterations",
    "PM-370": "Divisions",
}
# each model's rule kind
KINDS: dict[str, str] = {
    "PM-324": "hughes-crowd",
    "PM-438": "graph-mfg",
    "PM-370": "vertex-model",
}


@pytest.mark.parametrize(
    ("model", "gen", "args", "fields", "why"),
    CASES,
    ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)],
)
def test_model_through_the_service(
    client: TestClient, model: str, gen: str, args: dict[str, Any], fields: dict[str, Any], why: str
) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == TIME[model]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert ("none" if gen == "none" else "static") in spec["substrates"]
    assert spec["verification"] and all(
        v["file"].startswith("tests/verification/") for v in spec["verification"]
    )
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if gen != "none":
        body["network_id"] = _network(client, gen, args)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    told = client.post(
        "/api/explain",
        json={k: v for k, v in body.items() if k in ("model", "network_id", "params", "variant")},
    )
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and n_frames > 0
    assert done["stop_reason"] and done["scalars"] and done["result_id"]
    if why:
        assert done["stop_reason"] == why

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_rules_are_dispatched_to_their_engines() -> None:
    for model, kind in KINDS.items():
        spec = unde.models.get(model)
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[spec.engine, kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_blocked_b13_sources_are_recorded() -> None:
    from unde.models.catalogue import BLOCKED

    for model in ("PM-349", "PM-472", "PM-522", "PM-554"):
        assert "REGISTRY_ISSUES 38.A" in BLOCKED[model]
