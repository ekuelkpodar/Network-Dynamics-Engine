"""Batch B14 models through the web service: catalogue entry, check before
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
    ("PM-536", "erdos_renyi", {"n": 30, "mean_degree": 4}, {}, "absorbed"),
    ("PM-536", "erdos_renyi", {"n": 30, "mean_degree": 4}, {"variant": "highest_label"},
     "absorbed"),
    ("PM-536", "erdos_renyi", {"n": 30, "mean_degree": 4}, {"variant": "min_cut_only"},
     "absorbed"),
    ("PM-502", "lattice", {"shape": [2, 2, 2, 2], "periodic": False}, {}, "absorbed"),
    ("PM-502", "path", {"n": 6}, {"variant": "search"}, "absorbed"),
    ("PM-404", "erdos_renyi", {"n": 10, "mean_degree": 3}, {"params": {"delta": 0.9}},
     "absorbed"),
    ("PM-404", "erdos_renyi", {"n": 10, "mean_degree": 3},
     {"variant": "fixed_link_probability", "params": {"delta": 0.9, "link_probability": 0.04}}, "absorbed"),
    ("PM-517", "none", {}, {"params": {"points": 4}}, "absorbed"),
    ("PM-517", "none", {}, {"variant": "single"}, "absorbed"),
    ("PM-521", "lattice", {"shape": [4, 4], "periodic": True},
     {"params": {"files": 100, "cache_size": 10, "requests": 20000, "warmup": 2000}}, ""),
    ("PM-521", "path", {"n": 5},
     {"variant": "sources_first",
      "params": {"files": 100, "cache_size": 10, "sources": 1, "requests": 20000,
                 "warmup": 2000}}, ""),
    ("PM-425", "ring", {"n": 30}, {"params": {"periods": 5}}, "absorbed"),
    ("PM-425", "lattice", {"shape": [5, 5], "periodic": True},
     {"variant": "binary_shocks", "params": {"periods": 5, "capacity": 2}}, "absorbed"),
]
# the time axis of each model's engine
TIME: dict[str, str] = {
    "PM-536": "Operations",
    "PM-502": "Pebbling steps",
    "PM-404": "Iterations",
    "PM-517": "Sweep points",
    "PM-521": "Iterations",
    "PM-425": "Periods",
}
# each model's rule kind
KINDS: dict[str, str] = {
    "PM-536": "push-relabel",
    "PM-502": "graph-pebbling",
    "PM-404": "network-bargaining",
    "PM-517": "doom-loop",
    "PM-521": "cache-network",
    "PM-425": "risk-sharing",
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


def test_blocked_b14_sources_are_recorded() -> None:
    from unde.models.catalogue import BLOCKED

    for model in ("PM-325", "PM-519", "PM-573"):
        assert "REGISTRY_ISSUES 39.A" in BLOCKED[model]
