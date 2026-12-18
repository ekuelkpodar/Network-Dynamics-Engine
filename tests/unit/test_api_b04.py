"""Batch B04 models through the web service: catalogue entry, check before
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
    ("PM-499", "erdos_renyi", {"n": 60, "mean_degree": 3}, {}, "absorbed"),
    ("PM-499", "barabasi_albert", {"n": 60, "m": 2}, {"variant": "center-first"}, "absorbed"),
    ("PM-563", "erdos_renyi", {"n": 60, "mean_degree": 2}, {}, "absorbed"),
    ("PM-563", "erdos_renyi", {"n": 60, "mean_degree": 2}, {"variant": "pollock"}, "absorbed"),
    ("PM-430", "erdos_renyi", {"n": 60, "mean_degree": 3}, {}, "absorbed"),
    ("PM-430", "erdos_renyi", {"n": 60, "mean_degree": 3}, {"variant": "less-than-ac1"}, "absorbed"),
    ("PM-562", "erdos_renyi", {"n": 40, "mean_degree": 2}, {}, "absorbed"),
    ("PM-562", "erdos_renyi", {"n": 40, "mean_degree": 2}, {"variant": "take-grant"}, "absorbed"),
    ("PM-419", "erdos_renyi", {"n": 60, "mean_degree": 4}, {}, "absorbed"),
    ("PM-419", "barabasi_albert", {"n": 60, "m": 2}, {"variant": "top-two"}, "absorbed"),
    ("PM-480", "none", {}, {"max_steps": 300}, "step-limit"),
    ("PM-480", "none", {}, {"variant": "stop-loss", "max_steps": 300}, "step-limit"),
    ("PM-518", "none", {}, {}, "absorbed"),
    ("PM-518", "none", {}, {"variant": "immediate"}, "absorbed"),
    ("PM-523", "none", {}, {}, "absorbed"),
    ("PM-523", "none", {}, {"variant": "square-2n"}, "absorbed"),
]
# the time axis of each model's engine
TIME: dict[str, str] = {"PM-499": "Round", "PM-563": "Iteration", "PM-430": "Pass", "PM-562": "Round", "PM-419": "Round", "PM-480": "Minute", "PM-518": "Time", "PM-523": "Tile"}
# each model's rule kind
KINDS: dict[str, str] = {"PM-499": "graph-burning", "PM-563": "argumentation", "PM-430": "arc-consistency",
                         "PM-562": "take-grant",
                         "PM-419": "sequential-default",
                         "PM-480": "stop-loss-cascade",
                         "PM-518": "bubble-riding",
                         "PM-523": "tile-assembly"}


@pytest.mark.parametrize(("model", "gen", "args", "fields", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, gen: str, args: dict[str, Any],
                                   fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == TIME[model]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if gen == "none" else ["static"])
    assert spec["verification"] and all(v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if gen != "none":
        body["network_id"] = _network(client, gen, args)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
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
        assert engine_for("E2", spec.rule) is RULE_ENGINES["E2", kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
