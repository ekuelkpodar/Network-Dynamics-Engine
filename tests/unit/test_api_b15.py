"""Batch B15 models through the web service: catalogue entry, check before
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
    ("PM-565", "none", {}, {"params": {"states": 500, "restarts": 2000}}, "absorbed"),
    ("PM-508", "ring", {"n": 100}, {"params": {"density": 0.2}, "max_time": 5000}, "absorbed"),
    ("PM-508", "path", {"n": 50}, {"variant": "open_segment", "max_time": 5000}, "absorbed"),
    ("PM-398", "none", {}, {"params": {"displacements": 300}}, "absorbed"),
    ("PM-462", "none", {}, {"params": {"searchers": 500, "half_length": 20}}, "absorbed"),
    ("PM-356", "none", {}, {"params": {"population": 1000}, "max_time": 50}, ""),
    ("PM-356", "none", {}, {"variant": "ode", "max_time": 50}, ""),
    ("PM-442", "none", {}, {"max_time": 50}, ""),
    ("PM-442", "none", {}, {"variant": "discrete", "params": {"samples": 20}, "max_time": 5000},
     "absorbed"),
    ("PM-373", "none", {}, {}, "absorbed"),
    ("PM-373", "none", {}, {"variant": "fibonacci", "params": {"depth": 12}}, "absorbed"),
    ("PM-482", "none", {}, {"params": {"vehicles": 2000}}, "absorbed"),
    ("PM-482", "none", {}, {"params": {"east": 4, "west": 4, "horizon": 500}}, "time-limit"),
    ("PM-382", "none", {}, {}, "absorbed"),
    ("PM-382", "none", {}, {"variant": "figure_6", "params": {"items": 50}}, "absorbed"),
    ("PM-326", "none", {}, {"params": {"horizon": 120}}, "absorbed"),
    ("PM-559", "none", {}, {"params": {"problems": 2000}}, "absorbed"),
    ("PM-559", "none", {}, {"variant": "given_knowledge", "params": {"problems": 500}},
     "absorbed"),
    ("PM-441", "none", {}, {"params": {"horizon": 20000, "warmup": 1000, "report": 1000}},
     "absorbed"),
    ("PM-441", "none", {}, {"variant": "no_blocking",
                            "params": {"horizon": 20000, "warmup": 1000, "report": 1000}},
     "absorbed"),
    ("PM-520", "none", {}, {"params": {"slots": 600, "warmup": 100, "report": 100}},
     "absorbed"),
    ("PM-520", "none", {}, {"variant": "forgetting",
                            "params": {"slots": 600, "warmup": 100, "move_at": 300,
                                       "max_hops": 30}},
     "absorbed"),
    ("PM-507", "none", {}, {"params": {"horizon": 40}}, "absorbed"),
    ("PM-507", "none", {}, {"variant": "heavy_tailed", "params": {"horizon": 30}}, "absorbed"),
    ("PM-566", "none", {}, {"params": {"horizon": 200}}, "absorbed"),
    ("PM-566", "none", {}, {"variant": "asymmetric_chain",
                            "params": {"sites": 4, "horizon": 300}}, "absorbed"),
]
TIME: dict[str, str] = {"PM-565": "Restarts", "PM-508": "Time", "PM-398": "Displacements",
                        "PM-462": "Phases", "PM-356": "Time",
                        "PM-442": "Generations", "PM-373": "Steps",
                        "PM-482": "Vehicles reached", "PM-382": "Items",
                        "PM-326": "Seconds", "PM-559": "Problems",
                        "PM-441": "Days", "PM-520": "Slots",
                        "PM-507": "Steps", "PM-566": "Time"}
KINDS: dict[str, str] = {"PM-565": "sample-space-reducing", "PM-508": "activated-random-walk",
                         "PM-398": "container-mobility", "PM-462": "intermittent-search",
                         "PM-356": "fashion-preference", "PM-442": "model-collapse",
                         "PM-373": "work-stealing",
                         "PM-482": "vehicular-message",
                         "PM-382": "bucket-brigade",
                         "PM-326": "retry-storm",
                         "PM-559": "knowledge-hierarchy",
                         "PM-441": "blocking-network",
                         "PM-520": "deflection-routing",
                         "PM-507": "frog", "PM-566": "inclusion"}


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
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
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
