"""The zero-intelligence order book (PM-223) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble.  Also the two models of the package that are blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e9_orderbook import EVENTS_PER_STEP


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


# model, request fields
CASES: list[tuple[str, dict[str, Any]]] = [
    ("PM-223", {"max_time": 200.0}),
    ("PM-223", {"params": {"market_rate": 4.0, "limit_density": 3.0, "cancel_rate": 0.5,
                           "order_size": 2.0, "tick": 0.05, "levels": 2000}, "max_time": 40.0}),
    ("PM-223", {"params": {"cancel_rate": 0.01}, "max_time": 5000.0, "max_steps": 40}),
]


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(CASES)])
def test_queues_package_model_through_the_service(client: TestClient, model: str,
                                                  fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["rule"]["needs_max_time"]

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any("time limit" in step for step in told.json()["steps"])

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
    assert done["stop_reason"] in ("time-limit", "step-limit") and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_model_does_not_allow(client: TestClient) -> None:
    bad = client.post("/api/experiments/check", json={"model": "PM-223"}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    r = client.post("/api/networks", json={"generator": "barabasi_albert", "args": {"n": 50, "m": 2},
                                           "seed": 3})
    net = r.json()["id"]
    for body in ({"model": "PM-223", "max_time": 10.0, "network_id": net},
                 {"model": "PM-223", "max_time": 10.0, "params": {"cancel_rate": 0.0}},
                 {"model": "PM-223", "max_time": 10.0, "params": {"market_rate": 0.0}},
                 {"model": "PM-223", "max_time": 10.0, "params": {"levels": 100.5}},
                 # too few orders in the window, and a window narrower than 20 spreads
                 {"model": "PM-223", "max_time": 10.0, "params": {"levels": 400}},
                 {"model": "PM-223", "max_time": 10.0, "params": {"cancel_rate": 2.0}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_spec_is_complete_and_dispatched() -> None:
    spec = models.get("PM-223")
    assert spec.rule.kind == "order-book" and spec.substrates == ("none",)
    assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, "order-book")]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    for p in spec.params:
        assert p.default_origin == "chosen" and p.default_reason


def test_blocked_models_say_why() -> None:
    for model, word in (("PM-155", "could not be read"), ("PM-208", "open")):
        assert word in models.BLOCKED[model]
        with pytest.raises(KeyError, match="not implemented"):
            models.get(model)


def test_a_step_is_a_fixed_number_of_events() -> None:
    """The work of one step is bounded: a run without a time limit ends at the
    step limit after that many blocks of events."""
    r = simulate("PM-223", max_steps=7, seed=3)
    assert r.stop_reason == "step-limit"
    assert r.scalars["events"] == 7 * EVENTS_PER_STEP
    assert len(r.t) == 8 and r.scalars["time"] == r.t[-1] > 0.0
