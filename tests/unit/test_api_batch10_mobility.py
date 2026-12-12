"""Exploration and preferential return (PM-250), payment-system gridlock (PM-255)
and the Bornholdt-Rohlf adaptive threshold network (PM-211) through the web
service: catalogue entry, check before the run, explanation, a streamed single
run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    r = client.post("/api/networks", json={"generator": which, "args": {"n": 80, "m": 2}, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network generator, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-250", "none", {"max_steps": 150}),
    ("PM-250", "none", {"params": {"rho": 0.6, "gamma": 0.0, "wait_exponent": 1.5}, "max_time": 500.0}),
    ("PM-255", "barabasi_albert", {"params": {"deposits_per_link": 100}, "max_time": 60.0}),
    ("PM-255", "barabasi_albert", {"params": {"liquidity": 40, "deposits_per_link": 50}, "max_time": 40.0}),
    ("PM-211", "none", {"params": {"nodes": 48, "max_updates": 200}, "max_time": 150.0}),
    ("PM-211", "none", {"params": {"nodes": 32, "connectivity": 3.0}, "max_time": 100.0}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_mobility_package_model_through_the_service(client: TestClient, model: str, network: str,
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
    # payments and the rewiring network have no end of their own
    net = _network(client, "barabasi_albert")
    bad = client.post("/api/experiments/check", json={"model": "PM-255", "network_id": net}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    bad = client.post("/api/experiments/check", json={"model": "PM-211"}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    for body in ({"model": "PM-250", "params": {"rho": 0.0}},
                 {"model": "PM-250", "params": {"wait_exponent": 0.0}},
                 {"model": "PM-250", "network_id": net},
                 {"model": "PM-255", "max_time": 10.0},
                 {"model": "PM-255", "network_id": net, "max_time": 10.0,
                  "params": {"deposits_per_link": 2.5}},
                 {"model": "PM-211", "max_time": 10.0, "params": {"nodes": 10.5}},
                 {"model": "PM-211", "max_time": 10.0, "params": {"nodes": 8, "connectivity": 9}},
                 {"model": "PM-211", "network_id": net, "max_time": 10.0}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_specs_are_complete_and_dispatched() -> None:
    for model, kind in (("PM-250", "exploration-return"), ("PM-255", "payment-queue"),
                        ("PM-211", "activity-rewiring")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason


def test_exploration_return_stops_at_its_move_limit() -> None:
    """A step limit far above the default must end the run at the engine's move
    limit, not ask for memory in proportion to 1.05^steps."""
    from unde import simulate
    from unde.engines.e9_mobility import MOST_MOVES

    r = simulate("PM-250", max_steps=2000, seed=3)
    assert r.stop_reason == "size-limit"
    assert 1_000_000 < r.scalars["moves"] <= MOST_MOVES

