"""Non-Markovian contagion (PM-010), the traffic-driven epidemic (PM-101) and
multi-strain cross-immunity (PM-266) through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end, and a
small ensemble."""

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
    ("PM-010", "barabasi_albert", {"params": {"beta": 0.3}, "max_time": 40.0,
                                   "initial": {"mode": "random", "count": 8}}),
    ("PM-010", "barabasi_albert", {"params": {"beta": 0.5, "alpha": 1.5, "delta": 2.0}, "max_time": 30.0}),
    ("PM-101", "barabasi_albert", {"params": {"flow": 1.0, "beta": 0.4}, "max_time": 60.0,
                                   "initial": {"mode": "random", "count": 20}}),
    ("PM-101", "barabasi_albert", {"params": {"flow": 0.5, "beta": 0.9, "mu": 0.5}, "max_time": 40.0,
                                   "initial": {"mode": "random", "count": 10}}),
    ("PM-266", "none", {"max_time": 3.0}),
    ("PM-266", "none", {"params": {"strains": 30, "d": 0.0, "m": 1.0}, "max_time": 1.0}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_epidemic2_model_through_the_service(client: TestClient, model: str, network: str,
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
    net = _network(client, "barabasi_albert")
    # the two network models have no end of their own
    for model, params in (("PM-010", {"beta": 0.3}), ("PM-101", {})):
        bad = client.post("/api/experiments/check",
                          json={"model": model, "network_id": net, "params": params}).json()
        assert not bad["ok"] and "time limit" in bad["errors"][0]
    for body in (
        {"model": "PM-010", "network_id": net, "max_time": 10.0},  # the infection rate has no default
        {"model": "PM-010", "network_id": net, "max_time": 10.0, "params": {"beta": 0.3, "alpha": 0.0}},
        {"model": "PM-010", "max_time": 10.0, "params": {"beta": 0.3}},  # needs a network
        {"model": "PM-101", "network_id": net, "max_time": 10.0, "params": {"beta": 1.5}},
        {"model": "PM-101", "max_time": 10.0},
        {"model": "PM-266", "network_id": net, "max_time": 1.0},  # takes no network
        {"model": "PM-266", "max_time": 1.0, "params": {"strains": 10.5}},
        {"model": "PM-266", "max_time": 1.0, "params": {"first_strain": 200}},
        {"model": "PM-266", "max_time": 1.0, "params": {"initial_infectious": 0.0}},
    ):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body
    # 80 nodes x 0.333 is not a whole number of packets: known only with the network, so the run is refused
    refused = client.post("/api/runs", json={"model": "PM-101", "network_id": net, "max_time": 10.0,
                                             "params": {"flow": 0.333}})
    assert refused.status_code == 422 and "whole number" in refused.text


def test_specs_are_complete_and_dispatched() -> None:
    for model, kind in (("PM-010", "renewal-contagion"), ("PM-101", "traffic-epidemic")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
    for model in ("PM-010", "PM-101", "PM-266"):
        spec = models.get(model)
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen", "none")
            assert p.default_reason or p.default_origin == "none"
    # the only parameter without a default is the infection rate of PM-010
    assert [p.name for m in ("PM-010", "PM-101", "PM-266") for p in models.get(m).params
            if p.default_origin == "none"] == ["beta"]
