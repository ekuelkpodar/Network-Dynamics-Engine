"""Collective-attention competition (PM-316), the metabolic flux cascade
(PM-278) and self-organized bistability (PM-291) through the web service:
catalogue entry, check before the run, explanation, a streamed single run to its
end, and a small ensemble."""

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
    args = ({"metabolites": 60, "reactions": 80, "reversible": 0.3} if which == "reaction_network"
            else {"n": 80, "m": 2})
    r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network generator, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-316", "none", {"params": {"topics": 20, "transient": 1.0}, "max_time": 5.0}),
    ("PM-316", "none", {"params": {"topics": 1, "memory_decay": 0.0, "transient": 0.0},
                        "initial": {"mode": "values", "values": [0.01, 0.0]}, "max_time": 2.0}),
    ("PM-278", "reaction_network", {"params": {"metabolites": 60}}),
    ("PM-278", "reaction_network", {"params": {"metabolites": 60, "reservoirs": [0, 1, 2],
                                               "reversible": "none"},
                                    "initial": {"mode": "random", "count": 3}}),
    ("PM-291", "none", {"params": {"side": 12}, "max_time": 300.0}),
    ("PM-291", "none", {"params": {"side": 8, "ensemble": "fixed-energy", "initial_energy": 0.7},
                        "max_time": 5.0}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_bistable_model_through_the_service(client: TestClient, model: str, network: str,
                                            fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert not spec["source"]["substitute"]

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
    # the differential equations and the field model have no end of their own
    for model in ("PM-316", "PM-291"):
        bad = client.post("/api/experiments/check", json={"model": model}).json()
        assert not bad["ok"] and "time limit" in bad["errors"][0]
    reactions = _network(client, "reaction_network")
    undirected = _network(client, "barabasi_albert")
    for body in ({"model": "PM-316", "max_time": 5.0, "params": {"topics": 2.5}},
                 {"model": "PM-316", "max_time": 5.0, "network_id": undirected},
                 {"model": "PM-291", "max_time": 5.0, "params": {"dt": 0.5}},
                 {"model": "PM-291", "max_time": 5.0, "params": {"side": 1}},
                 {"model": "PM-291", "max_time": 5.0, "params": {"ensemble": "fixed-energy", "dt": 0.03}},
                 {"model": "PM-278", "network_id": reactions},                       # how many metabolites?
                 {"model": "PM-278", "network_id": reactions, "params": {"metabolites": 60,
                                                                         "reservoirs": [70]}},
                 {"model": "PM-278", "network_id": undirected, "params": {"metabolites": 40}},
                 {"model": "PM-278", "params": {"metabolites": 40}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body
    # a wrong number of metabolites shows in the hints, and the run itself is refused
    wrong = {"model": "PM-278", "network_id": reactions, "params": {"metabolites": 50}}
    told = client.post("/api/experiments/check", json=wrong).json()
    assert any("two metabolites or two reactions" in h["text"] for h in told["hints"])
    assert client.post("/api/runs", json=wrong).status_code >= 400


def test_specs_are_complete_and_dispatched() -> None:
    for model, engine, kind in (("PM-316", "E4", "ode"), ("PM-278", "E8", "flux-cascade"),
                                ("PM-291", "E1", "activity-energy")):
        spec = models.get(model)
        assert spec.engine == engine and spec.rule.kind == kind
        assert unde.load_registry().get(model).engine == engine
        if kind != "ode":
            assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert model not in models.BLOCKED
        for p in spec.params:
            if (model, p.name) == ("PM-278", "metabolites"):
                assert p.default is None  # depends on the network: the caller says it
            else:
                assert p.default_origin in ("source", "chosen") and p.default_reason
