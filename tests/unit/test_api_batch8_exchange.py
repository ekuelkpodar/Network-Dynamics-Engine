"""Polya urn contagion and kinetic wealth exchange through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble.  PM-239 is listed as blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_exchange import PairExchangeEngine
from unde.engines.e1_urn import UrnContagionEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    args: dict[str, Any] = {"n": 6} if which == "complete" else {"shape": [5, 5], "periodic": True}
    r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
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


# model, network, request fields, time label, node states, frame kind, verification file
CASES: list[tuple[str, str, dict[str, Any], str, list[str], str, str]] = [
    ("PM-212", "lattice", {"max_steps": 30}, "Step", ["healthy", "infected"], "states",
     "tests/verification/test_e1_urn_contagion.py"),
    ("PM-212", "complete", {"params": {"red": [1, 2, 3, 1, 2, 3], "black": 4, "add_black": 5, "memory": 3},
                            "max_steps": 30}, "Step", ["healthy", "infected"], "states",
     "tests/verification/test_e1_urn_contagion.py"),
    ("PM-257", "none", {"params": {"agents": 60}, "max_steps": 20}, "Trades", [], "series",
     "tests/verification/test_e1_wealth_exchange.py"),
    ("PM-257", "none", {"params": {"agents": 40, "saving": 0.7, "money_per_agent": 10}, "max_steps": 20},
     "Trades", [], "series", "tests/verification/test_e1_wealth_exchange.py"),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "states", "kind", "tests"), CASES,
                         ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, network: str, fields: dict[str, Any],
                                   label: str, states: list[str], kind: str, tests: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["states"] == states
    assert spec["init_modes"] == [] and spec["source"]["implemented_from"]
    assert spec["verification"] and all(v["test"] and v["file"] == tests for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])
    assert spec["substrates"] == (["none"] if network == "none" else ["static"])

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == kind
    assert done["stop_reason"] == "step-limit" and done["scalars"] and done["result_id"] and n_frames
    if model == "PM-257":
        agents = fields["params"]["agents"]
        assert done["scalars"]["trades"] == 20 * agents
        assert done["scalars"]["total"] == pytest.approx(agents * fields["params"].get("money_per_agent", 1000))
    else:
        assert done["scalars"]["steps"] == 30

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"]
        return " ".join(out["errors"])

    lattice = _network(client, "lattice")
    assert "network" in errors({"model": "PM-212"})
    assert "no network" in errors({"model": "PM-257", "network_id": lattice})
    assert "greater than 0" in errors({"model": "PM-212", "network_id": lattice, "params": {"red": 0}})
    assert "whole number" in errors({"model": "PM-212", "network_id": lattice, "params": {"memory": 1.5}})
    assert "below 1" in errors({"model": "PM-257", "params": {"saving": 1.0}})
    assert "whole number" in errors({"model": "PM-257", "params": {"agents": 10.5}})
    refused = client.post("/api/runs", json={"model": "PM-212", "network_id": lattice,
                                             "params": {"red": [1, 2, 3]}})
    assert refused.status_code == 422 and "one per node" in refused.text


def test_the_blocked_model_is_listed_with_its_reason(client: TestClient) -> None:
    detail = client.get("/api/models/PM-239")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert "Fig. 2b" in body["blocked_reason"] and "11.E.1" in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": "PM-239", "network_id": _network(client, "lattice")})
    assert started.status_code == 422 and "not implemented" in started.text


def test_rules_are_dispatched_to_their_engines() -> None:
    urn, wealth = unde.models.get("PM-212"), unde.models.get("PM-257")
    assert isinstance(engine_for("E1", urn.rule), UrnContagionEngine)
    assert engine_for("E1", urn.rule) is RULE_ENGINES["E1", "urn-contagion"]
    assert isinstance(engine_for("E1", wealth.rule), PairExchangeEngine)
    assert engine_for("E1", wealth.rule) is RULE_ENGINES["E1", "pair-exchange"]
    for spec in (urn, wealth):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
