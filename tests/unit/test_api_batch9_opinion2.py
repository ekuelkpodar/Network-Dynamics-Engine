"""Attraction-repulsion, weighted-median opinion dynamics and argument exchange
through the web service: catalogue entry, check before the run, explanation, a
streamed single run to its end, and a small ensemble.  Also the dispatch of the
new rule kind and what the models refuse."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e1_opinion import OpinionUpdateEngine, truncated_normal
from unde.spec import OpinionUpdateRule
from unde.substrates import directed_random, ring

TESTS = "tests/verification/test_batch9_opinion2.py"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    spec = {"lattice": {"generator": "lattice", "args": {"shape": [6, 6], "periodic": False}, "seed": 3},
            "directed": {"generator": "directed_random", "args": {"n": 60, "mean_degree": 4}, "seed": 3}}[which]
    r = client.post("/api/networks", json=spec)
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


# model, network, request fields, time label, init modes, stop reason of the single run
CASES: list[tuple[str, str, dict[str, Any], str, list[str], str]] = [
    ("PM-313", "none", {"params": {"agents": 40}, "max_steps": 30}, "Turns", [], "step-limit"),
    ("PM-313", "none", {"params": {"agents": 30, "tolerance": 0.6, "self_interest": 0.05}, "max_steps": 30},
     "Turns", [], "step-limit"),
    ("PM-314", "lattice", {}, "Turns", [], "absorbed"),
    ("PM-314", "directed", {"params": {"self_weight": 0}, "max_steps": 400}, "Turns", [], "absorbed"),
    ("PM-236", "none", {"params": {"pro": 6, "con": 6, "memory": 2, "h": 3},
                        "initial": {"mode": "random", "count": 8}, "max_steps": 20000}, "Step", ["random"],
     "absorbed"),
    ("PM-236", "none", {"params": {"start": "uniform"}, "initial": {"mode": "random", "count": 30},
                        "max_steps": 25}, "Step", ["random"], "step-limit"),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "modes", "ends"), CASES,
                         ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, network: str, fields: dict[str, Any],
                                   label: str, modes: list[str], ends: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["states"] == []
    assert spec["init_modes"] == modes and spec["source"]["implemented_from"]
    assert spec["verification"] and all(v["test"] and v["file"] == TESTS for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])
    assert spec["substrates"] == (["static"] if model == "PM-314" else ["none"])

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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == ends and done["scalars"] and done["result_id"] and n_frames
    if model == "PM-313":
        assert done["scalars"]["turns"] == 30 * fields["params"]["agents"]
        assert 0.0 <= done["scalars"]["polarization"] <= 0.25
    elif model == "PM-314":
        assert done["scalars"]["settled"] == 1
    else:
        assert done["scalars"]["n_agents"] == fields["initial"]["count"]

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
    assert "no network" in errors({"model": "PM-313", "network_id": lattice})
    assert "no network" in errors({"model": "PM-236", "network_id": lattice})
    assert "network" in errors({"model": "PM-314"})
    assert "whole number" in errors({"model": "PM-313", "params": {"agents": 10.5}})
    assert "greater than 0" in errors({"model": "PM-313", "params": {"exposure": 0}})
    assert "above 0" in errors({"model": "PM-313", "params": {"responsiveness": 0}})
    assert ">= 0" in errors({"model": "PM-314", "network_id": lattice, "params": {"self_weight": -1}})
    assert "even" in errors({"model": "PM-236", "params": {"memory": 5}})
    assert "at most pro" in errors({"model": "PM-236", "params": {"start": "uniform", "pro": 4, "memory": 6}})
    refused = client.post("/api/runs", json={"model": "PM-314", "network_id": lattice,
                                             "params": {"self_weight": [1, 2, 3]}})
    assert refused.status_code == 422 and "one per node" in refused.text


def test_rules_are_dispatched_to_their_engines() -> None:
    arm, median, arguments = (unde.models.get(m) for m in ("PM-313", "PM-314", "PM-236"))
    for spec in (arm, median):
        engine = engine_for("E1", spec.rule)
        assert isinstance(engine, OpinionUpdateEngine) and engine is RULE_ENGINES["E1", "opinion-update"]
        assert engine.allows_directed(spec.rule)  # only the weighted median has a network to be directed
    assert engine_for("E12", arguments.rule) is ENGINES["E12"]
    for spec in (arm, median, arguments):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    with pytest.raises(ValueError, match="needs the fields"):
        OpinionUpdateRule(update="weighted-median")
    with pytest.raises(ValueError, match="needs the fields"):
        OpinionUpdateRule(update="attraction-repulsion", agents="agents")


def test_starting_opinions_and_explicit_values() -> None:
    x = truncated_normal(np.random.default_rng(1), 20_000, 0.5, 0.2)
    assert 0.0 <= x.min() and x.max() <= 1.0 and abs(x.mean() - 0.5) < 0.01 and 0.18 < x.std() < 0.2
    assert truncated_normal(np.random.default_rng(1), 500, 0.95, 0.5).max() <= 1.0
    r = unde.simulate("PM-313", params={"agents": 3}, initial=[0.0, 1.0, 1.0], max_steps=5)
    assert r.stop_reason == "absorbed" and r.scalars["polarization"] == pytest.approx(2 / 9)
    assert r.scalars["turns"] == 0 and r.scalars["share_at_1"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="between 0 and 1"):
        unde.simulate("PM-313", params={"agents": 2}, initial=[0.5, 1.5])
    with pytest.raises(ValueError, match="one initial opinion per agent"):
        unde.simulate("PM-313", params={"agents": 4}, initial=[0.5, 0.6])
    g = ring(7)
    same = unde.simulate("PM-314", g, initial=[2.5] * 7)
    assert same.stop_reason == "absorbed" and same.scalars["consensus"] == 1 and same.scalars["turns"] == 0
    wide = unde.simulate("PM-314", g, initial=[10.0, -3.0, 4.0, 4.0, 8.0, 0.5, 2.0], seed=3)
    assert set(wide.node["final_opinion"]) <= {10.0, -3.0, 4.0, 8.0, 0.5, 2.0}
    on_directed = unde.simulate("PM-314", directed_random(50, 3.0, seed=2), seed=1)
    assert on_directed.stop_reason == "absorbed"
    with pytest.raises(ValueError, match=r"undirected|no network|not verified"):
        unde.simulate("PM-313", g)
    two = unde.simulate("PM-236", params={"pro": 3, "con": 3, "memory": 2}, initial=5, seed=2, max_steps=3)
    assert two.scalars["events"] == 15 and two.node["opinion"].size == 5
    with pytest.raises(ValueError, match="at least two"):
        unde.simulate("PM-236", initial=1)
