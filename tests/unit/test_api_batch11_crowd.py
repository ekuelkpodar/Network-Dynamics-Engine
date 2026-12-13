"""The q-model of force propagation (PM-320) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble.  PM-065 and PM-247 are listed as blocked.  Also the
parameter checks and the dispatch of the rule to its engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_layers import LoadPropagationEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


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


# request fields, number of sites per layer, depth at the end
CASES: list[tuple[dict[str, Any], int, int]] = [
    ({"params": {"width": 16, "depth": 60}}, 256, 60),
    ({"params": {"lattice": "chain", "width": 50, "depth": 40, "fractions": "two-value", "q0": 0.0}}, 50, 40),
    ({"params": {"width": 10, "depth": 30, "fractions": "power", "r": 3}}, 100, 30),
    ({"params": {"width": 10, "depth": 30, "fractions": "three-piece"}}, 100, 30),
]


@pytest.mark.parametrize(("fields", "sites", "depth"), CASES, ids=[f"PM-320-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], sites: int, depth: int) -> None:
    detail = client.get("/api/models/PM-320")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Depth" and spec["states"] == []
    assert spec["init_modes"] == [] and spec["source"]["implemented_from"]
    assert spec["verification"] and all(
        v["test"] and v["file"] == "tests/verification/test_batch11_crowd.py" for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])
    assert spec["substrates"] == ["none"]
    origins = {p["name"]: p["default_origin"] for p in spec["params"]}
    assert [n for n, o in origins.items() if o == "chosen"] == ["width", "r"]

    body = {"model": "PM-320", "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert any("needs no time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Depth"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == "absorbed" and done["result_id"] and n_frames
    scalars = done["scalars"]
    assert scalars["depth"] == depth and scalars["n_sites"] == sites
    assert scalars["total_load"] == pytest.approx(sites * depth, rel=1e-12)

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_what_the_model_does_not_allow(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"]
        return " ".join(out["errors"])

    r = client.post("/api/networks", json={"generator": "lattice", "args": {"shape": [4, 4], "periodic": True},
                                           "seed": 1})
    assert "no network" in errors({"model": "PM-320", "network_id": r.json()["id"]})
    assert "whole number" in errors({"model": "PM-320", "params": {"width": 4.5}})
    assert "whole number" in errors({"model": "PM-320", "params": {"depth": 10.5}})
    assert ">= 2" in errors({"model": "PM-320", "params": {"depth": 1}})
    assert "too large" in errors({"model": "PM-320", "params": {"width": 3000}})
    assert "at most" in errors({"model": "PM-320", "params": {"depth": 2_000_000}})
    assert "must be one of" in errors({"model": "PM-320", "params": {"lattice": "square"}})
    assert "greater than 0" in errors({"model": "PM-320", "params": {"fractions": "power", "r": 0}})
    assert "at most 0.5 on the fcc lattice" in errors({"model": "PM-320", "params": {"fractions": "two-value", "q0": 0.6}})
    assert "fcc" in errors({"model": "PM-320", "params": {"lattice": "chain", "fractions": "three-piece"}})
    assert "at most 1" in errors({"model": "PM-320", "params": {"fractions": "three-piece", "point": 0.6,
                                                               "line": 0.6}})
    # the chain allows q0 up to 1 (N = 2): the two fractions are then q0 and 1 - q0
    ok = client.post("/api/experiments/check", json={"model": "PM-320", "params": {
        "lattice": "chain", "fractions": "two-value", "q0": 0.9}}).json()
    assert ok["ok"], ok


@pytest.mark.parametrize(("model", "phrase", "entry"), [
    ("PM-065", "did not give the paper's central result", "14.B.2"),
    ("PM-247", "an optimal intermediate decay, did not appear", "14.B.3"),
])
def test_blocked_models_are_listed_with_their_reasons(client: TestClient, model: str, phrase: str,
                                                      entry: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert phrase in body["blocked_reason"] and entry in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": model})
    assert started.status_code == 422 and "not implemented" in started.text


def test_rule_is_dispatched_to_its_engine() -> None:
    spec = unde.models.get("PM-320")
    engine = engine_for("E1", spec.rule)
    assert isinstance(engine, LoadPropagationEngine) and engine is RULE_ENGINES["E1", "load-propagation"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)


def test_runs_are_reproducible_and_stop_where_asked() -> None:
    a = unde.simulate("PM-320", width=12, depth=50, seed=3)
    b = unde.simulate("PM-320", width=12, depth=50, seed=3)
    c = unde.simulate("PM-320", width=12, depth=50, seed=4)
    assert np.array_equal(a.node["load"], b.node["load"]) and not np.array_equal(a.node["load"], c.node["load"])
    assert a.stop_reason == "absorbed" and a.t[-1] == 50
    # a step limit stops the run early and says so; the depth reached is reported
    short = unde.simulate("PM-320", width=12, depth=50, seed=3, max_steps=10)
    assert short.stop_reason == "step-limit" and short.scalars["depth"] == 11
    assert short.scalars["total_load"] == pytest.approx(144 * 11)
    out = unde.ensemble("PM-320", n=5, seed=2, params={"width": 8, "depth": 20})
    assert out.scalars["variance"].shape == (5,) and np.all(out.scalars["depth"] == 20)
    # every explanation branch answers
    for params in ({}, {"lattice": "chain"}, {"fractions": "power"}, {"fractions": "two-value"},
                   {"fractions": "two-value", "q0": 0.0}, {"fractions": "two-value", "q0": 1 / 3},
                   {"fractions": "three-piece"}):
        assert "exact" in str(unde.explain("PM-320", **params))
