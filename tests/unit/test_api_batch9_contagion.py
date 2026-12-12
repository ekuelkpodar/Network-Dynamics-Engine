"""Awareness-epidemic coupling and spontaneous recovery through the web
service: catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble.  PM-099 is listed as blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_awareness import AwarenessEpidemicEngine
from unde.engines.e1_recovery import FailureRecoveryEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str:
    args: dict[str, Any] = ({"n": 300, "mean_degree_a": 6.0, "mean_degree_b": 4.0} if which == "interdependent"
                            else {"n": 100, "k": 10})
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


# model, network, request fields, node states, substrate, verification file
CASES: list[tuple[str, str, dict[str, Any], list[str], str, str]] = [
    ("PM-014", "interdependent", {"params": {"infect": 0.4}, "initial": {"mode": "random", "count": 60},
                                  "max_steps": 40},
     ["unaware susceptible", "aware susceptible", "aware infected"], "multilayer",
     "tests/verification/test_batch9_awareness.py"),
    ("PM-014", "interdependent", {"params": {"infect": 0.3, "attenuation": 0.5, "inform": 0.4},
                                  "initial": {"mode": "nodes", "nodes": [0, 1, 2]}, "max_steps": 40},
     ["unaware susceptible", "aware susceptible", "aware infected"], "multilayer",
     "tests/verification/test_batch9_awareness.py"),
    ("PM-191", "random_regular", {"max_steps": 300},
     ["active", "internally failed", "externally failed"], "static",
     "tests/verification/test_batch9_recovery.py"),
    ("PM-191", "random_regular", {"params": {"external": 0.9, "internal": 0.002, "threshold": 5, "recovery": 50},
                                  "initial": {"mode": "random", "count": 100}, "max_steps": 300},
     ["active", "internally failed", "externally failed"], "static",
     "tests/verification/test_batch9_recovery.py"),
]


@pytest.mark.parametrize(("model", "network", "fields", "states", "substrate", "tests"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, network: str, fields: dict[str, Any],
                                   states: list[str], substrate: str, tests: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time step" and spec["states"] == states
    assert spec["init_modes"] == ["random", "nodes"] and spec["source"]["implemented_from"]
    assert spec["verification"] and all(v["test"] and v["file"] == tests for v in spec["verification"])
    assert all(p["default_reason"] for p in spec["params"] if p["default"] is not None)
    assert spec["substrates"] == [substrate]

    body = {"model": model, "seed": 5, **fields}
    body["network_id"] = _network(client, network)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert list(job["series_labels"]) == states and job["time_label"] == "Time step"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert done["stop_reason"] in ("step-limit", "absorbed") and done["scalars"] and done["result_id"]
    assert n_frames and done["scalars"]["steps"] <= fields["max_steps"]
    if model == "PM-191":
        assert done["stop_reason"] == "step-limit" and done["scalars"]["steps"] == 300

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

    layers, single = _network(client, "interdependent"), _network(client, "random_regular")
    assert "two layers" in errors({"model": "PM-014", "network_id": single, "params": {"infect": 0.2}})
    assert "single-layer" in errors({"model": "PM-191", "network_id": layers})
    assert "no default" in errors({"model": "PM-014", "network_id": layers})
    assert "<= 1" in errors({"model": "PM-014", "network_id": layers, "params": {"infect": 1.5}})
    assert "whole number" in errors({"model": "PM-191", "network_id": single, "params": {"recovery": 2.5}})
    assert "whole number" in errors({"model": "PM-191", "network_id": single, "params": {"threshold": 0.5}})


def test_the_blocked_model_is_listed_with_its_reason(client: TestClient) -> None:
    detail = client.get("/api/models/PM-099")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert "Eq. 3" in body["blocked_reason"] and "12.A.1" in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": "PM-099", "network_id": _network(client, "random_regular")})
    assert started.status_code == 422 and "not implemented" in started.text


def test_rules_are_dispatched_to_their_engines() -> None:
    aware, recover = unde.models.get("PM-014"), unde.models.get("PM-191")
    assert isinstance(engine_for("E1", aware.rule), AwarenessEpidemicEngine)
    assert engine_for("E1", aware.rule) is RULE_ENGINES["E1", "awareness-epidemic"]
    assert isinstance(engine_for("E1", recover.rule), FailureRecoveryEngine)
    assert engine_for("E1", recover.rule) is RULE_ENGINES["E1", "failure-recovery"]
    for spec in (aware, recover):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-099")
