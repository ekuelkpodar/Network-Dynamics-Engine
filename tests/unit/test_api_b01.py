"""Batch B01 models through the web service: catalogue entry, check before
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


_ONE = {"mode": "nodes", "nodes": [4]}
# model, network generator and args, request fields, stop reason
CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], str]] = [
    ("PM-389", "barabasi_albert", {"n": 120, "m": 2}, {"initial": _ONE, "max_steps": 80}, "step-limit"),
    ("PM-389", "barabasi_albert", {"n": 120, "m": 2}, {"params": {"p": 4, "q": 0.25}, "max_steps": 30},
     "step-limit"),
    ("PM-390", "ring", {"n": 101}, {"initial": _ONE, "max_steps": 60}, "step-limit"),
    ("PM-390", "path", {"n": 9}, {"initial": _ONE, "params": {"p": 1, "q": 1}, "max_steps": 60},
     "absorbed"),
    ("PM-386", "erdos_renyi", {"n": 300, "mean_degree": 6}, {"max_steps": 50}, ""),
    ("PM-386", "erdos_renyi", {"n": 300, "mean_degree": 6}, {"variant": "probabilistic", "max_steps": 50},
     ""),
    ("PM-352", "complete", {"n": 20}, {"max_steps": 30}, ""),
    ("PM-352", "complete", {"n": 20}, {"variant": "constrained", "params": {"rho0": 0.8}}, "absorbed"),
    ("PM-534", "barabasi_albert", {"n": 120, "m": 2}, {"initial": {"mode": "nodes", "nodes": [4, 5]}},
     "absorbed"),
    ("PM-415", "barabasi_albert", {"n": 120, "m": 3}, {"initial": _ONE}, "absorbed"),
    ("PM-415", "barabasi_albert", {"n": 120, "m": 3},
     {"variant": "single-attempt", "params": {"q": 0.5}}, "absorbed"),
    ("PM-415", "barabasi_albert", {"n": 120, "m": 3}, {"variant": "second-neighbours"}, "absorbed"),
    ("PM-384", "lattice", {"shape": [15, 15], "periodic": False}, {"initial": {"mode": "nodes", "nodes": [112]}},
     "absorbed"),
    ("PM-384", "barabasi_albert", {"n": 120, "m": 2}, {"variant": "donor", "params": {"beta": -1}}, "absorbed"),
    ("PM-417", "lattice", {"shape": [12, 12], "periodic": True}, {"initial": {"mode": "nodes", "nodes": [50, 51, 62, 63]}},
     "absorbed"),
    ("PM-417", "lattice", {"shape": [12, 12], "periodic": True}, {"variant": "synchronous", "max_steps": 40}, ""),
    ("PM-516", "none", {}, {"params": {"n": 4, "m": 4, "q": 0.1}}, "absorbed"),
]


@pytest.mark.parametrize(("model", "gen", "args", "fields", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, gen: str, args: dict[str, Any],
                                   fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == ("Time" if model in ("PM-534", "PM-352", "PM-384") else "Step")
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
    if model == "PM-390" and why == "absorbed":
        assert done["scalars"]["displacement"] == 4 and done["scalars"]["final_node"] == 8

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_models_cannot_run(client: TestClient) -> None:
    net = _network(client, "barabasi_albert", {"n": 30, "m": 2})
    out = client.post("/api/experiments/check", json={"model": "PM-390", "network_id": net}).json()
    assert not out["ok"] and "line of nodes" in " ".join(out["errors"])
    ring_net = _network(client, "ring", {"n": 12})
    out = client.post("/api/experiments/check", json={"model": "PM-352", "network_id": ring_net}).json()
    assert not out["ok"] and "triangles" in " ".join(out["errors"])
    out = client.post("/api/experiments/check",
                      json={"model": "PM-389", "network_id": net, "params": {"p": 0}}).json()
    assert not out["ok"]
    out = client.post("/api/experiments/check",
                      json={"model": "PM-415", "network_id": net, "params": {"q": 2}}).json()
    assert not out["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    assert unde.models.get("PM-534").rule.kind == "compartmental"
    assert engine_for("E1", unde.models.get("PM-352").rule) is RULE_ENGINES["E1", "triad-balance"]
    assert engine_for("E1", unde.models.get("PM-386").rule) is RULE_ENGINES["E1", "limited-imitation"]
    assert engine_for("E1", unde.models.get("PM-415").rule) is RULE_ENGINES["E1", "target-gossip"]
    assert engine_for("E1", unde.models.get("PM-384").rule) is RULE_ENGINES["E1", "synergy-sir"]
    assert engine_for("E1", unde.models.get("PM-417").rule) is RULE_ENGINES["E1", "false-enforcement"]
    assert engine_for("E1", unde.models.get("PM-516").rule) is RULE_ENGINES["E1", "group-splitting"]
    for model, kind in (("PM-389", "second-order-walk"), ("PM-390", "elephant-walk")):
        spec = unde.models.get(model)
        assert engine_for("E1", spec.rule) is RULE_ENGINES["E1", kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
