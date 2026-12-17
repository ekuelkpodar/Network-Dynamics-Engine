"""Batch B02 models through the web service: catalogue entry, check before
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
    ("PM-339", "none", {}, {"params": {"N": 200, "a": 0.1}, "max_steps": 40}, "step-limit"),
    ("PM-379", "none", {}, {"max_steps": 50}, "step-limit"),
    ("PM-379", "none", {}, {"variant": "gaussian", "params": {"M": 2}, "max_steps": 50}, "step-limit"),
    ("PM-451", "lattice", {"shape": [16, 16], "periodic": True}, {"max_steps": 30}, "step-limit"),
    ("PM-451", "lattice", {"shape": [16, 16], "periodic": True}, {"variant": "instant", "max_steps": 30},
     "step-limit"),
    ("PM-473", "none", {}, {"params": {"N": 500}, "max_steps": 40}, "step-limit"),
    ("PM-473", "none", {}, {"params": {"N": 6, "T": 0}}, "absorbed"),
    ("PM-473", "none", {}, {"variant": "from-ground-state", "params": {"N": 300}, "max_steps": 20},
     "step-limit"),
    ("PM-485", "none", {}, {"params": {"N": 400, "gamma0": 0.01}}, "absorbed"),
    ("PM-485", "none", {}, {"variant": "preferential", "params": {"N": 400, "gamma0": 0.01}}, "absorbed"),
    ("PM-489", "none", {}, {"params": {"L": 41}}, "size-limit"),
    ("PM-489", "none", {}, {"variant": "2d", "params": {"L": 31, "q": 3}}, "size-limit"),
    ("PM-567", "erdos_renyi", {"n": 400, "mean_degree": 8}, {"max_steps": 30}, "step-limit"),
    ("PM-571", "none", {}, {"max_steps": 60}, "step-limit"),
    ("PM-579", "random_regular", {"n": 400, "k": 3}, {"max_steps": 5}, "step-limit"),
    ("PM-579", "random_regular", {"n": 400, "k": 3}, {"variant": "inoculation", "max_steps": 5}, "step-limit"),
    ("PM-377", "lattice", {"shape": [20, 20], "periodic": True}, {"max_steps": 30}, "step-limit"),
    ("PM-377", "lattice", {"shape": [20, 20], "periodic": True}, {"params": {"m": 2.0}, "max_steps": 400},
     "absorbed"),
]
# the time axis of each model's engine
TIME = {"PM-339": "Iteration", "PM-379": "Step", "PM-451": "Sweep", "PM-473": "Sweep", "PM-485": "Step", "PM-489": "Layer", "PM-567": "Step", "PM-571": "Step", "PM-579": "Sweep", "PM-377": "Step"}


@pytest.mark.parametrize(("model", "gen", "args", "fields", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, gen: str, args: dict[str, Any],
                                   fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == TIME[model]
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

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_models_cannot_run(client: TestClient) -> None:
    out = client.post("/api/experiments/check", json={"model": "PM-339", "params": {"a": 0}}).json()
    assert not out["ok"]
    out = client.post("/api/experiments/check", json={"model": "PM-379", "params": {"sigma": 0}}).json()
    assert not out["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    for model, kind in (("PM-339", "herding-clusters"), ("PM-379", "coherent-noise"), ("PM-451", "spin-market"),
                        ("PM-473", "backgammon"),
                        ("PM-485", "dependency-ageing"),
                        ("PM-489", "operator-spreading"),
                        ("PM-567", "triadic-percolation"),
                        ("PM-571", "schumpeter"),
                        ("PM-579", "dragon-king"),
                        ("PM-377", "vegetation-facilitation")):
        spec = unde.models.get(model)
        assert engine_for("E1", spec.rule) is RULE_ENGINES["E1", kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
