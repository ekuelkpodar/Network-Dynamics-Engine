"""The information cascade and the meme competition model through the web
service: catalogue entry, check before the run, explanation, a streamed single
run to its end, and a small ensemble.  PM-238 (civil violence) is listed as
blocked.  Also the two per-model hooks of the agent engine these models use."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde import models, simulate
from unde.api.app import create_app
from unde.engines import ENGINES, engine_for
from unde.engines.stepped import SteppedEngine
from unde.substrates import directed_random, erdos_renyi


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    spec = {"random": {"generator": "erdos_renyi", "args": {"n": 80, "mean_degree": 5}, "seed": 3},
            "directed": {"generator": "directed_random", "args": {"n": 80, "mean_degree": 4}, "seed": 3}}[which]
    r = client.post("/api/networks", json=spec)
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _play(client: TestClient, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                return init, frames, msg
            assert msg["type"] == "frame", msg
            frames.append(msg)


# model, network, request fields, stop reason of the single run
CASES: list[tuple[str, str, dict[str, Any], str]] = [
    ("PM-052", "none", {"initial": {"mode": "random", "count": 30}}, "absorbed"),
    ("PM-052", "none", {"params": {"p": 0.6}, "initial": {"mode": "random", "count": 12}}, "absorbed"),
    ("PM-104", "random", {"max_steps": 15}, "step-limit"),
    ("PM-104", "directed", {"params": {"p_r": 0.1, "t_w": 2.0}, "max_steps": 15}, "step-limit"),
]


@pytest.mark.parametrize(("model", "network", "fields", "ends"), CASES,
                         ids=[f"{m}-{n}-{k}" for k, (m, n, _, _) in enumerate(CASES)])
def test_social_model_through_the_service(client: TestClient, model: str, network: str,
                                          fields: dict[str, Any], ends: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Step" and spec["source"]["implemented_from"]
    assert all(v["test"] and v["file"] == "tests/verification/test_batch8_social.py"
               for v in spec["verification"]) and spec["verification"]
    assert spec["substrates"] == (["static"] if model == "PM-104" else ["none"])
    assert spec["init_modes"] == (["random"] if model == "PM-052" else [])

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
    assert job["series_labels"] and job["time_label"] == "Step"
    init, frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == ends and done["scalars"] and frames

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

    net = _network(client, "random")
    assert "no network" in errors({"model": "PM-052", "network_id": net})
    assert "network" in errors({"model": "PM-104"})
    assert "strictly between" in errors({"model": "PM-052", "params": {"p": 0.5}})
    assert "positive" in errors({"model": "PM-104", "network_id": net, "params": {"t_w": 0}})


def test_civil_violence_is_listed_as_blocked(client: TestClient) -> None:
    detail = client.get("/api/models/PM-238").json()
    assert detail["spec"] is None and detail["state"] == "blocked"
    assert "REGISTRY_ISSUES 11.D.3" in detail["blocked_reason"]
    assert "PM-238" in models.BLOCKED and all(spec.id != "PM-238" for spec in models.implemented())
    assert not client.post("/api/experiments/check", json={"model": "PM-238"}).json().get("ok")


def test_agent_models_say_whether_they_take_directed_networks_and_a_count() -> None:
    engine = ENGINES["E12"]
    assert isinstance(engine, SteppedEngine)
    by_id = {m: models.get(m).rule for m in ("PM-052", "PM-104", "PM-173", "PM-116")}
    assert [engine.allows_directed(by_id[m]) for m in by_id] == [False, True, False, False]
    assert engine.init_modes_for(by_id["PM-052"]) == ("random",)
    assert engine.init_modes_for(by_id["PM-116"]) == ("random",)
    assert engine.init_modes_for(by_id["PM-104"]) == ()
    # the hook defaults to the engine's own setting everywhere else (PM-161: a system of the
    # differential-equation engine that says itself that it takes directed networks)
    for spec in models.implemented():
        other = engine_for(spec.engine, spec.rule)
        if isinstance(other, SteppedEngine) and other is not engine and spec.id != "PM-161":
            assert other.allows_directed(spec.rule) == other.allow_directed
    directed = directed_random(40, 3.0, seed=1)
    assert simulate("PM-104", directed, max_steps=3).scalars["time_units"] == 3
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-173", directed, max_steps=2)
    assert simulate("PM-173", erdos_renyi(40, 4.0, seed=1), max_steps=2).stop_reason == "step-limit"
