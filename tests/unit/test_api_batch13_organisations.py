"""Knowledge barter diffusion (PM-262) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end and
a small ensemble; and the two blocked rows of the package (PM-263, PM-227)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import explain, models, simulate
from unde.api.app import create_app
from unde.engines import ENGINES, e12_agent, engine_for
from unde.substrates import generators


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# network generator and its arguments, request fields
CASES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("watts_strogatz", {"n": 200, "k": 10, "p": 0.1}, {}),
    ("watts_strogatz", {"n": 60, "k": 4, "p": 0.05},
     {"params": {"alpha": 0.8, "categories": 3, "expert_share": 0.1, "expert_level": 20.0, "meetings": 6000}}),
    ("random_regular", {"n": 60, "k": 3}, {"params": {"meetings": 3000}, "max_steps": 20}),
]


@pytest.mark.parametrize(("generator", "args", "fields"), CASES, ids=[str(i) for i in range(len(CASES))])
def test_knowledge_barter_through_the_service(client: TestClient, generator: str, args: dict[str, Any],
                                              fields: dict[str, Any]) -> None:
    detail = client.get("/api/models/PM-262")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["substrates"] == ["static"] and spec["rule"]["needs_max_time"] is False

    body = {"model": "PM-262", "seed": 5, "network_id": _network(client, generator, args), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert any("activated" in h["text"] for h in checked["hints"]), checked["hints"]

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    frames = 0
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
            frames += 1
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] and frames > 0
    assert done["stop_reason"] == ("step-limit" if "max_steps" in fields else "absorbed")
    scalars = done["scalars"]
    assert scalars["n_agents"] == args["n"] and scalars["mean_knowledge"] > scalars["initial_mean_knowledge"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_model_does_not_allow(client: TestClient) -> None:
    net = _network(client, "watts_strogatz", {"n": 40, "k": 4, "p": 0.1})
    # the agents are the nodes of a network: there is no run without one
    assert not client.post("/api/experiments/check", json={"model": "PM-262"}).json()["ok"]
    for params in ({"alpha": 0.0}, {"alpha": 1.5}, {"categories": 1}, {"categories": 3.5},
                   {"meetings": 0}, {"expert_share": 2.0}, {"initial_max": 0.0}, {"unknown": 1.0}):
        bad = client.post("/api/experiments/check",
                          json={"model": "PM-262", "network_id": net, "params": params}).json()
        assert not bad["ok"], params


def test_spec_is_complete_and_dispatched() -> None:
    spec = models.get("PM-262")
    assert spec.rule.kind == "agent" and spec.rule.model == "knowledge-barter"
    assert engine_for(spec.engine, spec.rule) is ENGINES["E12"]
    assert "knowledge-barter" in e12_agent.MODELS
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    for p in spec.params:
        assert p.default_origin == "source" and p.default_reason
    text = explain(spec)
    assert any("no time limit" in s for s in text.steps)


def test_blocked_rows_of_the_package_say_why(client: TestClient) -> None:
    for model in ("PM-263", "PM-227"):
        assert model in models.BLOCKED and "REGISTRY_ISSUES 16.B" in models.BLOCKED[model]
        with pytest.raises(KeyError):
            models.get(model)


def test_runs_repeat_with_the_seed_and_differ_without() -> None:
    graph = generators.watts_strogatz(80, 6, 0.1, seed=1)
    a, b, c = (simulate("PM-262", graph, seed=s, meetings=4000) for s in (4, 4, 5))
    assert a.scalars == b.scalars and a.scalars != c.scalars
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])
    # a run is recorded in blocks of N meetings, or of a thousandth of all meetings if that is more
    assert a.t[1] == 80.0 and a.t[-1] == 4000.0 and a.stop_reason == "absorbed"
    small = simulate("PM-262", generators.complete(4), seed=1)
    assert small.t[1] == 50.0 and small.t.size <= 1001
