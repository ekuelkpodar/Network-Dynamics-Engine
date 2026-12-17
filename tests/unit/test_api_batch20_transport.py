"""The transport package of batch 20 through the web service: advection on a
directed network (PM-034) with its catalogue entry, check before the run,
explanation, a streamed single run and a small ensemble; and the two blocked
rows (PM-028, PM-042), which the service must report as blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import engine_for
from unde.engines.e3_linear import LinearOperatorEngine
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _generated(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _upload(client: TestClient, text: str, weighted: bool) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": True, "weighted": weighted})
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


_CYCLE = "0 1 1\n1 2 0.5\n2 3 1\n3 4 0.3333333333333333\n4 5 0.5\n5 0 1"
# network (kind, definition), request fields, a phrase of the hints for that network
CASES: list[tuple[tuple[str, Any], dict[str, Any], str]] = [
    (("generated", ("random_regular", {"n": 60, "k": 3})), {"max_time": 3.0}, "ordinary diffusion"),
    (("generated", ("directed_random", {"n": 80, "mean_degree": 4.0})),
     {"max_time": 5.0, "initial": {"mode": "nodes", "nodes": [4]}}, "not diffusion"),
    (("upload", (_CYCLE, True)),
     {"max_time": 150.0, "initial": {"mode": "values", "values": [3.0, 1.0, 0.0, 2.0, 4.0, 0.0]}},
     "positive share"),
    (("upload", ("0 1\n1 2\n2 0\n2 3", False)), {"max_time": 4.0}, "no outgoing link"),
]


@pytest.mark.parametrize(("network", "fields", "phrase"), CASES, ids=[str(i) for i in range(len(CASES))])
def test_advection_through_the_service(client: TestClient, network: tuple[str, Any], fields: dict[str, Any],
                                       phrase: str) -> None:
    model = "PM-034"
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Advection on a directed network"
    info = spec["rule"]
    assert info["time_label"] == "Time" and info["states"] == [] and info["needs_max_time"] is True
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert spec["params"] == []

    net = (_generated(client, *network[1]) if network[0] == "generated" else _upload(client, *network[1]))
    body = {"model": model, "seed": 5, "network_id": net, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    untimed = client.post("/api/experiments/check", json={"model": model, "network_id": net}).json()
    assert not untimed["ok"] and "time limit" in " ".join(untimed["errors"])

    told = client.post("/api/explain", json={"model": model, "network_id": net})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any("max_time" in s for s in told.json()["steps"])
    assert any(phrase in t["text"] if isinstance(t, dict) else phrase in t for t in told.json()["thresholds"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "values"
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"] and done["result_id"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_negative_weights(client: TestClient) -> None:
    net = _upload(client, "0 1 1\n1 2 -0.5\n2 0 2", True)
    out = client.post("/api/experiments/check", json={"model": "PM-034", "network_id": net, "max_time": 1}).json()
    assert not out["ok"] and "not negative" in " ".join(out["errors"])
    run = client.post("/api/runs", json={"model": "PM-034", "network_id": net, "max_time": 1})
    assert run.status_code == 422 and "negative" in run.text


def test_rule_engine_and_library_run() -> None:
    spec = unde.models.get("PM-034")
    assert isinstance(engine_for("E3", spec.rule), LinearOperatorEngine)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    # the six-vehicle cycle of the source's Sec. IV.A: the end state is the printed shape
    w = [1.0, 0.5, 1.0, 1.0 / 3.0, 0.5, 1.0]
    g = unde.graphs.StaticGraph.from_edges(6, range(6), [(i + 1) % 6 for i in range(6)], w, directed=True)
    x0 = [3.0, 1.0, 0.0, 2.0, 4.0, 0.0]
    a = unde.simulate("PM-034", g, initial={"mode": "values", "values": x0}, max_time=150.0)
    b = unde.simulate("PM-034", g, initial={"mode": "values", "values": x0}, max_time=150.0)
    assert np.array_equal(a.series["x"], b.series["x"])
    assert np.allclose(a.node["final_value"], np.array([1, 2, 1, 3, 2, 1]) * 1.0, rtol=1e-9)
    assert np.allclose(a.series["sum"], 10.0)
    told = unde.explain("PM-034", g)
    assert any("one-way" in s for s in told.steps) and any("positive share" in t for t in told.thresholds)
    with pytest.raises(ValueError, match="max_time"):
        unde.simulate("PM-034", g)


@pytest.mark.parametrize(("model", "issue"), [("PM-028", "23.B.3"), ("PM-042", "23.B.4")])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {issue}" in reason
    assert "could not be read" in reason and "Nothing was implemented" in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
