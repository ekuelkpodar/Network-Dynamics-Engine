"""Majority-vote with noise (PM-108) through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end, and a
small ensemble.  Also: the rule's input checks, and the two models of the
package that are blocked are listed as such."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.spec import ImitationRule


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


# network, number of nodes, request fields, expected stop reason, a phrase of the explanation
CASES: list[tuple[tuple[str, dict[str, Any]], int, dict[str, Any], str, str]] = [
    (("lattice", {"shape": [12, 12], "periodic": True}), 144,
     {"params": {"q": 0.03}, "initial": {"mode": "random", "count": 72}, "max_time": 60.0},
     "time-limit", "is below the source's critical value"),
    (("lattice", {"shape": [12, 12], "periodic": True}), 144,
     {"params": {"q": 0.3}, "initial": {"mode": "random", "count": 72}, "max_time": 40.0},
     "time-limit", "single stationary state"),
    (("lattice", {"shape": [12, 12], "periodic": True}), 144,
     {"params": {"q": 0.0}, "initial": {"mode": "random", "count": 72}, "max_time": 100000.0},
     "absorbed", "no noise"),
    (("erdos_renyi", {"n": 200, "mean_degree": 6}), 200,
     {"params": {"q": 0.1}, "initial": {"mode": "random", "count": 100}, "max_time": 50.0},
     "time-limit", "point of reference"),
]


@pytest.mark.parametrize(("network", "n", "fields", "why", "phrase"), CASES,
                         ids=[f"PM-108-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, network: tuple[str, dict[str, Any]], n: int,
                                   fields: dict[str, Any], why: str, phrase: str) -> None:
    detail = client.get("/api/models/PM-108")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Majority-vote with noise"
    info = spec["rule"]
    assert info["kind"] == "imitation" and info["time_label"] == "Time"
    assert info["states"] == ["-1", "+1"] and info["needs_max_time"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert [p["name"] for p in spec["params"]] == ["q"]
    assert spec["params"][0]["default"] is None  # the source gives a range, not a value

    net = _network(client, *network)
    body = {"model": "PM-108", "seed": 5, "network_id": net, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    out = told.json()
    assert out["steps"] and out["watch"] and out["thresholds"]
    assert any("time limit" in s for s in out["steps"])
    assert any("0.075" in t for t in out["thresholds"])
    assert any(phrase in t for t in out["thresholds"]), out["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == info["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    assert scalars["final_+1"] + scalars["final_-1"] == n
    assert scalars["magnetization"] == pytest.approx((scalars["final_+1"] - scalars["final_-1"]) / n)
    if why == "time-limit":
        assert scalars["duration"] == fields["max_time"] and scalars["changes"] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_bad_requests(client: TestClient) -> None:
    net = _network(client, "lattice", {"shape": [6, 6], "periodic": True})
    start = {"initial": {"mode": "random", "count": 18}}
    # no noise given: there is no default
    out = client.post("/api/experiments/check", json={"model": "PM-108", "network_id": net, **start,
                                                      "max_time": 10.0}).json()
    assert not out["ok"] and out["errors"], out
    # a probability above 1
    out = client.post("/api/experiments/check", json={"model": "PM-108", "network_id": net, **start,
                                                      "params": {"q": 1.5}, "max_time": 10.0}).json()
    assert not out["ok"] and out["errors"], out
    # no time limit
    out = client.post("/api/experiments/check", json={"model": "PM-108", "network_id": net, **start,
                                                      "params": {"q": 0.1}}).json()
    assert not out["ok"] and out["errors"], out


def test_rule_extends_the_imitation_rule_and_blocked_models_are_listed() -> None:
    spec = unde.models.get("PM-108")
    assert isinstance(spec.rule, ImitationRule) and spec.rule.majority_noise == "q"
    engine = engine_for("E1", spec.rule)
    assert engine is RULE_ENGINES["E1", "imitation"]
    assert engine.requires_max_time(spec.rule)
    assert not engine.requires_max_time(unde.models.get("PM-105").rule)  # the q-voter is unchanged
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id).steps
    for blocked, entry in (("PM-051", "21.A.2"), ("PM-233", "21.A.3")):
        assert f"REGISTRY_ISSUES {entry}" in unde.models.BLOCKED[blocked]
        with pytest.raises(KeyError):
            unde.models.get(blocked)


def test_rule_and_parameter_checks() -> None:
    with pytest.raises(ValidationError):
        ImitationRule(states=("a", "b"), clock="continuous", majority_noise="q")
    with pytest.raises(ValidationError):
        ImitationRule(states=("a", "b"), clock="random-sequential", majority_noise="q", panel="k")
    g = unde.graphs.lattice([5, 5])
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError, match="q must be"):
            unde.simulate("PM-108", g, {"q": bad}, initial=12, max_time=5.0)
    with pytest.raises(ValueError):
        unde.simulate("PM-108", g, {}, initial=12, max_time=5.0)
    weighted = unde.graphs.StaticGraph.from_edges(3, [0, 1], [1, 2], weights=[1.0, 2.0])
    with pytest.raises(ValueError, match="without link weights"):
        unde.simulate("PM-108", weighted, {"q": 0.1}, initial=1, max_time=5.0)


def test_runs_are_reproducible_and_the_noiseless_model_freezes() -> None:
    g = unde.graphs.lattice([8, 8])
    a, b, c = (unde.simulate("PM-108", g, {"q": 0.1}, initial=32, seed=s, max_time=30.0) for s in (4, 4, 5))
    assert np.array_equal(a.series["+1"], b.series["+1"]) and a.scalars["changes"] == b.scalars["changes"]
    assert not np.array_equal(a.series["+1"], c.series["+1"])
    assert a.stop_reason == "time-limit" and len(a.series["+1"]) == 31
    assert np.all(np.asarray(a.series["+1"]) + np.asarray(a.series["-1"]) == 64)
    # without noise: full agreement stays, and a run from a random start ends by itself with
    # every node agreeing with more than half of its neighbours
    still = unde.simulate("PM-108", g, {"q": 0.0}, initial=list(range(64)), seed=1, max_time=30.0)
    assert still.stop_reason == "absorbed" and still.scalars["changes"] == 0 and still.scalars["all_+1"] == 1
    for seed in range(5):
        r = unde.simulate("PM-108", g, {"q": 0.0}, initial=32, seed=seed, max_time=10_000.0)
        assert r.stop_reason == "absorbed"
        state = np.asarray(r.node["final_state"], np.int64)
        for i in range(64):
            nbrs = g.indices[g.indptr[i]:g.indptr[i + 1]]
            assert 2 * int(np.sum(state[nbrs] != state[i])) < nbrs.size


def test_explanation_follows_the_noise() -> None:
    g = unde.graphs.lattice([10, 10])

    def second(q: float, graph: Any = g) -> str:
        return unde.explain("PM-108", graph, {"q": q}).thresholds[1]

    assert "below" in second(0.05) and "above" in second(0.1)
    assert "within its error" in second(0.075)
    assert "independent" in second(0.5)
    assert "chessboard" in second(0.9)
    assert "point of reference" in second(0.05, unde.graphs.erdos_renyi(100, 5.0, seed=1))
    assert "point of reference" not in second(0.05)
