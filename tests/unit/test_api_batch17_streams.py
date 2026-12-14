"""Competitive SIS (PM-011) through the web service: catalogue entry, check
before the run, explanation, a streamed single run to its end, and a small
ensemble.  Also: the two models of the package that are blocked are listed as
such."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import engine_for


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


_RATES = {"beta1": 0.03, "beta2": 0.02, "mu1": 1.0, "mu2": 1.0}  # strengths about 6 and 4 on K_200
# network, request fields, expected stop reason, which contagions are left at the end (1, 2)
CASES: list[tuple[tuple[str, dict[str, Any]], dict[str, Any], str, tuple[bool, bool]]] = [
    (("complete", {"n": 200}), {"params": _RATES, "initial": {"mode": "nodes", "nodes": list(range(20))},
                                "max_time": 60.0}, "time-limit", (True, False)),
    (("complete", {"n": 200}), {"params": {**_RATES, "beta1": 0.001, "beta2": 0.002},
                                "initial": {"mode": "nodes", "nodes": list(range(20))}},
     "absorbed", (False, False)),
    (("erdos_renyi", {"n": 200, "mean_degree": 6}),
     {"params": {"beta1": 0.2, "beta2": 0.9, "mu1": 1.0, "mu2": 1.0},
      "initial": {"mode": "random", "count": 40}, "max_time": 40.0}, "time-limit", (False, True)),
]


@pytest.mark.parametrize(("network", "fields", "why", "left"), CASES,
                         ids=[f"PM-011-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, network: tuple[str, dict[str, Any]],
                                   fields: dict[str, Any], why: str, left: tuple[bool, bool]) -> None:
    detail = client.get("/api/models/PM-011")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Competitive SIS"
    info = spec["rule"]
    assert info["time_label"] and info["states"] == ["S", "I1", "I2"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert [p["name"] for p in spec["params"]] == ["beta1", "beta2", "mu1", "mu2"]
    assert all(p["default"] is None for p in spec["params"])  # the source gives no rates

    net = _network(client, *network)
    body = {"model": "PM-011", "seed": 5, "network_id": net, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    out = told.json()
    assert out["steps"] and out["watch"] and out["thresholds"]
    assert any("time limit" in s for s in out["steps"])
    assert any("strengths are" in t for t in out["thresholds"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == info["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    assert scalars["final_S"] + scalars["final_I1"] + scalars["final_I2"] == 200
    assert (scalars["final_I1"] > 20, scalars["final_I2"] > 20) == left
    assert (scalars["final_I1"] == 0 or left[0]) and (scalars["final_I2"] == 0 or left[1])

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_a_run_without_rates(client: TestClient) -> None:
    net = _network(client, "complete", {"n": 20})
    out = client.post("/api/experiments/check", json={"model": "PM-011", "network_id": net}).json()
    assert not out["ok"] and out["errors"], out
    out = client.post("/api/experiments/check", json={
        "model": "PM-011", "network_id": net, "params": {**_RATES, "mu2": -1.0}}).json()
    assert not out["ok"] and out["errors"], out


def test_rule_reuses_the_compartmental_engine_and_blocked_models_are_listed() -> None:
    spec = unde.models.get("PM-011")
    assert spec.rule.kind == "compartmental"
    assert type(engine_for("E1", spec.rule)) is type(engine_for("E1", unde.models.get("PM-002").rule))
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id).steps
    for blocked, entry in (("PM-198", "20.F.2"), ("PM-248", "20.F.3")):
        assert f"REGISTRY_ISSUES {entry}" in unde.models.BLOCKED[blocked]
        with pytest.raises(KeyError):
            unde.models.get(blocked)


def test_explanation_follows_the_strengths() -> None:
    g = unde.graphs.complete(100)  # largest eigenvalue 99

    def second(params: dict[str, float]) -> str:
        return unde.explain("PM-011", g, params).thresholds[1]

    assert "Both are below 1" in second({"beta1": 0.001, "beta2": 0.002, "mu1": 1.0, "mu2": 1.0})
    told = second({"beta1": 0.06, "beta2": 0.04, "mu1": 1.0, "mu2": 1.0})
    assert "5.94" in told and "3.96" in told
    assert "Contagion 1 is expected to persist" in told and "could persist on its own" in told
    told = second({"beta1": 0.005, "beta2": 0.04, "mu1": 1.0, "mu2": 2.0})
    assert "Contagion 2 is expected to persist and contagion 1 to die out." in told
    assert "does not decide" in second({"beta1": 0.04, "beta2": 0.08, "mu1": 1.0, "mu2": 2.0})
    assert unde.explain("PM-011", g).thresholds == []  # no rates given: nothing can be said
    with_one = unde.explain("PM-011").watch
    assert any("final I1" in w for w in with_one)


def test_one_initial_node_gives_the_single_contagion_model() -> None:
    g = unde.graphs.erdos_renyi(150, 6.0, seed=2)
    params = {"beta1": 0.4, "beta2": 5.0, "mu1": 1.0, "mu2": 1.0}
    a, b, c = (unde.simulate("PM-011", g, params, initial=[0], seed=s, max_time=20.0) for s in (4, 4, 5))
    assert a.scalars == b.scalars and a.scalars != c.scalars
    assert a.scalars["final_I2"] == 0 and np.all(np.asarray(a.series["I2"]) == 0)
