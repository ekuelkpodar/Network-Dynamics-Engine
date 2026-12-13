"""Cucker-Smale flocking (PM-118) and the burglary model of repeat
victimization (PM-261) through the web service and the Python interface:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble.  The Couzin zonal model (PM-119) is blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import ensemble, simulate
from unde.api.app import create_app
from unde.engines import engine_for
from unde.engines.e12_agent import MODELS, AgentEngine
from unde.models import BLOCKED
from unde.substrates import complete, generators, star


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


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    body: dict[str, Any] = {"generator": "lattice", "args": {"shape": [12, 12], "periodic": True}}
    if which == "ring":
        body = {"generator": "ring", "args": {"n": 30}}
    r = client.post("/api/networks", json=body)
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


_FLOCK = ["velocity spread", "position spread", "largest distance"]
_BURGLARY = ["burglars", "burglaries", "mean dynamic attractiveness", "largest dynamic attractiveness",
             "hotspot share"]

# model, network, request fields, series expected, stop reason expected
CASES: list[tuple[str, str, dict[str, Any], list[str], str]] = [
    ("PM-118", "none", {"params": {}, "initial": {"mode": "random", "count": 30}, "max_steps": 120},
     _FLOCK, "step-limit"),
    ("PM-118", "none", {"params": {"time": "discrete", "K": 0.004, "beta": 0.4, "time_step": 0.5},
                        "initial": {"mode": "random", "count": 20}, "max_steps": 80},
     _FLOCK, "step-limit"),
    ("PM-261", "lattice", {"params": {}, "max_steps": 40}, _BURGLARY, "step-limit"),
    ("PM-261", "ring", {"params": {"eta": 0.2, "theta": 5.6, "Gamma": 0.002, "steps_per_record": 20},
                        "max_steps": 60}, _BURGLARY, "step-limit"),
]


@pytest.mark.parametrize(("model", "network", "fields", "series", "stop"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch15_swarm_model_through_the_service(
        client: TestClient, model: str, network: str, fields: dict[str, Any], series: list[str],
        stop: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Step" and not spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["source"]["read"] == "full"
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])
    assert spec["substrates"] == (["none"] if model == "PM-118" else ["static"])

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert any(h["level"] == "info" for h in checked["hints"]), checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == "Step"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == stop and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_blocked_model_is_reported_as_blocked(client: TestClient) -> None:
    detail = client.get("/api/models/PM-119")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] == "blocked"
    assert "18.D.2" in BLOCKED["PM-119"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-119")


def test_checks_refuse_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    assert "positive" in errors({"model": "PM-118", "params": {"K": 0.0}})
    assert "must be one of" in errors({"model": "PM-118", "params": {"time": "sometimes"}})
    assert "network" in errors({"model": "PM-261"})
    lattice = _network(client, "lattice")
    assert "below 1" in errors({"model": "PM-261", "network_id": lattice, "params": {"omega": 200.0}})
    assert "whole number" in errors({"model": "PM-261", "network_id": lattice,
                                     "params": {"steps_per_record": 2.5}})
    assert "static attractiveness" in errors({"model": "PM-261", "network_id": lattice,
                                            "params": {"A0": 0.0}})
    r = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 30, "mean_degree": 4.0},
                                           "seed": 2})
    assert "same number of neighbours" in errors({"model": "PM-261", "network_id": r.json()["id"]})


def test_specs_are_complete() -> None:
    for model in ("PM-118", "PM-261"):
        spec = unde.models.get(model)
        assert spec.verification and spec.source.read == "full" and not spec.source.substitute
        assert spec.analytic and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default is not None and p.default_reason
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, AgentEngine)
    assert {"cucker-smale", "burglary"} <= set(MODELS)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-118", complete(3), max_steps=2)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-261")


def test_flocking_run_details() -> None:
    a = simulate("PM-118", initial=15, seed=3, max_steps=60)
    b = simulate("PM-118", initial=15, seed=3, max_steps=60)
    c = simulate("PM-118", initial=15, seed=4, max_steps=60)
    assert np.array_equal(a.node["x"], b.node["x"]) and not np.array_equal(a.node["x"], c.node["x"])
    assert a.scalars["n_birds"] == 15 and a.scalars["time"] == pytest.approx(0.6)
    assert a.scalars["velocity_spread"] < a.scalars["initial_velocity_spread"]
    # the start: coordinates within start_spread / 2 of zero, velocity components within start_speed
    start = simulate("PM-118", initial=40, seed=1, max_steps=1, time_step=1e-9, start_spread=6.0,
                     start_speed=0.5)
    for key in ("x", "y", "z"):
        assert -3.0 <= start.node[key].min() < -2.0 and 2.0 < start.node[key].max() <= 3.0
        assert np.abs(start.node["v" + key]).max() <= 0.5
    with pytest.raises(ValueError, match="two equal parts"):
        simulate("PM-118", initial=[0.0, 1.0, 0.0, 0.0], max_steps=1)
    with pytest.raises(ValueError, match="at least two"):
        simulate("PM-118", initial=1, max_steps=1)
    # a step too long for the number of birds is refused, with the longest stable step
    with pytest.raises(ValueError, match="too long for 300 birds"):
        simulate("PM-118", initial=300, max_steps=1)
    assert simulate("PM-118", initial=300, max_steps=1, time_step=0.004).scalars["steps"] == 1
    # the map with a coupling far above the limit of Theorem 3 ends with the size limit
    wild = simulate("PM-118", initial=6, seed=2, time="discrete", K=40.0, beta=0.0, max_steps=500)
    assert wild.stop_reason == "size-limit" and wild.scalars["steps"] < 500
    assert np.all(np.isfinite(wild.series["velocity spread"]))
    out = ensemble("PM-118", n=3, initial=10, seed=2, max_steps=30)
    assert out.scalars["velocity_spread"].shape == (3,)


def test_burglary_run_details() -> None:
    g = generators.lattice((10, 10), periodic=True)
    a = simulate("PM-261", g, seed=3, max_steps=20)
    b = simulate("PM-261", g, seed=3, max_steps=20)
    c = simulate("PM-261", g, seed=4, max_steps=20)
    assert np.array_equal(a.node["attractiveness"], b.node["attractiveness"])
    assert not np.array_equal(a.node["attractiveness"], c.node["attractiveness"])
    assert a.scalars["n_houses"] == 100 and a.scalars["time"] == pytest.approx(20.0)
    assert a.node["burglaries"].sum() == a.scalars["burglaries"] == a.series["burglaries"].sum()
    assert a.node["burglars"].sum() == a.scalars["burglars"] == a.series["burglars"][-1]
    assert np.all(a.node["attractiveness"] > 1.0 / 30.0)
    # the start: every house at the equilibrium attractiveness
    assert a.series["mean dynamic attractiveness"][0] == pytest.approx(0.56 * 0.019 * 15)
    assert a.series["largest dynamic attractiveness"][0] == pytest.approx(0.56 * 0.019 * 15)
    assert a.series["hotspot share"][0] == 0.0
    # no burglaries without burglars: the attractiveness only decays
    quiet = simulate("PM-261", g, seed=1, Gamma=0.0, max_steps=5)
    assert quiet.scalars["burglaries"] == 0 and quiet.scalars["burglars"] == 0
    # any network whose nodes all have the same number of links will do; others are refused
    assert simulate("PM-261", complete(6), seed=1, max_steps=3).scalars["n_houses"] == 6
    with pytest.raises(ValueError, match="same number of neighbours"):
        simulate("PM-261", star(5), max_steps=3)
    with pytest.raises(ValueError, match="same number of neighbours"):
        simulate("PM-261", generators.lattice((4, 4), periodic=False), max_steps=3)
    out = ensemble("PM-261", g, n=3, seed=2, max_steps=10)
    assert out.scalars["burglars"].shape == (3,)
