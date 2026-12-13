"""The neural differential-equation models of batch 7 (Wilson-Cowan,
Morris-Lecar, Hodgkin-Huxley) through the web service, and their input checks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import simulate
from unde.api.app import create_app
from unde.substrates import complete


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


# model, request fields, series expected
CASES: list[tuple[str, dict[str, Any], list[str]]] = [
    ("PM-072", {"params": {}, "max_time": 400.0}, ["E", "I", "E_minus_I"]),
    ("PM-072", {"params": {"P": 0.0, "c1": 12.0, "c2": 4.0, "c3": 13.0, "c4": 11.0, "a_e": 1.2,
                           "theta_e": 2.8, "a_i": 1.0, "theta_i": 4.0},
                "initial": {"mode": "values", "values": [0.3, 0.1]}, "max_time": 100.0},
     ["E", "I", "E_minus_I"]),
    ("PM-187", {"params": {}, "max_time": 600.0}, ["V", "M", "N"]),
    ("PM-187", {"params": {"calcium_activation": "dynamic", "g_Ca": 6.0, "g_K": 12.0, "lambda_M": 1.0,
                           "lambda_N": 0.1, "V1": 0.0, "V3": 10.0, "V4": 10.0, "current": 50.0},
                "max_time": 300.0}, ["V", "M", "N"]),
    ("PM-069", {"params": {}, "max_time": 25.0}, ["depolarisation", "m", "h", "n", "conductance"]),
    ("PM-069", {"params": {"initial_depolarisation": -30.0, "initial_gates": "initial-potential"},
                "max_time": 25.0}, ["depolarisation", "m", "h", "n", "conductance"]),
]


@pytest.mark.parametrize(("model", "fields", "series"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch7_neural_model_through_the_service(client: TestClient, model: str,
                                                 fields: dict[str, Any], series: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


@pytest.mark.parametrize("model", ["PM-072", "PM-187", "PM-069"])
def test_neural_models_run_without_a_network_only(model: str) -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    # no randomness: every realisation is the same
    a, b = simulate(model, max_time=5.0, seed=1), simulate(model, max_time=5.0, seed=2)
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])


def test_wilson_cowan_inputs() -> None:
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-072", initial=[0.1], max_time=1.0)
    with pytest.raises(ValueError, match="must be positive"):
        simulate("PM-072", tau_e=0.0, max_time=1.0)
    r = simulate("PM-072", initial=[0.2, 0.1], max_time=1.0)
    assert (r.series["E"][0], r.series["I"][0]) == (0.2, 0.1)
    assert r.series["E_minus_I"][0] == pytest.approx(0.1)
    # the default start is the resting state E = I = 0 (source, p. 10)
    r = simulate("PM-072", max_time=1.0)
    assert (r.series["E"][0], r.series["I"][0]) == (0.0, 0.0)
    # a run that settles reports no cycle
    r = simulate("PM-072", P=0.0, max_time=400.0)
    assert r.scalars["cycle_size_E"] == 0.0 and math.isnan(r.scalars["cycle_period"])
    assert "limit cycle" in " ".join(unde.explain("PM-072").thresholds)


def test_morris_lecar_inputs() -> None:
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-187", initial=[0.0], max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-187", calcium_activation="dynamic", initial=[0.0, 0.5], max_time=1.0)
    with pytest.raises(ValueError, match="must be positive"):
        simulate("PM-187", C=0.0, max_time=1.0)
    r = simulate("PM-187", initial=[-20.0, 0.3], max_time=1.0)
    assert (r.series["V"][0], r.series["N"][0]) == (-20.0, 0.3)
    r = simulate("PM-187", calcium_activation="dynamic", initial=[-20.0, 0.2, 0.3], max_time=1.0)
    assert (r.series["V"][0], r.series["M"][0], r.series["N"][0]) == (-20.0, 0.2, 0.3)
    # the default start: the given potential, channels at their steady state for it
    r = simulate("PM-187", initial_potential=-1.0, max_time=1.0)
    assert r.series["V"][0] == -1.0 and r.series["N"][0] == pytest.approx(0.5)
    assert "unstable" in " ".join(unde.explain("PM-187").thresholds)
    assert "stable" in " ".join(unde.explain("PM-187", current=100.0).thresholds)


def test_hodgkin_huxley_inputs() -> None:
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-069", initial=[0.0, 0.1, 0.5], max_time=1.0)
    with pytest.raises(ValueError, match="must be positive"):
        simulate("PM-069", C_M=0.0, max_time=1.0)
    r = simulate("PM-069", initial=[-40.0, 0.1, 0.5, 0.4], max_time=1.0)
    assert [r.series[k][0] for k in ("depolarisation", "m", "h", "n")] == [40.0, 0.1, 0.5, 0.4]
    # the shock moves the potential and leaves the gates at their resting values
    a, b = simulate("PM-069", max_time=1.0), simulate("PM-069", initial_depolarisation=0.0, max_time=1.0)
    assert a.series["depolarisation"][0] == 15.0 and b.series["depolarisation"][0] == 0.0
    assert all(a.series[k][0] == b.series[k][0] for k in ("m", "h", "n"))
    held = simulate("PM-069", initial_gates="initial-potential", max_time=1.0)
    assert held.series["m"][0] > a.series["m"][0] and held.series["h"][0] < a.series["h"][0]
    assert unde.explain("PM-069").thresholds
