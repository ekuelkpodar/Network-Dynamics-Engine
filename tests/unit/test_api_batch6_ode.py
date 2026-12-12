"""The differential-equation models of batch 6 (swing equation, replicator
dynamics) through the web service, and their input checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import simulate
from unde.api.app import create_app
from unde.models.catalogue import BLOCKED
from unde.substrates import complete, path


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


#: generators and consumers alternate on a 6 x 5 lattice (15 of each)
_ALTERNATING = [1.0 if (i // 5 + i % 5) % 2 == 0 else -1.0 for i in range(30)]

# model, network, request fields, series expected
CASES: list[tuple[str, str, dict[str, Any], list[str]]] = [
    ("PM-117", "lattice", {"params": {"power": _ALTERNATING, "coupling": 4.0, "fault_node": 7,
                                      "fault_power": 3.0, "fault_start": 5.0},
                           "max_time": 40.0}, ["r", "frequency_spread", "power_received"]),
    ("PM-117", "lattice", {"params": {"power": _ALTERNATING, "coupling": 2.0, "start": "random"},
                           "max_time": 10.0}, ["r", "frequency_spread", "power_received"]),
    ("PM-053", "none", {"params": {}, "max_time": 30.0},
     ["share_1", "share_2", "share_3", "mean_fitness"]),
    ("PM-053", "none", {"params": {"payoff": [0.0, 3.0, 1.0, 2.0]},
                        "initial": {"mode": "values", "values": [0.9, 0.1]}, "max_time": 20.0},
     ["share_1", "share_2", "mean_fitness"]),
]


@pytest.mark.parametrize(("model", "network", "fields", "series"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch6_ode_model_through_the_service(client: TestClient, model: str, network: str,
                                              fields: dict[str, Any], series: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]

    body = {"model": model, "seed": 5, **fields}
    if network == "lattice":
        made = client.post("/api/networks", json={"generator": "lattice", "seed": 3,
                                                  "args": {"shape": [6, 5], "periodic": False}})
        assert made.status_code == 200, made.text
        body["network_id"] = made.json()["id"]
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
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


def test_fitzhugh_nagumo_is_blocked(client: TestClient) -> None:
    assert "PM-070" in BLOCKED
    detail = client.get("/api/models/PM-070").json()
    assert detail["spec"] is None and detail["state"] == "blocked" and detail["blocked_reason"]
    with pytest.raises(KeyError):
        simulate("PM-070", complete(4), max_time=1.0)


def test_swing_inputs() -> None:
    g = path(4)
    power = [1.0, -1.0, 1.0, -1.0]
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-117", g, power=power, coupling=3.0)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-117", g, coupling=3.0, max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-117", g, power=[1.0, -1.0], coupling=3.0, max_time=1.0)
    with pytest.raises(ValueError, match="fault_node"):
        simulate("PM-117", g, power=power, coupling=3.0, fault_node=4, max_time=1.0)
    with pytest.raises(ValueError, match="fault_node"):
        simulate("PM-117", g, power=power, coupling=3.0, fault_node=1.5, max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-117", g, power=power, coupling=3.0, initial=[0.0, 0.1, 0.2], max_time=1.0)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-117", power=1.0, coupling=3.0, max_time=1.0)
    with pytest.raises(ValueError, match="needs some damping"):
        simulate("PM-117", g, power=power, coupling=3.0, damping=0.0, max_time=1.0)
    # phases only: velocities start at 0; phases and velocities: both are used
    a = simulate("PM-117", g, power=power, coupling=3.0, initial=[0.0, 0.1, 0.2, 0.3], max_time=1e-9)
    assert np.max(np.abs(a.node["frequency"])) < 1e-6
    b = simulate("PM-117", g, power=power, coupling=3.0,
                 initial=[0.0, 0.1, 0.2, 0.3, 1.0, 2.0, 3.0, 4.0], max_time=1e-9)
    assert np.allclose(b.node["frequency"], [1.0, 2.0, 3.0, 4.0], atol=1e-6)
    # the locked start is the same in every realisation; a random start is not
    one = simulate("PM-117", g, power=power, coupling=3.0, max_time=2.0, seed=1)
    two = simulate("PM-117", g, power=power, coupling=3.0, max_time=2.0, seed=2)
    assert np.array_equal(one.node["phase"], two.node["phase"])
    one = simulate("PM-117", g, power=power, coupling=3.0, start="random", max_time=2.0, seed=1)
    two = simulate("PM-117", g, power=power, coupling=3.0, start="random", max_time=2.0, seed=2)
    again = simulate("PM-117", g, power=power, coupling=3.0, start="random", max_time=2.0, seed=1)
    assert not np.array_equal(one.node["phase"], two.node["phase"])
    assert np.array_equal(one.node["phase"], again.node["phase"])
    # a fault that begins after the end of the run changes nothing
    late = simulate("PM-117", g, power=power, coupling=3.0, fault_power=2.0, fault_start=5.0,
                    max_time=2.0)
    assert np.max(late.series["frequency_spread"]) < 1e-9
    text = " ".join(unde.explain("PM-117", g, power=power, coupling=0.4).thresholds)
    assert "cannot be in step" in text
    text = " ".join(unde.explain("PM-117", g, power=power, coupling=3.0).thresholds)
    assert "supply and demand balance" in text and "necessary" in text


def test_replicator_inputs() -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-053")
    with pytest.raises(ValueError, match="square matrix"):
        simulate("PM-053", payoff=[1.0, 2.0, 3.0], max_time=1.0)
    with pytest.raises(ValueError, match="square matrix"):
        simulate("PM-053", payoff=[1.0], max_time=1.0)
    with pytest.raises(ValueError, match="one value per strategy"):
        simulate("PM-053", initial=[0.5, 0.5], max_time=1.0)
    with pytest.raises(ValueError, match="add up to 1"):
        simulate("PM-053", initial=[0.5, 0.4, 0.3], max_time=1.0)
    with pytest.raises(ValueError, match="add up to 1"):
        simulate("PM-053", initial=[1.2, -0.2, 0.0], max_time=1.0)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-053", complete(3), max_time=1.0)
    # a strategy that is absent stays absent, and the others play the game without it
    r = simulate("PM-053", payoff=[0.0, 3.0, 9.0, 1.0, 2.0, 9.0, 9.0, 9.0, 9.0],
                 initial=[0.9, 0.1, 0.0], max_time=80.0)
    assert np.all(r.series["share_3"] == 0.0)
    # 2 x 2 game with rows (0, 3), (1, 2): the mix (1/2, 1/2) equalises the payoffs and attracts
    # (ds/dt = s (1 - s)(1 - 2 s): the distance shrinks as exp(-t/2), below 1e-15 by time 80)
    assert r.series["share_1"][-1] == pytest.approx(0.5, abs=1e-9)
    assert r.scalars["late_share_range"] < 1e-6 and r.scalars["smallest_final_share"] == 0.0
    # random starting mixes differ between realisations and are reproducible
    a, b = simulate("PM-053", max_time=1.0, seed=1), simulate("PM-053", max_time=1.0, seed=2)
    assert a.series["share_1"][0] != b.series["share_1"][0]
    assert a.series["share_1"][0] == simulate("PM-053", max_time=1.0, seed=1).series["share_1"][0]
    said = unde.explain("PM-053")
    assert "0.429, 0.314, 0.257" in " ".join(said.thresholds)
    assert "not an evolutionarily stable state" in " ".join(said.thresholds)
    assert "move away" in " ".join(unde.explain("PM-053", payoff=[2, 1, 5, 5, 4, 0, 1, 4, 3]).thresholds)
