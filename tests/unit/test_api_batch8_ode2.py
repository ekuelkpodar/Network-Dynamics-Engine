"""Gompertz's law (PM-026) and the Bouchaud-Mezard wealth model (PM-256)
through the web service, their input checks, and the blocked row PM-217."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import simulate
from unde.api.app import create_app
from unde.models import BLOCKED
from unde.substrates import complete, erdos_renyi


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


_WEALTH = ["mean_wealth", "Y2", "largest_share", "gini"]
_LIVING = ["living", "mortality", "deaths"]

# model, needs a network, request fields, series expected
CASES: list[tuple[str, bool, dict[str, Any], list[str]]] = [
    ("PM-026", False, {"params": {}, "max_time": 45.0}, _LIVING),
    ("PM-026", False, {"params": {"log_d": 2.0, "loglog_g": 0.3, "log_q": -0.05, "start_age": 0.0},
                       "initial": {"mode": "values", "values": [7.0]}, "max_time": 60.0}, _LIVING),
    ("PM-256", True, {"params": {}, "max_time": 100.0}, _WEALTH),
    ("PM-256", True, {"params": {"J": 0.05, "sigma": 1.0, "normalisation": "none", "dt": 0.02},
                      "max_time": 20.0}, _WEALTH),
]


@pytest.mark.parametrize(("model", "networked", "fields", "series"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch8_ode2_model_through_the_service(client: TestClient, model: str, networked: bool,
                                               fields: dict[str, Any], series: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if networked:
        made = client.post("/api/networks", json={"generator": "erdos_renyi",
                                                  "args": {"n": 200, "mean_degree": 4}, "seed": 3})
        assert made.status_code == 200, made.text
        body["network_id"] = made.json()["id"]
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                             if k in ("model", "params", "network_id")})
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


def test_active_rotators_are_blocked(client: TestClient) -> None:
    assert "PM-217" in BLOCKED and "could not be read" in BLOCKED["PM-217"]
    assert client.get("/api/models/PM-217").json()["state"] == "blocked"
    with pytest.raises(KeyError, match="not implemented"):
        simulate("PM-217", complete(3), max_time=1.0)


def test_gompertz_inputs() -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-026")
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-026", complete(3), max_time=1.0)
    with pytest.raises(ValueError, match="one positive number"):
        simulate("PM-026", initial=[1.0, 2.0], max_time=1.0)
    with pytest.raises(ValueError, match="one positive number"):
        simulate("PM-026", initial=[-1.0], max_time=1.0)
    a, b = simulate("PM-026", max_time=5.0, seed=1), simulate("PM-026", max_time=5.0, seed=2)
    assert np.array_equal(a.series["living"], b.series["living"])  # no randomness
    assert a.scalars["end_age"] == 20.0 and 0 < a.scalars["survival"] < 1
    still = simulate("PM-026", log_q=0.0, max_time=5.0)  # q = 1: nothing changes
    assert np.ptp(still.series["living"]) == 0.0
    assert "doubles every" in " ".join(unde.explain("PM-026").thresholds)
    assert "below 1" in " ".join(unde.explain("PM-026", log_q=-0.02).thresholds)


def test_wealth_inputs() -> None:
    g = erdos_renyi(60, 4.0, seed=2)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-256", g)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-256", max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-256", g, initial=[1.0, 2.0], max_time=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        simulate("PM-256", g, initial=[-1.0] + [1.0] * 59, max_time=1.0)
    with pytest.raises(ValueError, match="too long"):
        simulate("PM-256", g, sigma=2.0, max_time=1.0)  # 2 sigma^2 dt = 0.8
    with pytest.raises(ValueError, match="dt must be positive"):
        simulate("PM-256", g, dt=0.0, max_time=1.0)
    r = simulate("PM-256", g, max_time=10.0, seed=1)
    assert r.series["mean_wealth"][0] == 1.0 and r.series["Y2"][0] == pytest.approx(1 / 60)
    assert r.series["gini"][0] == pytest.approx(0.0, abs=1e-12)
    assert set(r.node) == {"wealth", "relative_wealth"} and np.all(r.node["wealth"] > 0)
    assert r.node["relative_wealth"].mean() == pytest.approx(1.0)
    assert not np.array_equal(r.node["wealth"], simulate("PM-256", g, max_time=10.0, seed=2).node["wealth"])
    # one node owning everything: Y2 = largest share = 1, Gini = 1 - 1/N
    start = [0.0] * 60
    start[7] = 5.0
    one = simulate("PM-256", g, initial=start, max_time=1e-6)
    assert one.series["Y2"][0] == 1.0 and one.series["largest_share"][0] == 1.0
    assert one.series["gini"][0] == pytest.approx(1 - 1 / 60)
    told = " ".join(unde.explain("PM-256", g).thresholds)
    assert "μ = 1 + J/σ² = 2" in told
    assert "no random returns" in " ".join(unde.explain("PM-256", g, sigma=0.0).thresholds)
