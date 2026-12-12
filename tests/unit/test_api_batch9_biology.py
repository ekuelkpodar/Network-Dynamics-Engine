"""Ross-Macdonald (PM-163), the vaccination game (PM-265) and the kinase
cascade (PM-312) through the web service, and their input checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.models import get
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


_MOSQUITO = ["infected_humans", "infectious_mosquitoes", "inoculation_rate", "force_of_infection"]
_VACCINE = ["susceptible", "infectious", "infection_risk", "vaccination_incentive"]
_KINASE = ["MAPKKK_active", "MAPKK_active", "MAPK_active"]

# model, request fields, series expected
CASES: list[tuple[str, dict[str, Any], list[str]]] = [
    ("PM-163", {"params": {}, "max_time": 1825.0}, _MOSQUITO),
    ("PM-163", {"params": {"form": "anderson-may", "m": 2.0, "g": 0.1},
                "initial": {"mode": "values", "values": [0.1, 0.01]}, "max_time": 400.0}, _MOSQUITO),
    ("PM-265", {"params": {}, "max_time": 20000.0}, _VACCINE),
    ("PM-265", {"params": {"R0": 5.0, "f": 0.01, "uptake": "given", "p": 0.5},
                "initial": {"mode": "values", "values": [0.3, 0.001]}, "max_time": 2000.0}, _VACCINE),
    ("PM-312", {"params": {}, "max_time": 100000.0}, _KINASE),
    ("PM-312", {"params": {"E1_tot": 0.1, "Km": [300.0, 300.0, 60.0, 300.0, 300.0, 300.0, 300.0, 300.0,
                                                 300.0, 300.0], "kcat": [2.0]}, "max_time": 20000.0}, _KINASE),
]


@pytest.mark.parametrize(("model", "fields", "series"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch9_biology_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                                  series: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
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


@pytest.mark.parametrize("model", ["PM-163", "PM-265", "PM-312"])
def test_biology_specs_are_complete(model: str) -> None:
    spec = get(model)
    assert spec.engine == "E4" and spec.substrates == ("none",)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    a, b = simulate(model, max_time=50.0, seed=1), simulate(model, max_time=50.0, seed=2)
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])  # no randomness
    text = str(unde.explain(model))
    assert "How it works" in text and "On this network" in text


def test_ross_macdonald_inputs() -> None:
    with pytest.raises(ValueError, match="two shares"):
        simulate("PM-163", initial=[0.1], max_time=1.0)
    with pytest.raises(ValueError, match="two shares"):
        simulate("PM-163", initial=[0.1, 1.5], max_time=1.0)
    with pytest.raises(ValueError, match="death rate g must be positive"):
        simulate("PM-163", g=0.0, max_time=1.0)
    with pytest.raises(ValueError, match="form must be one of"):
        simulate("PM-163", form="ross", max_time=1.0)
    r = simulate("PM-163", max_time=10.0)
    assert r.series["infected_humans"][0] == 0.001 and r.series["infectious_mosquitoes"][0] == 0.0
    still = simulate("PM-163", x0=0.0, max_time=10.0)  # no infection: nothing happens
    assert np.ptp(still.series["infected_humans"]) == 0.0
    assert "is above 1" in " ".join(unde.explain("PM-163").thresholds)
    assert "dies out" in " ".join(unde.explain("PM-163", m=0.05).thresholds)
    assert "ignores the latent period" in " ".join(unde.explain("PM-163", form="aron-may").thresholds)
    # without recovery everyone ends up infected
    assert unde.analytic.ross_macdonald_endemic(0.5, 0.3, 0.5, 0.2, 0.1, 10.0, 0.0)[0] == 1.0


def test_vaccination_inputs() -> None:
    with pytest.raises(ValueError, match="two shares"):
        simulate("PM-265", initial=[0.7, 0.6], max_time=1.0)
    with pytest.raises(ValueError, match="two shares"):
        simulate("PM-265", initial=[0.5], max_time=1.0)
    with pytest.raises(ValueError, match="R0 and f must be positive"):
        simulate("PM-265", f=0.0, max_time=1.0)
    with pytest.raises(ValueError, match="give initial values"):
        simulate("PM-265", R0=0.9, max_time=1.0)  # no endemic state to start from
    low = simulate("PM-265", R0=0.9, initial=[0.9, 0.01], max_time=200.0)
    assert low.series["infectious"][-1] < 1e-6 and low.scalars["equilibrium_uptake"] == 0.0
    none = simulate("PM-265", initial=[0.5, 0.0], uptake="given", p=0.2, max_time=20000.0)
    assert max(none.series["infectious"]) == 0.0  # no infection at the start: none later
    assert none.series["susceptible"][-1] == pytest.approx(0.8, abs=1e-6)
    assert "Stable uptake of the game: 0.889" in " ".join(unde.explain("PM-265").thresholds)
    assert "nobody vaccinates" in " ".join(unde.explain("PM-265", r=0.95).thresholds)
    assert "eliminated" in " ".join(unde.explain("PM-265", uptake="given", p=0.95).thresholds)
    assert "not above 1" in " ".join(unde.explain("PM-265", R0=0.5).thresholds)


def test_kinase_inputs() -> None:
    with pytest.raises(ValueError, match="one number or one per reaction"):
        simulate("PM-312", Km=[300.0, 300.0], max_time=1.0)
    with pytest.raises(ValueError, match="Km must be positive"):
        simulate("PM-312", Km=[0.0], max_time=1.0)
    with pytest.raises(ValueError, match="22 non-negative"):
        simulate("PM-312", initial=[1.0] * 5, max_time=1.0)
    off = simulate("PM-312", E1_tot=0.0, max_time=100.0)  # no input: nothing is activated
    assert max(off.series["MAPK_active"]) == 0.0
    start = [0.0] * 22
    start[0], start[1], start[4] = 2.0, 1.0, 1.0  # KKK, E1 and E2 only
    one = simulate("PM-312", initial=start, max_time=50000.0)
    assert one.series["MAPKK_active"][-1] == 0.0 and 0 < one.series["MAPKKK_active"][-1] < 1
    assert one.events["concentration"].shape == (22,)
    assert "Hill coefficients 1.0, 1.7 and 4.9" in " ".join(unde.explain("PM-312").thresholds)
    assert "1.0, 1.7 and 4.9" not in " ".join(unde.explain("PM-312", KK_tot=600.0).thresholds)
