"""The limit-cycle oscillators with all-to-all coupling (PM-061) through the web
service, their input checks, and the two models of the same work package that
are blocked (PM-059, PM-183)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines.e4_ode import SYSTEMS
from unde.models import BLOCKED, get, implemented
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


_SERIES = ["R", "X", "Y", "mean_amplitude", "max_amplitude", "max_speed"]

# request fields, a bad parameter set and the message it must give, a scalar that must be positive
CASES: list[tuple[dict[str, Any], dict[str, Any], str, str]] = [
    ({"params": {"oscillators": 60}, "max_time": 20.0}, {"oscillators": 1}, "oscillators must be >= 2",
     "late_mean_R"),
    ({"params": {"oscillators": 50, "coupling": 0.6, "width": 0.9, "frequencies": "lorentzian",
                 "start": "circle"}, "max_time": 10.0},
     {"coupling": 1.2}, "needs a coupling below 1", "final_mean_amplitude"),
    ({"params": {"oscillators": 40, "coupling": 1.4, "width": 0.5, "frequencies": "gaussian",
                 "start": "aligned"}, "max_time": 10.0},
     {"oscillators": 20.5}, "must be a whole number", "final_R"),
    ({"params": {"oscillators": 40, "coupling": 1.0, "width": 0.75, "frequencies": "triangle"},
      "max_time": 10.0}, {"oscillators": 200000}, "must be from 2 to 100000", "final_max_speed"),
]


@pytest.mark.parametrize(("fields", "bad_params", "message", "scalar"), CASES,
                         ids=[f"PM-061-{i}" for i in range(len(CASES))])
def test_batch18_oscillators3_model_through_the_service(client: TestClient, fields: dict[str, Any],
                                                        bad_params: dict[str, Any], message: str,
                                                        scalar: str) -> None:
    model = "PM-061"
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
    bad = client.post("/api/experiments/check",
                      json={**body, "params": {**body["params"], **bad_params}}).json()
    assert not bad["ok"] and message in " ".join(bad["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert "time limit" in " ".join(told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == _SERIES and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]
    assert done["scalars"][scalar] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_oscillators3_spec_is_complete() -> None:
    model = "PM-061"
    spec = get(model)
    assert spec in implemented() and spec.name == "Stuart–Landau oscillators (all-to-all)"
    assert spec.engine == unde.load_registry().get(model).engine == "E4" and spec.substrates == ("none",)
    assert spec.rule.kind == "ode" and "stuart-landau" in SYSTEMS
    assert SYSTEMS["stuart-landau"].substrate == "none"
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin == "source" and p.default_reason for p in spec.params)
    assert spec.source.registry_source == unde.load_registry().get(model).source and spec.source.read == "full"
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    text = str(unde.explain(model))
    assert "How it works" in text and "On this network" in text and "time limit" in text


@pytest.mark.parametrize("model", ["PM-059", "PM-183"])
def test_oscillators3_blocked_models(model: str) -> None:
    assert model in BLOCKED and "no substitute approved" in BLOCKED[model]
    assert all(spec.id != model for spec in implemented())
    with pytest.raises(KeyError):
        get(model)


def test_stuart_landau_inputs_and_outputs() -> None:
    small = {"oscillators": 30}
    for bad, message in (({"oscillators": 1}, "oscillators must be"),
                         ({"oscillators": 2.5}, "oscillators must be a whole number"),
                         ({"oscillators": 200_000}, "oscillators must be from 2 to"),
                         ({"coupling": -0.1}, "coupling must be >= 0"),
                         ({"width": -1.0}, "width must be >= 0"),
                         ({"frequencies": "bimodal"}, "frequencies"),
                         ({"start": "circle", "coupling": 1.0}, "needs a coupling below 1")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-061", max_time=1.0, **{**small, **bad})
    with pytest.raises(ValueError, match="30 real parts, then the 30 imaginary parts"):
        simulate("PM-061", initial=[0.1] * 30, max_time=1.0, **small)

    a, again, other = (simulate("PM-061", max_time=5.0, seed=s, **small) for s in (1, 1, 2))
    assert list(a.series) == _SERIES and a.stop_reason == "time-limit"
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
    assert not np.array_equal(a.events["x"], other.events["x"])  # another start
    assert np.array_equal(a.events["natural_frequency"], other.events["natural_frequency"])  # same frequencies
    ev = a.events
    assert set(ev) == {"natural_frequency", "x", "y", "amplitude", "phase", "speed"}
    assert all(v.shape == (30,) for v in ev.values())
    assert np.allclose(ev["amplitude"] * np.exp(1j * ev["phase"]), ev["x"] + 1j * ev["y"])
    assert a.series["R"][-1] == pytest.approx(math.hypot(ev["x"].mean(), ev["y"].mean()))
    assert a.series["R"][-1] == pytest.approx(math.hypot(a.series["X"][-1], a.series["Y"][-1]))
    assert a.series["max_amplitude"][-1] == pytest.approx(ev["amplitude"].max())
    assert a.series["max_speed"][-1] == pytest.approx(ev["speed"].max())
    assert a.scalars["late_min_R"] <= a.scalars["late_mean_R"] <= a.scalars["late_max_R"]

    # the start 'aligned' is the same whatever the seed; given values are used as they are
    one, two = (simulate("PM-061", max_time=2.0, seed=s, start="aligned", **small) for s in (1, 2))
    assert np.array_equal(one.series["R"], two.series["R"]) and one.series["R"][0] == 1.0
    given = simulate("PM-061", initial=[0.5] * 30 + [-0.25] * 30, max_time=1e-9, **small)
    assert given.series["X"][0] == pytest.approx(0.5) and given.series["Y"][0] == pytest.approx(-0.25)
    # identical oscillators (zero width) all fall onto one point of the unit circle
    same = simulate("PM-061", max_time=60.0, width=0.0, **small)
    assert same.scalars["final_R"] == pytest.approx(1.0, abs=1e-8)
    assert same.scalars["final_max_speed"] == pytest.approx(0.0, abs=1e-8)
    # without coupling the centroid of regularly spaced frequencies is not locked to anything
    free = simulate("PM-061", max_time=30.0, coupling=0.0, **small)
    assert free.events["amplitude"] == pytest.approx(np.ones(30), abs=1e-8)


def test_stuart_landau_work_ceiling_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The solver's steps shorten with the fastest frequency, so the work is counted and capped."""
    from unde.engines import e4_oscillators3

    usual = simulate("PM-061", max_time=20.0, oscillators=50)
    assert usual.stop_reason == "time-limit" and usual.scalars["oscillator_updates"] % 50 == 0
    assert 50 * 200 < usual.scalars["oscillator_updates"] < e4_oscillators3.MAX_WORK
    monkeypatch.setattr(e4_oscillators3, "MAX_WORK", usual.scalars["oscillator_updates"] // 2)
    cut = simulate("PM-061", max_time=20.0, oscillators=50)
    assert cut.stop_reason == "size-limit" and 0 < cut.scalars["duration"] < 20.0
    assert cut.scalars["oscillator_updates"] >= e4_oscillators3.MAX_WORK
    assert cut.t[-1] == cut.scalars["duration"] and cut.t.size < 201
    # the faster the outermost oscillators, the more work for the same time
    monkeypatch.undo()
    slow = simulate("PM-061", max_time=400.0, oscillators=50, frequencies="uniform", width=1.0)
    fast = simulate("PM-061", max_time=400.0, oscillators=50, frequencies="lorentzian", width=1.0)
    assert fast.scalars["oscillator_updates"] > 2 * slow.scalars["oscillator_updates"]


def test_stuart_landau_closed_forms_reject_bad_input() -> None:
    a = unde.analytic
    with pytest.raises(ValueError, match="frequencies must be one of"):
        a.stuart_landau_frequencies("bimodal", 10, 1.0)
    with pytest.raises(ValueError, match="at least two"):
        a.stuart_landau_frequencies("uniform", 1, 1.0)
    with pytest.raises(ValueError, match="above 1"):
        a.stuart_landau_death_width(1.0, "uniform")
    with pytest.raises(ValueError, match="between 0 and 1"):
        a.stuart_landau_incoherence_width(1.0, "uniform")
    with pytest.raises(ValueError, match="uniform and triangle"):
        a.stuart_landau_locking_width(0.5, "gaussian")
    assert a.stuart_landau_frequencies("uniform", 3, 2.0) == pytest.approx([-math.pi, 0.0, math.pi])
    assert a.stuart_landau_frequencies("triangle", 3, 1.0) == pytest.approx([-math.pi, 0.0, math.pi])
    # no locked state when the frequencies are far too wide for the coupling
    wide = a.stuart_landau_frequencies("uniform", 50, 2.0)
    assert a.stuart_landau_locked_state(wide, 0.5) is None
    assert a.stuart_landau_locked_state(wide, 0.0) is None
