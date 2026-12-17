"""The pulse-coupled oscillators (PM-062), the network of integrate-and-fire
neurons (PM-071) and the balanced network of two-state units (PM-219) through
the web service, and their input checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_ode import OdeEngine
from unde.models import get, implemented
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


_PULSE = ["groups", "largest_group", "fired"]
_LIF = ["rate_excitatory", "rate_inhibitory", "mean_potential"]
_BINARY = ["activity_excitatory", "activity_inhibitory", "input_excitatory", "input_inhibitory"]
_SMALL_LIF = {"n_excitatory": 400, "n_inhibitory": 100, "psp_amplitude": 0.5}
_SMALL_BINARY = {"n_excitatory": 300, "n_inhibitory": 300, "k_inputs": 30, "external_activity": 0.3}

# model, request fields, series expected, a bad parameter set and the message it must give, a scalar
CASES: list[tuple[str, dict[str, Any], list[str], dict[str, Any], str, str]] = [
    ("PM-062", {"params": {"oscillators": 20}, "max_time": 5.0}, _PULSE,
     {"drive": 1.0, "leak": 1.0}, "must be larger than leak", "period"),
    ("PM-062", {"params": {"oscillators": 12, "rise": "logarithmic", "pulse": 0.05}, "max_time": 5.0}, _PULSE,
     {"oscillators": 1}, "oscillators must be >= 2", "firings"),
    ("PM-071", {"params": _SMALL_LIF, "max_time": 100.0}, _LIF,
     {"connection_probability": 0.001}, "at least one excitatory connection", "spikes"),
    ("PM-071", {"params": {**_SMALL_LIF, "relative_inhibition": 6.0, "external_rate_ratio": 3.0},
                "max_time": 60.0}, _LIF, {"reset_potential": 25.0}, "must be below threshold",
     "mean_rate"),
    ("PM-219", {"params": _SMALL_BINARY, "max_time": 20.0}, _BINARY,
     {"k_inputs": 400}, "must be at most the size", "late_activity_excitatory"),
    ("PM-219", {"params": {**_SMALL_BINARY, "inhibitory_time": 0.5}, "max_time": 20.0}, _BINARY,
     {"n_excitatory": 150000, "n_inhibitory": 150000}, "number of units", "updates"),
]


@pytest.mark.parametrize(("model", "fields", "series", "bad_params", "message", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch17_neurons2_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                                    series: list[str], bad_params: dict[str, Any],
                                                    message: str, scalar: str) -> None:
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
    assert job["series_labels"] == series and job["time_label"] == "Time"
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


@pytest.mark.parametrize("model", ["PM-062", "PM-071", "PM-219"])
def test_neurons2_specs_are_complete(model: str) -> None:
    spec = get(model)
    assert spec in implemented()
    # the registry's code, run by the differential-equation engine registered under it
    assert spec.engine == unde.load_registry().get(model).engine != "E4" and spec.substrates == ("none",)
    engine = engine_for(spec.engine, spec.rule)
    assert isinstance(engine, OdeEngine) and engine is RULE_ENGINES[spec.engine, "ode"]
    assert engine.code == spec.engine and engine.needs_max_time
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    text = str(unde.explain(model))
    assert "How it works" in text and "On this network" in text and "time limit" in text


def test_pulse_coupled_inputs_and_outputs() -> None:
    for bad, message in (({"oscillators": 1}, "oscillators must be"),
                         ({"oscillators": 2.5}, "oscillators must be a whole number"),
                         ({"drive": 0.5}, "drive must be larger than leak"),
                         ({"rise": "logarithmic", "dissipation": 0.0}, "dissipation must be positive"),
                         ({"pulse": -0.1}, "pulse must be >= 0")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-062", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="one state x per oscillator"):
        simulate("PM-062", initial=[0.1, 0.2], max_time=1.0, oscillators=3)
    with pytest.raises(ValueError, match="from 0 to below 1"):
        simulate("PM-062", initial=[0.1, 1.0, 0.3], max_time=1.0, oscillators=3)
    a, again, other = (simulate("PM-062", max_time=3.0, seed=s, oscillators=30, pulse=0.01) for s in (1, 1, 2))
    assert list(a.series) == _PULSE
    assert a.series["groups"][0] == 30 and a.series["largest_group"][0] == pytest.approx(1 / 30)  # a share
    assert np.all(np.diff(a.series["groups"]) <= 0)  # groups only merge
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
    assert not np.array_equal(a.events["state"], other.events["state"])
    assert a.scalars["period"] == pytest.approx(unde.analytic.pulse_coupled_period(2.0, 1.0))
    # firings counts the times a group reaches the threshold, the series the oscillators that fire
    assert a.series["fired"].sum() >= a.scalars["firings"] > 0
    assert np.all((a.events["state"] >= 0) & (a.events["state"] < 1))
    # already together: one group from the start, firing once per period
    one = simulate("PM-062", initial=[0.25] * 5, max_time=10.0, oscillators=5)
    assert one.scalars["synchronized"] == 1 and one.scalars["synchronized_at"] == 0.0
    assert np.all(one.series["groups"] == 1)
    assert one.scalars["firings"] == int((10.0 + _time_already_run(0.25)) / one.scalars["period"])
    assert one.series["fired"].sum() == 5 * one.scalars["firings"]


def _time_already_run(state: float) -> float:
    """The time the default leaky oscillator (dx/dt = 2 - x) needs from 0 to ``state``."""
    return float(np.log(2.0 / (2.0 - state)))


def test_lif_network_inputs_and_outputs() -> None:
    small = {"n_excitatory": 200, "n_inhibitory": 50, "psp_amplitude": 0.5}
    for bad, message in (({"n_excitatory": 2.5}, "n_excitatory must be a whole number"),
                         ({"n_excitatory": 150000, "n_inhibitory": 150000}, "number of neurons"),
                         ({"connection_probability": 0.001}, "at least one excitatory connection"),
                         ({"connection_probability": 1.0}, "connection_probability is too large"),
                         ({"reset_potential": 20.0}, "reset_potential must be below threshold"),
                         ({"delay": 0.0}, "delay must be"),
                         ({"relative_inhibition": -1.0}, "relative_inhibition must be >= 0")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-071", max_time=10.0, **{**small, **bad})
    with pytest.raises(ValueError, match="one potential per neuron"):
        simulate("PM-071", initial=[0.0] * 10, max_time=10.0, **small)
    with pytest.raises(ValueError, match="one potential per neuron"):
        simulate("PM-071", initial=[25.0] * 250, max_time=10.0, **small)

    a, again, other = (simulate("PM-071", max_time=300.0, seed=s, **small) for s in (1, 1, 2))
    assert list(a.series) == _LIF
    assert a.series["mean_potential"][0] == 0.0 and a.series["rate_excitatory"][0] == 0.0
    assert a.series["mean_potential"].max() < 20.0
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
    assert not np.array_equal(a.events["spike_time"], other.events["spike_time"])  # a new network and new noise
    ev = a.events
    assert ev["inhibitory"].sum() == 50 and np.all(ev["inhibitory"][:200] == 0)
    assert ev["spike_time"].size == ev["spike_neuron"].size == ev["spikes"].sum() == a.scalars["spikes"] > 0
    assert np.all(np.diff(ev["spike_time"]) >= 0) and ev["spike_time"].max() <= 300
    assert np.all(ev["potential"] < 20.0)
    # the rows count every spike once
    counted = (200 * a.series["rate_excitatory"] + 50 * a.series["rate_inhibitory"]) * 0.001 * 1.5
    assert counted.sum() == pytest.approx(a.scalars["spikes"])
    # a run is the same events whatever its time limit: a shorter run is the start of a longer one
    short = simulate("PM-071", max_time=137.0, seed=1, **small)
    assert short.events["spike_time"].size > 100
    cut = ev["spike_time"] <= 137.0
    assert np.allclose(short.events["spike_time"], ev["spike_time"][cut], rtol=0, atol=1e-9)
    assert np.array_equal(short.events["spike_neuron"], ev["spike_neuron"][cut])


def test_balanced_network_inputs_and_outputs() -> None:
    small = {"n_excitatory": 200, "n_inhibitory": 200, "k_inputs": 20, "external_activity": 0.3}
    for bad, message in (({"k_inputs": 300}, "k_inputs must be at most"),
                         ({"n_excitatory": 2.5}, "n_excitatory must be a whole number"),
                         ({"n_excitatory": 150000, "n_inhibitory": 150000, "k_inputs": 10}, "number of units"),
                         ({"n_excitatory": 50000, "n_inhibitory": 50000, "k_inputs": 1000}, "links"),
                         ({"inhibitory_time": 0.0}, "inhibitory_time must be"),
                         ({"external_activity": 1.5}, "external_activity must be <= 1")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-219", max_time=5.0, **{**small, **bad})
    with pytest.raises(ValueError, match=r"0 \(quiescent\) or 1 \(active\)"):
        simulate("PM-219", initial=[0.0] * 10, max_time=5.0, **small)
    with pytest.raises(ValueError, match=r"0 \(quiescent\) or 1 \(active\)"):
        simulate("PM-219", initial=[0.5] * 400, max_time=5.0, **small)

    a, again, other = (simulate("PM-219", max_time=30.0, seed=s, **small) for s in (1, 1, 2))
    assert list(a.series) == _BINARY
    assert a.series["activity_excitatory"][0] == 0.0 and a.series["activity_inhibitory"][0] == 0.0
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
        assert not np.array_equal(a.series[name], other.series[name])
    ev = a.events
    assert ev["inhibitory"].sum() == 200 and np.all(ev["inhibitory"][:200] == 0)
    assert set(np.unique(ev["active"])) <= {0, 1}
    assert a.series["activity_excitatory"][-1] == pytest.approx(ev["active"][:200].mean())
    assert a.series["activity_inhibitory"][-1] == pytest.approx(ev["active"][200:].mean())
    assert np.all((ev["active_share"] >= 0) & (ev["active_share"] <= 1))
    # thresholds: uniform between theta sqrt(K) and (theta + D) sqrt(K)
    root = np.sqrt(20.0)
    assert np.all((ev["threshold"][:200] >= 1.0 * root) & (ev["threshold"][:200] <= 1.3 * root))
    assert np.all((ev["threshold"][200:] >= 0.8 * root) & (ev["threshold"][200:] <= 1.1 * root))
    # about K links from each population into each unit: 2 K (N_E + N_I) in all, binomial
    mean = 2 * 20 * 400
    assert abs(a.scalars["links"] - mean) < 5 * np.sqrt(mean)
    # one update per unit and unit of time for the excitatory, one per inhibitory_time for the others
    assert a.scalars["updates"] == round(30.0 * (200 + 200 / 0.9))
    # started with every unit active
    full = simulate("PM-219", initial=[1.0] * 400, max_time=30.0, seed=1, **small)
    assert full.series["activity_excitatory"][0] == 1.0
