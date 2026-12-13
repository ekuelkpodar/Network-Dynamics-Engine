"""The network of spiking neurons (PM-121) and the SEIZ model (PM-165) through
the web service, their input checks, and the model of the package that is
blocked (PM-126)."""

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


_NEURONS = ["rate_excitatory", "rate_inhibitory", "mean_potential"]
_GROUPS = ["susceptible", "exposed", "infected", "skeptic"]

# model, request fields, series expected, a bad parameter set and the message it must give, a scalar
CASES: list[tuple[str, dict[str, Any], list[str], dict[str, Any], str, str]] = [
    ("PM-121", {"params": {"n_excitatory": 160, "n_inhibitory": 40}, "max_time": 400.0}, _NEURONS,
     {"n_excitatory": 0, "n_inhibitory": 0}, "number of neurons", "mean_rate"),
    ("PM-121", {"params": {"n_excitatory": 1, "n_inhibitory": 0, "excitatory_input": 0.0,
                           "heterogeneity": 0.0, "constant_input": 10.0}, "max_time": 200.0}, _NEURONS,
     {"n_excitatory": 2.5}, "whole number", "spikes"),
    ("PM-165", {"params": {}, "max_time": 30.0}, _GROUPS,
     {"susceptible_0": 0.0, "infected_0": 0.0, "skeptic_0": 0.0}, "must be positive", "exposed_ratio"),
    ("PM-165", {"params": {"contact_rate": 0.0, "skeptic_probability": 1.0}, "max_time": 30.0}, _GROUPS,
     {"adoption_probability": 1.5}, "adoption_probability must be <= 1", "population"),
]


@pytest.mark.parametrize(("model", "fields", "series", "bad_params", "message", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch15_bursts_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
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


@pytest.mark.parametrize("model", ["PM-121", "PM-165"])
def test_bursts_specs_are_complete(model: str) -> None:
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


def test_izhikevich_network_inputs_and_outputs() -> None:
    small = {"n_excitatory": 40, "n_inhibitory": 10}
    for bad, message in (({"n_excitatory": 0, "n_inhibitory": 0}, "number of neurons"),
                         ({"n_excitatory": 3000, "n_inhibitory": 1}, "number of neurons"),
                         ({"n_inhibitory": 0.5}, "n_inhibitory must be a whole number"),
                         ({"n_excitatory": -1}, "n_excitatory must be >= 0"),
                         ({"excitatory_weight": -0.1}, "excitatory_weight must be >= 0"),
                         ({"heterogeneity": 1.5}, "heterogeneity must be <= 1"),
                         ({"c_excitatory": 30.0}, "c_excitatory must be <= 29")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-121", max_time=10.0, **bad)
    with pytest.raises(ValueError, match="starts at -65 mV"):
        simulate("PM-121", initial=[0.0] * 50, max_time=10.0, **small)

    a, again, other = (simulate("PM-121", max_time=300.0, seed=s, **small) for s in (1, 1, 2))
    assert list(a.series) == ["rate_excitatory", "rate_inhibitory", "mean_potential"]
    assert a.series["mean_potential"][0] == -65.0 and a.series["rate_excitatory"][0] == 0.0
    assert a.series["mean_potential"].max() <= 30.0
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
    assert not np.array_equal(a.events["spike_time"], other.events["spike_time"])  # a new network and new noise
    ev = a.events
    assert ev["inhibitory"].sum() == 10 and np.all(ev["inhibitory"][:40] == 0)
    # the neurons drawn: the ranges of Section IV of the source
    assert np.all(ev["a"][:40] == 0.02) and np.all(ev["b"][:40] == 0.2)
    assert np.all((ev["c"][:40] >= -65) & (ev["c"][:40] <= -50)) and np.all((ev["d"][:40] >= 2) & (ev["d"][:40] <= 8))
    assert np.allclose(ev["d"][:40], 8 - 6 * (ev["c"][:40] + 65) / 15)  # the same r for c and d
    assert np.all((ev["a"][40:] >= 0.02) & (ev["a"][40:] <= 0.1)) and np.all(ev["c"][40:] == -65)
    assert np.allclose(ev["b"][40:], 0.25 - 0.05 * (ev["a"][40:] - 0.02) / 0.08) and np.all(ev["d"][40:] == 2)
    assert ev["spike_time"].size == ev["spike_neuron"].size == ev["spikes"].sum() == a.scalars["spikes"] > 0
    assert np.all(np.diff(ev["spike_time"]) >= 0) and ev["spike_time"].max() <= 300
    # all alike when heterogeneity is 0
    same = simulate("PM-121", max_time=10.0, heterogeneity=0.0, **small).events
    assert np.all(same["c"] == -65) and np.all(same["d"][:40] == 8) and np.all(same["a"][40:] == 0.02)
    # without input, without noise: nothing fires and every neuron goes to rest
    quiet = simulate("PM-121", max_time=2000.0, excitatory_input=0.0, inhibitory_input=0.0,
                     heterogeneity=0.0, **small)
    assert quiet.scalars["spikes"] == 0 and quiet.scalars["mean_rate"] == 0.0
    assert quiet.events["potential"][:40] == pytest.approx(unde.analytic.izhikevich_rest_potential(0.2), abs=1e-6)
    assert quiet.events["potential"][40:] == pytest.approx(unde.analytic.izhikevich_rest_potential(0.25), abs=1e-6)
    # a time limit that is not a multiple of 200 ms: every step is still counted once
    odd = simulate("PM-121", max_time=137.0, seed=1, **small)
    whole = simulate("PM-121", max_time=200.0, seed=1, **small)
    assert np.array_equal(odd.events["spike_time"], whole.events["spike_time"][whole.events["spike_time"] <= 137])
    counted = (40 * odd.series["rate_excitatory"] + 10 * odd.series["rate_inhibitory"]) * 0.001
    assert counted.sum() == pytest.approx(odd.scalars["spikes"])


def test_seiz_inputs() -> None:
    for bad, message in (({"contact_rate": -1.0}, "contact_rate must be >= 0"),
                         ({"skeptic_probability": 1.2}, "skeptic_probability must be <= 1"),
                         ({"susceptible_0": -5.0}, "susceptible_0 must be >= 0"),
                         ({"susceptible_0": 0.0, "infected_0": 0.0, "skeptic_0": 0.0}, "must be positive")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-165", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-165", initial=[1.0, 2.0], max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-165", initial=[10.0, 0.0, -1.0, 0.0], max_time=1.0)
    given = simulate("PM-165", initial=[980.0, 0.0, 10.0, 10.0], max_time=20.0)
    default = simulate("PM-165", max_time=20.0)
    for name in default.series:
        assert np.array_equal(given.series[name], default.series[name])
    assert default.series["susceptible"][0] == 980.0 and default.scalars["population"] == 1000.0
    assert default.scalars["exposed_ratio"] == pytest.approx((0.5 + 0.5) / 0.7)


def test_cascade_model_is_blocked_with_its_reason() -> None:
    assert "PM-126" in BLOCKED and "PM-126" not in {s.id for s in implemented()}
    assert "could not be read" in BLOCKED["PM-126"] and "18.F.2" in BLOCKED["PM-126"]
    with pytest.raises(KeyError):
        get("PM-126")
