"""The repressilator (PM-068) and the synfire chain (PM-240) through the web
service, their input checks, and the model of the package that is blocked
(PM-307)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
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


_GENES = ["m_lacI", "m_tetR", "m_cI", "p_lacI", "p_tetR", "p_cI"]
_CHAIN = ["spikes", "mean_potential", "front_group"]

# model, request fields, series expected, a bad parameter and the error it gives, a scalar that is positive
CASES: list[tuple[str, dict[str, Any], list[str], dict[str, Any], str, str]] = [
    ("PM-068", {"params": {}, "max_time": 200.0}, _GENES, {"beta": 0.0}, "beta", "period"),
    ("PM-068", {"params": {"alpha": 2.0, "alpha0": 0.1, "beta": 1.0, "hill": 3.0,
                           "initial_protein": [0.5, 2.0, 0.0]}, "max_time": 60.0}, _GENES,
     {"initial_mrna": [1.0, 2.0]}, "three values", "last_peak_p_lacI"),
    ("PM-240", {"params": {}, "max_time": 90.0}, _CHAIN, {"threshold": -80.0},
     "threshold must be above", "propagated"),
    ("PM-240", {"params": {"group_size": 40, "groups": 4, "packet_spikes": 40, "psp_amplitude": 0.4,
                           "packet_dispersion": 1.0}, "max_time": 50.0}, _CHAIN,
     {"group_size": 10.5}, "whole number", "last_volley_spikes"),
]


@pytest.mark.parametrize(("model", "fields", "series", "wrong", "message", "positive"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch16_circuits_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                                    series: list[str], wrong: dict[str, Any],
                                                    message: str, positive: str) -> None:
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
                      json={**body, "params": {**body["params"], **wrong}}).json()
    assert not bad["ok"] and message in " ".join(bad["errors"]).lower()

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert "max_time" in " ".join(told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]
    assert done["scalars"][positive] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_blocked_model_of_the_package(client: TestClient) -> None:
    assert "PM-307" in BLOCKED and "PM-307" not in {s.id for s in implemented()}
    assert "Supporting Online Material" in BLOCKED["PM-307"]
    detail = client.get("/api/models/PM-307")
    assert detail.status_code == 200 and detail.json()["state"] == "blocked"


@pytest.mark.parametrize("model", ["PM-068", "PM-240"])
def test_circuits_specs_are_complete(model: str) -> None:
    spec = get(model)
    assert spec.engine == "E4" and spec.substrates == ("none",)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    text = str(unde.explain(model))
    assert "How it works" in text and "On this network" in text


def test_repressilator_inputs_and_outputs() -> None:
    for bad, message in (({"alpha": -1.0}, "alpha must be >= 0"),
                         ({"beta": 0.0}, "beta and hill must be positive"),
                         ({"hill": 0.0}, "beta and hill must be positive"),
                         ({"initial_protein": [1.0, 2.0]}, "initial_protein needs three values"),
                         ({"initial_mrna": [1.0, -2.0, 0.0]}, "initial_mrna needs three values")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-068", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="three mRNA levels"):
        simulate("PM-068", initial=[1.0, 2.0], max_time=1.0)
    a, b = simulate("PM-068", max_time=100.0, seed=1), simulate("PM-068", max_time=100.0, seed=2)
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])  # no randomness
    assert a.series["p_lacI"][0] == 1.0 and a.series["m_lacI"][0] == 0.0 and a.series["p_cI"][0] == 0.0
    assert a.scalars["period"] > 0 and a.scalars["maxima_p_lacI"] >= 2
    # equal levels stay equal and go to the steady state, even though it is unstable
    same = simulate("PM-068", max_time=200.0, initial_protein=[2.0, 2.0, 2.0])
    level = unde.analytic.repressilator_steady_state(*(get("PM-068").params[i].default for i in (0, 1, 3)))
    assert same.series["p_lacI"][-1] == pytest.approx(level, rel=1e-6)
    assert np.allclose(same.series["p_lacI"], same.series["p_cI"], rtol=1e-9)
    # a run too short for two maxima reports no period
    assert simulate("PM-068", max_time=5.0).scalars["period"] == 0.0
    said = " ".join(unde.explain("PM-068").thresholds)
    assert "unstable" in said and "6.021" in said
    assert "is stable" in " ".join(unde.explain("PM-068", alpha=2.0).thresholds)
    assert "at or below −2" in " ".join(unde.explain("PM-068", alpha=1e4, hill=2.1).thresholds)


def test_synfire_chain_inputs_and_outputs() -> None:
    for bad, message in (({"group_size": 0}, "group_size must be >= 1"),
                         ({"group_size": 2.5}, "group_size must be a whole number"),
                         ({"group_size": 5000, "groups": 5}, "at most 20000"),
                         ({"packet_spikes": 1.5}, "packet_spikes must be a whole number"),
                         ({"time_step": 0.0}, "membrane_time and time_step must be positive"),
                         ({"threshold": -70.0}, "threshold must be above"),
                         ({"reset_potential": -50.0}, "reset_potential must be below"),
                         ({"delay": 0.01}, "delay must be at least one time_step"),
                         ({"psp_time_to_peak": 60.0}, "psp_time_to_peak"),
                         ({"volley_window": 0.0}, "volley_window must be positive")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-240", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="started by the pulse packet"):
        simulate("PM-240", initial=[0.0] * 1000, max_time=1.0)
    a, b = simulate("PM-240", max_time=80.0, seed=1), simulate("PM-240", max_time=80.0, seed=1)
    other = simulate("PM-240", max_time=80.0, seed=2)
    assert np.array_equal(a.events["spike_time"], b.events["spike_time"])
    assert not np.array_equal(a.events["spike_time"], other.events["spike_time"])
    ev = a.events
    assert ev["group"].tolist() == list(range(1, 11)) and ev["volley_spikes"].shape == (10,)
    assert ev["spike_time"].shape == ev["spike_neuron"].shape == ev["spike_group"].shape
    assert np.array_equal(ev["spike_group"], ev["spike_neuron"] // 100 + 1)
    assert np.all(np.diff(ev["spike_time"]) >= 0) and ev["spike_time"].min() > 0
    assert ev["packet_time"].tolist() == [10.0] * 50 and ev["potential"].shape == (1000,)
    assert a.series["spikes"].sum() == ev["spike_time"].size
    assert a.scalars["propagated"] == 1.0 and a.series["front_group"][-1] == 10.0
    assert np.all(np.diff(ev["volley_time"]) > 5.0)          # one delay plus the time to respond
    # no packet: background spikes only, no volley
    idle = simulate("PM-240", max_time=80.0, seed=1, packet_spikes=0)
    assert idle.scalars["propagated"] == 0.0 and 0 < idle.scalars["firing_rate"] < 10
    said = " ".join(unde.explain("PM-240").thresholds)
    assert "8.4 mV above rest" in said and "2.85 mV" in said and "8.54 ms" in said
