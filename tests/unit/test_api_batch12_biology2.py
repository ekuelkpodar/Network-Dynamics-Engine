"""The Epileptor (PM-221) and the integrodifference model of an invasion
(PM-323) through the web service: catalogue entry, check before the run,
explanation, a streamed single run to its end, and a small ensemble; then
what the models refuse.  PM-310 is listed as blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_dispersal import MAX_POINTS, extent
from unde.engines.e4_seizure import SOURCE_START, seizure_intervals
from unde.models.catalogue import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


SMALL = {"grid_points": 2049, "domain_length": 12.5}

# model, request fields
CASES: list[tuple[str, dict[str, Any]]] = [
    ("PM-221", {"max_time": 300.0}),
    ("PM-221", {"params": {"noise1": 0.0, "noise2": 0.0, "x0": -2.5}, "max_time": 200.0}),
    ("PM-221", {"params": {"dt": 0.1}, "max_time": 150.0,
                "initial": {"mode": "values", "values": [-1.5, -10.0, 3.0, -1.0, 0.0]}}),
    ("PM-323", {"params": SMALL}),
    ("PM-323", {"params": {**SMALL, "kernel": "laplace", "growth": "ricker"}, "max_steps": 8}),
    ("PM-323", {"params": {"grid_points": 4097, "domain_length": 1.0, "kernel": "laplace",
                           "growth": "allee-step", "start": "interval"}, "max_steps": 6}),
    ("PM-323", {"params": {**SMALL, "kernel": "cauchy", "growth": "linear"}, "max_steps": 5}),
]


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(CASES)])
def test_biology2_package_model_through_the_service(client: TestClient, model: str,
                                                    fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["rule"]["needs_max_time"] == (model == "PM-221")
    assert spec["substrates"] == ["none"]

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    if model == "PM-221":
        assert any("time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 3})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    # the differential equations have no end of their own
    bad = client.post("/api/experiments/check", json={"model": "PM-221"}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    for body in ({"model": "PM-221", "max_time": 100.0, "params": {"tau0": 0.0}},
                 {"model": "PM-221", "max_time": 100.0, "params": {"noise1": -1.0}},
                 {"model": "PM-221", "max_time": 100.0, "params": {"dt": 0.0}},
                 {"model": "PM-323", "params": {"grid_points": MAX_POINTS + 1}},
                 {"model": "PM-323", "params": {"grid_points": 100.5}},
                 {"model": "PM-323", "params": {"kernel": "uniform"}},
                 {"model": "PM-323", "params": {"growth": "logistic"}},
                 {"model": "PM-323", "params": {"root_alpha": 0.0}},
                 {"model": "PM-323", "params": {"domain_length": 0.0}},
                 {"model": "PM-323", "params": {"start": "interval", "initial_half_range": 30.0}},
                 {"model": "PM-323", "params": {"growth": "allee-step", "allee_threshold": 2.0}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_specs_are_complete_and_dispatched() -> None:
    seizure, invasion = models.get("PM-221"), models.get("PM-323")
    assert seizure.rule.kind == "ode" and seizure.rule.system == "epileptor"
    assert invasion.rule.kind == "integrodifference"
    assert engine_for(invasion.engine, invasion.rule) is RULE_ENGINES[("E4", "integrodifference")]
    for s in (seizure, invasion):
        assert s.verification and all(hasattr(unde.analytic, name) for name in s.analytic)
        for p in s.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason
    assert "PM-310" in BLOCKED and "PM-310" not in {s.id for s in models.catalogue.SPECS}
    with pytest.raises(KeyError, match="PM-310"):
        simulate("PM-310")


def test_epileptor_runs_are_reproducible_and_bounded() -> None:
    one = simulate("PM-221", seed=7, max_time=100.0)
    two = simulate("PM-221", seed=7, max_time=100.0)
    other = simulate("PM-221", seed=8, max_time=100.0)
    assert one.stop_reason == "time-limit" and one.t.size == 201
    assert all((one.series[k] == two.series[k]).all() for k in one.series)
    assert (one.series["x1"] != other.series["x1"]).any()
    # the source's initial values; the integral starts empty
    start = [one.series[k][0] for k in ("x1", "y1", "z", "x2", "y2")]
    assert start == list(SOURCE_START) and one.series["x1_running_mean"][0] == 0.0
    # noise on the two pairs only: z and the running mean stay smooth
    assert np.abs(np.diff(one.series["z"])).max() < 0.01
    with pytest.raises(ValueError, match="five numbers"):
        simulate("PM-221", initial=[0.5, 0.5], max_time=10.0)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-221")
    # a step so small that the run would never end is refused when it is reached
    with pytest.raises(ValueError, match="at most"):
        simulate("PM-221", dt=1e-7, max_time=1000.0)


def test_seizures_are_counted_with_hysteresis() -> None:
    t = np.arange(10.0)
    mean = np.array([0.0, -0.3, -0.8, -1.2, -1.4, -0.9, -0.4, -0.7, -1.1, -0.2])
    # above -0.5 starts one, below -1 ends it; -0.8 and -0.9 change nothing
    assert seizure_intervals(t, mean)[:2] == [(0.0, 3.0), (6.0, 8.0)]
    last = seizure_intervals(t, mean)[2]
    assert last[0] == 9.0 and np.isnan(last[1])
    assert seizure_intervals(t, mean, skip=5.0)[0] == (6.0, 8.0)


def test_invasion_runs_are_bounded_and_measured() -> None:
    run = simulate("PM-323", max_steps=6, **SMALL)
    again = simulate("PM-323", seed=9, max_steps=6, **SMALL)
    assert run.stop_reason == "step-limit" and run.scalars["generations"] == 6
    assert (run.series["extent"] == again.series["extent"]).all(), "no randomness"
    assert run.events["density"].size == 2049 and run.events["position"][1024] == 0.0
    assert run.scalars["kernel_mass_on_grid"] == pytest.approx(1.0, abs=0.02)
    # the population reaches the end of a short domain: the run stops there
    short = simulate("PM-323", grid_points=2049, domain_length=4.0, max_steps=50)
    assert short.stop_reason == "size-limit" and short.scalars["generations"] < 12
    assert short.scalars["final_extent"] == 2.0  # half the domain
    # linear growth without end stops before the numbers overflow
    grown = simulate("PM-323", growth="linear", kernel="normal", grid_points=101, domain_length=1e6,
                     extent_threshold=1e250, max_steps=500)
    assert grown.stop_reason == "size-limit" and np.isfinite(grown.scalars["final_peak_density"])
    # nothing below the Allee threshold: the population is gone after one generation
    gone = simulate("PM-323", growth="allee-step", start="point", source_strength=1e-6, **SMALL)
    assert gone.stop_reason == "absorbed" and gone.scalars["generations"] == 1
    with pytest.raises(ValueError, match="grid_points"):
        simulate("PM-323", grid_points=MAX_POINTS + 1)
    with pytest.raises(ValueError, match="parameters"):
        simulate("PM-323", initial=[1.0, 2.0], **SMALL)
    # the extent is read off by linear interpolation
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert extent(x, np.array([0.0, 0.5, 1.0, 0.5, 0.0]), 0.25) == pytest.approx(1.5)
    assert extent(x, np.array([0.0, 0.5, 0.1, 0.5, 0.0]), 0.25) == 0.0
    assert extent(x, np.ones(5), 0.25) == 2.0
