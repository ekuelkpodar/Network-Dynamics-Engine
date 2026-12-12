"""The Bouchaud trap model (PM-286), the Jain-Krishna autocatalytic network
(PM-210) and Tangled Nature (PM-209) through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end, and a
small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, e12_evolution, engine_for


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


# model, request fields
CASES: list[tuple[str, dict[str, Any]]] = [
    ("PM-286", {"max_time": 5000.0}),
    ("PM-286", {"params": {"x": 1.5, "states": 50, "t_w": 20.0}, "max_time": 200.0}),
    ("PM-210", {"params": {"s": 30, "m": 0.5}, "max_steps": 300}),
    ("PM-210", {"params": {"s": 20, "selection": "random"}, "max_steps": 100}),
    ("PM-209", {"max_steps": 40}),
    ("PM-209", {"params": {"L": 8, "mu": 0.05, "N0": 50, "c": 10.0}, "max_steps": 60}),
]


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(CASES)])
def test_evolution_package_model_through_the_service(client: TestClient, model: str,
                                                     fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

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

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    # the trap model has no end of its own
    bad = client.post("/api/experiments/check", json={"model": "PM-286"}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    net = client.post("/api/networks", json={"generator": "barabasi_albert", "args": {"n": 50, "m": 2},
                                             "seed": 3}).json()["id"]
    for body in ({"model": "PM-286", "max_time": 10.0, "params": {"states": 1}},
                 {"model": "PM-286", "max_time": 10.0, "params": {"x": 0.0}},
                 {"model": "PM-286", "max_time": 10.0, "params": {"t_w": -1.0}},
                 {"model": "PM-286", "max_time": 10.0, "network_id": net},
                 {"model": "PM-210", "params": {"s": 10.5}},
                 {"model": "PM-210", "params": {"s": 10, "m": 12}},
                 {"model": "PM-210", "params": {"selection": "fittest"}},
                 {"model": "PM-210", "network_id": net},
                 {"model": "PM-209", "params": {"L": 0}},
                 {"model": "PM-209", "params": {"p_kill": 0.0}},
                 {"model": "PM-209", "params": {"mu": 0.0}},
                 {"model": "PM-209", "network_id": net}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_specs_are_complete_and_dispatched() -> None:
    for model, kind in (("PM-286", "trap-hopping"), ("PM-210", "catalytic-network"),
                        ("PM-209", "tangled-nature")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason


def test_runs_repeat_with_the_seed_and_differ_without() -> None:
    for model, limits in (("PM-286", {"max_time": 2000.0}), ("PM-210", {"max_steps": 200}),
                          ("PM-209", {"max_steps": 30})):
        a, b, c = (simulate(model, seed=s, **limits) for s in (4, 4, 5))
        assert a.scalars == b.scalars and a.scalars != c.scalars
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name])


def test_trap_run_stops_at_the_time_limit_without_a_hop_beyond_it() -> None:
    r = simulate("PM-286", max_time=500.0, seed=2)
    assert r.stop_reason == "time-limit" and r.t[-1] == 500.0 and np.all(np.diff(r.t) >= 0.0)
    assert r.scalars["time"] == 500.0 and r.scalars["reached_waiting_time"] == 0
    assert r.events["trap_time"].sum() == pytest.approx(500.0)


def test_tangled_nature_grows_its_arrays_and_respects_its_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that needs more positions than the first allocation (256) goes on
    with larger arrays, and the engineering limits end a run with 'size-limit'."""
    params = {"L": 20, "p_mut": 0.05, "mu": 0.01}
    r = simulate("PM-209", params=params, max_steps=20, seed=1)
    assert r.series["occupied positions in genome space"].max() > 256
    assert r.stop_reason == "step-limit"
    monkeypatch.setattr(e12_evolution, "MOST_POSITIONS", 256)
    assert simulate("PM-209", params=params, max_steps=20, seed=1).stop_reason == "size-limit"
    monkeypatch.setattr(e12_evolution, "MOST_STEPS_PER_GENERATION", 100)
    assert simulate("PM-209", max_steps=20, seed=1).stop_reason == "size-limit"
    # a population that cannot sustain itself dies out
    gone = simulate("PM-209", params={"mu": 5.0, "N0": 5, "p_kill": 0.9}, max_steps=200, seed=1)
    assert gone.stop_reason == "absorbed" and gone.scalars["extinct"] == 1 and gone.scalars["population"] == 0
