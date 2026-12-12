"""The traffic models through the web service and the Python interface:
Nagel-Schreckenberg (PM-154), Biham-Middleton-Levine (PM-246) and the
intelligent driver model (PM-199).  Catalogue entry, check before the run,
explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_traffic import VehicleCellEngine
from unde.spec import VehicleCellRule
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


_CELLS = ["mean speed", "flow", "share of vehicles standing"]
_GRID = ["mean speed", "mean speed of right-movers", "mean speed of up-movers", "share of vehicles standing"]
_RING = ["mean_speed", "lowest_speed", "highest_speed", "smallest_gap", "flow"]
_LINE = [*_RING[:4], "acceleration_of_first_vehicle"]

# model, request fields, series expected, stop reason expected
CASES: list[tuple[str, dict[str, Any], list[str], str]] = [
    ("PM-154", {"params": {"road_length": 300}, "max_steps": 400}, _CELLS, "step-limit"),
    ("PM-154", {"params": {"road_length": 200, "density": 0.3, "max_speed": 2, "slowdown": 0.2,
                           "warmup": 1, "record_every": 5}, "max_time": 500.0}, _CELLS, "time-limit"),
    ("PM-246", {"params": {}, "max_steps": 300}, _GRID, "step-limit"),
    ("PM-246", {"params": {"side": 12, "density": 0.8}, "max_steps": 5000}, _GRID, "absorbed"),
    ("PM-246", {"params": {"side": 16, "density": 0.2, "record_every": 4}, "variant": "model-II",
                "max_steps": 100}, _GRID, "step-limit"),
    ("PM-199", {"params": {"vehicles": 30, "road_length": 750.0}, "max_time": 200.0}, _RING, "time-limit"),
    ("PM-199", {"params": {"road": "line", "vehicles": 3}, "max_time": 150.0}, _LINE, "time-limit"),
]


@pytest.mark.parametrize(("model", "fields", "series", "stop"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch8_traffic_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                                  series: list[str], stop: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == ("Time" if model == "PM-199" else "Time step")
    assert spec["rule"]["needs_max_time"] == (model == "PM-199")
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])
    assert spec["substrates"] == ["none"]

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert any(h["level"] == "info" for h in checked["hints"]), checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == spec["rule"]["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["stop_reason"] == stop and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_checks_refuse_what_the_traffic_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    assert "time limit" in errors({"model": "PM-199"})
    assert "do not fit" in errors({"model": "PM-199", "max_time": 10.0, "params": {"vehicles": 600}})
    assert "whole number" in errors({"model": "PM-154", "params": {"road_length": 10.5}})
    assert "no vehicle" in errors({"model": "PM-154", "params": {"road_length": 10, "density": 0.01}})
    assert "whole number" in errors({"model": "PM-246", "params": {"record_every": 2.5}})
    assert "<= 1" in errors({"model": "PM-246", "params": {"density": 1.5}})


@pytest.mark.parametrize("model", ["PM-154", "PM-246", "PM-199"])
def test_traffic_models_run_without_a_network_only(model: str) -> None:
    limit: dict[str, Any] = {"max_time": 5.0} if model == "PM-199" else {"max_steps": 5}
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), **limit)
    spec = unde.models.get(model)
    assert spec.substrates == ("none",) and spec.verification
    assert all(hasattr(unde.analytic, name) for name in spec.analytic)
    for p in spec.params:
        assert p.default is not None and p.default_reason


def test_vehicle_cell_engine_dispatch_and_reproducibility() -> None:
    for model in ("PM-154", "PM-246"):
        spec = unde.models.get(model)
        assert isinstance(spec.rule, VehicleCellRule)
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, VehicleCellEngine) and engine is RULE_ENGINES["E1", "vehicle-cells"]
    small = {"road_length": 100, "density": 0.2}
    a = simulate("PM-154", params=small, max_steps=200, seed=3)
    b = simulate("PM-154", params=small, max_steps=200, seed=3)
    c = simulate("PM-154", params=small, max_steps=200, seed=4)
    assert np.array_equal(a.series["flow"], b.series["flow"])
    assert not np.array_equal(a.series["flow"], c.series["flow"])
    # how a run is cut into recorded rows does not change it
    coarse = simulate("PM-154", params={**small, "record_every": 10}, max_steps=20, seed=3)
    assert coarse.t[-1] == a.t[-1] == 200.0
    assert np.array_equal(coarse.events["vehicle_column"], a.events["vehicle_column"])
    assert np.array_equal(coarse.events["vehicle_speed"], a.events["vehicle_speed"])
    assert coarse.series["flow"][1] == pytest.approx(a.series["flow"][1:11].mean())
    # shorter than the warm-up: no average yet
    short = simulate("PM-154", params=small, max_steps=50, seed=3)
    assert np.isnan(short.scalars["flow"]) and short.scalars["averaged_time_steps"] == 0
    # the intelligent driver model has no randomness
    x = simulate("PM-199", max_time=20.0, seed=1)
    y = simulate("PM-199", max_time=20.0, seed=2)
    assert all(np.array_equal(x.series[k], y.series[k]) for k in x.series)


def test_vehicle_cell_rule_validation() -> None:
    common: dict[str, Any] = {"length": "n", "density": "rho", "record_every": "k"}
    with pytest.raises(ValueError, match="square"):
        VehicleCellRule(streams=("right", "up"), stream_share="s", **common)
    with pytest.raises(ValueError, match="stream_share"):
        VehicleCellRule(streams=("right",), stream_share="s", **common)
    with pytest.raises(ValueError, match="maximum speed of 1"):
        VehicleCellRule(streams=("right", "up"), square=True, stream_share="s", max_speed="v", **common)
    with pytest.raises(ValueError, match="streams"):
        VehicleCellRule(streams=("up",), **common)


def test_intelligent_driver_inputs() -> None:
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-199", initial=[0.0, 1.0, 2.0], max_time=1.0)
    with pytest.raises(ValueError, match="overlap"):
        simulate("PM-199", initial=[0.0, -1.0, 5.0, 5.0], vehicles=2, road_length=100.0, max_time=1.0)
    with pytest.raises(ValueError, match="below desired_speed"):
        simulate("PM-199", road="line", vehicles=2, initial_speed=40.0, max_time=1.0)
    queue = simulate("PM-199", road="line", vehicles=4, obstacle_gap=50.0, max_time=100.0)
    # standing queue behind a standing obstacle: everyone ends a jam distance behind the one in front
    assert np.allclose(queue.events["gap"], 2.0, atol=1e-2)
    assert queue.scalars["smallest_gap_seen"] > 0
