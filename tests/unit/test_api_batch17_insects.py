"""The self-organizing hierarchy (PM-237) and the Ant System (PM-066) through
the web service and the Python interface: catalogue entry, check before the
run, explanation, a streamed single run to its end, and a small ensemble.
The fixed-threshold model of division of labour (PM-306) is blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import ensemble, simulate
from unde.api.app import create_app
from unde.engines import engine_for
from unde.engines.e12_agent import MODELS, AgentEngine
from unde.models import BLOCKED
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


_HIERARCHY = ["hierarchy variance per individual", "fights per individual per step", "force spread"]
_ANTS = ["best tour length", "shortest tour of the cycle", "mean tour length", "tour length spread"]

# model, request fields, series expected, stop reason expected
CASES: list[tuple[str, dict[str, Any], list[str], str]] = [
    ("PM-237", {"params": {"individuals": 100, "steps_per_record": 20}, "max_steps": 40},
     _HIERARCHY, "step-limit"),
    ("PM-237", {"params": {"individuals": 60, "density": 1.0, "eta": 0.05, "relaxation": "linear",
                           "steps_per_record": 10}, "max_steps": 30}, _HIERARCHY, "step-limit"),
    ("PM-066", {"params": {}, "max_steps": 30}, _ANTS, "step-limit"),
    ("PM-066", {"params": {"grid_side": 3, "alpha": 5.0, "ants": 18, "elitist_ants": 2,
                           "placement": "random"}, "max_steps": 400}, _ANTS, "absorbed"),
]


@pytest.mark.parametrize(("model", "fields", "series", "stop"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch17_insect_model_through_the_service(
        client: TestClient, model: str, fields: dict[str, Any], series: list[str], stop: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Step" and not spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["source"]["read"] == "full"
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
    assert job["series_labels"] == series and job["time_label"] == "Step"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == stop and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_blocked_model_is_reported_as_blocked(client: TestClient) -> None:
    detail = client.get("/api/models/PM-306")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] == "blocked"
    assert "20.E.1" in BLOCKED["PM-306"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-306")


def test_checks_refuse_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    assert "whole number" in errors({"model": "PM-237", "params": {"individuals": 10.5}})
    assert "at most 2" in errors({"model": "PM-237", "params": {"density": 0.0}})
    assert "must be one of" in errors({"model": "PM-237", "params": {"relaxation": "none"}})
    assert "largest allowed" in errors({"model": "PM-237",
                                        "params": {"individuals": 100_000, "density": 0.001}})
    assert "moves" in errors({"model": "PM-237",
                              "params": {"individuals": 100_000, "steps_per_record": 100_000}})
    assert "below 1" in errors({"model": "PM-066", "params": {"rho": 1.0}})
    assert "multiple" in errors({"model": "PM-066", "params": {"ants": 10}})
    assert "positive" in errors({"model": "PM-066", "params": {"c": 0.0}})
    assert "towns" in errors({"model": "PM-066", "params": {"grid_side": 30}})
    assert "whole number" in errors({"model": "PM-066", "params": {"elitist_ants": 0.5}})


def test_specs_are_complete() -> None:
    for model in ("PM-237", "PM-066"):
        spec = unde.models.get(model)
        assert spec.verification and spec.source.read == "full" and not spec.source.substitute
        assert spec.analytic and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default is not None and p.default_reason
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, AgentEngine)
        with pytest.raises(ValueError, match="not verified on"):
            simulate(model, complete(4), max_steps=2)
    assert {"contest-hierarchy", "ant-system"} <= set(MODELS)


def test_hierarchy_run_details() -> None:
    a = simulate("PM-237", individuals=80, seed=3, max_steps=20)
    b = simulate("PM-237", individuals=80, seed=3, max_steps=20)
    c = simulate("PM-237", individuals=80, seed=4, max_steps=20)
    assert np.array_equal(a.node["force"], b.node["force"])
    assert not np.array_equal(a.node["force"], c.node["force"])
    # 80 individuals at density 0.3: side 16, actual density 80 / 256
    assert a.scalars["lattice_side"] == 16 and a.scalars["density"] == pytest.approx(80 / 256)
    assert a.scalars["time_steps"] == 2000 and a.scalars["n_individuals"] == 80
    assert a.series["hierarchy variance per individual"][0] == 0.0
    assert a.series["force spread"][0] == 0.0
    assert set(a.node) == {"force", "dominance_index", "wins", "losses", "row", "column"}
    # a density the lattice cannot have exactly is rounded; one above 2 is refused
    assert simulate("PM-237", individuals=7, density=2.0, max_steps=1).scalars["lattice_side"] == 2
    with pytest.raises(ValueError, match="<= 2"):
        simulate("PM-237", density=2.5, max_steps=1)
    with pytest.raises(ValueError, match=">= 2"):
        simulate("PM-237", individuals=1, max_steps=1)
    out = ensemble("PM-237", n=3, individuals=50, seed=2, max_steps=5)
    assert out.scalars["hierarchy_variance_per_individual"].shape == (3,)


def test_ant_system_run_details() -> None:
    a = simulate("PM-066", seed=3, max_steps=15)
    b = simulate("PM-066", seed=3, max_steps=15)
    c = simulate("PM-066", seed=4, max_steps=15)
    assert np.array_equal(a.series["mean tour length"], b.series["mean tour length"], equal_nan=True)
    assert not np.array_equal(a.series["mean tour length"], c.series["mean tour length"], equal_nan=True)
    assert a.scalars["n_towns"] == 16 and a.scalars["n_ants"] == 16 and a.scalars["cycles"] == 15
    # nothing to report before the first cycle
    assert all(np.isnan(v[0]) and np.all(np.isfinite(v[1:])) for v in a.series.values())
    assert np.all(a.series["shortest tour of the cycle"][1:] >= a.series["best tour length"][1:] - 1e-9)
    assert a.scalars["best_tour_length"] >= 160.0 - 1e-9
    assert a.events["edge_trail"].size == 120 and np.all(a.events["edge_trail"] > 0)
    # more ants than towns, placed evenly; a number that cannot be placed evenly is refused
    assert simulate("PM-066", ants=32, max_steps=2, seed=1).scalars["n_ants"] == 32
    with pytest.raises(ValueError, match="multiple"):
        simulate("PM-066", ants=5, max_steps=2)
    assert simulate("PM-066", ants=5, placement="random", max_steps=2, seed=1).scalars["n_ants"] == 5
    # towns given from Python: x coordinates, then y coordinates
    square = simulate("PM-066", initial=[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0], max_steps=50, seed=2,
                      beta=5.0)
    assert square.scalars["n_towns"] == 4 and square.scalars["best_tour_length"] == pytest.approx(4.0)
    with pytest.raises(ValueError, match="same place"):
        simulate("PM-066", initial=[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], max_steps=2)
    with pytest.raises(ValueError, match="two equal parts"):
        simulate("PM-066", initial=[0.0, 1.0, 2.0, 3.0, 4.0], max_steps=2)
    out = ensemble("PM-066", n=3, seed=2, max_steps=10)
    assert out.scalars["best_tour_length"].shape == (3,)
