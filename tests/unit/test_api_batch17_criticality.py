"""The Olami-Feder-Christensen earthquake automaton (PM-087) through the web
service: catalogue entry, check before the run, explanation, a streamed single
run to its end, and a small ensemble; and the two models of the package that
are blocked (PM-131, PM-132)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e7_release import SERIES, ThresholdReleaseEngine
from unde.models import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str = "lattice", **args: Any) -> str:
    args = args or {"shape": [12, 12], "periodic": False}
    body: dict[str, Any] = {"generator": generator, "args": args}
    if generator != "lattice":
        body["seed"] = 3
    r = client.post("/api/networks", json=body)
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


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


# request fields, number of earthquakes expected
CASES: list[tuple[dict[str, Any], int]] = [
    ({"max_steps": 300}, 300),
    ({"params": {"alpha": 0.25, "warmup": 2000}, "max_steps": 150}, 150),
    ({"params": {"alpha": 0.0, "threshold": 3.0}, "max_steps": 144}, 144),
]


@pytest.mark.parametrize(("fields", "quakes"), CASES, ids=[f"PM-087-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], quakes: int) -> None:
    detail = client.get("/api/models/PM-087")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Olami–Feder–Christensen"
    info = spec["rule"]
    assert info["time_label"] == "Earthquake" and info["states"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert info["init_modes"] == []
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": "PM-087", "seed": 5, "network_id": _network(client), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Earthquake" and job["frame_kind"] == "series"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == "step-limit"
    scalars = done["scalars"]
    params = fields.get("params", {})
    assert scalars["n_nodes"] == 144 and scalars["earthquakes"] == quakes
    assert scalars["relaxations"] >= quakes and scalars["largest_size"] >= 1
    assert 0.0 < scalars["mean_force"] < 1.0 and scalars["loading"] > 0.0
    if params.get("alpha") == 0.0:
        # no coupling: one slip per earthquake, each block once in 144 earthquakes
        assert scalars["relaxations"] == 144 and scalars["largest_size"] == 1
        assert scalars["lost"] == pytest.approx(144.0)
    else:
        assert scalars["largest_size"] > 1 and scalars["lost"] < scalars["relaxations"] * 1.5

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_model_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    grid = _network(client)
    torus = _network(client, shape=[8, 8], periodic=True)
    cube = _network(client, shape=[4, 4, 4], periodic=False)
    other = _network(client, "random_regular", n=40, k=4)
    assert "open edges" in errors({"model": "PM-087", "network_id": torus})
    assert "two-dimensional" in errors({"model": "PM-087", "network_id": cube})
    assert "two-dimensional" in errors({"model": "PM-087", "network_id": other})
    assert "alpha" in errors({"model": "PM-087", "network_id": grid, "params": {"alpha": 0.3}})
    assert "above 0" in errors({"model": "PM-087", "network_id": grid, "params": {"threshold": 0}})
    assert "whole number" in errors({"model": "PM-087", "network_id": grid, "params": {"warmup": 0.5}})
    assert "too large" in errors({"model": "PM-087", "network_id": grid, "params": {"warmup": 1e9}})


def test_rule_is_dispatched_to_its_engine_and_blocked_models_say_why() -> None:
    spec = unde.models.get("PM-087")
    engine = engine_for("E7", spec.rule)
    assert isinstance(engine, ThresholdReleaseEngine) and engine is RULE_ENGINES["E7", "threshold-release"]
    assert engine.series_names(None) == SERIES  # type: ignore[arg-type]
    assert spec.verification and unde.explain(spec.id)
    # the sandpile of the same engine keeps its own implementation
    assert engine_for("E7", unde.models.get("PM-086").rule) is not engine
    for blocked, word in (("PM-131", "Drossel"), ("PM-132", "Sneppen")):
        assert word in BLOCKED[blocked] and "REGISTRY_ISSUES 20.A" in BLOCKED[blocked]
        with pytest.raises(KeyError, match="not implemented"):
            unde.models.get(blocked)


def test_explanation_names_the_rule_and_the_hints() -> None:
    grid = unde.graphs.lattice([35, 35], periodic=False)
    told = unde.explain("PM-087", grid)
    assert any("step limit" in s and "No time limit is needed" in s for s in told.steps)
    assert any("0.91" in t for t in told.thresholds) and any("4α = 0.8" in t for t in told.thresholds)
    assert any("warmup = 0" in t for t in told.thresholds)
    kept = unde.explain("PM-087", grid, params={"alpha": 0.25, "warmup": 1000})
    assert any("0.22" in t for t in kept.thresholds) and not any("warmup = 0" in t for t in kept.thresholds)
    local = unde.explain("PM-087", grid, params={"alpha": 0.03})
    assert any("exponentially" in t for t in local.thresholds)
    assert unde.explain("PM-086", grid).steps != told.steps


def test_runs_are_reproducible() -> None:
    grid = unde.graphs.lattice([9, 11], periodic=False)
    a = unde.simulate("PM-087", grid, seed=4, max_steps=400)
    b = unde.simulate("PM-087", grid, seed=4, max_steps=400)
    assert np.array_equal(a.node["force"], b.node["force"]) and a.scalars == b.scalars
    assert set(a.series) == set(SERIES) and a.t[-1] == 400.0
    c = unde.simulate("PM-087", grid, seed=5, max_steps=400)
    assert not np.array_equal(a.node["force"], c.node["force"])
