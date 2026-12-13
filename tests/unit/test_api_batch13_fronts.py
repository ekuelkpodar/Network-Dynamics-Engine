"""Three models through the web service: the reinforced random walk (PM-322),
the wave equation on graphs (PM-041) and the first-arrival time of a front
(PM-043).  Catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_reinforced import ReinforcedWalkEngine
from unde.engines.e4_wave import GraphWaveEngine
from unde.engines.e10_marching import FastMarchingEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, model: str = "") -> str:
    """A 9 by 7 open lattice for the front, a random 3-regular network otherwise."""
    body: dict[str, Any] = {"generator": "random_regular", "args": {"n": 60, "k": 3}, "seed": 3}
    if model == "PM-043":
        body = {"generator": "lattice", "args": {"shape": [9, 7], "periodic": False}}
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


_ONE = {"mode": "nodes", "nodes": [4]}
_WALK = ["unvisited", "visited", "walker"]
_WAVE = ["at rest", "above", "below"]
_FRONT = ["far away", "narrow band", "alive"]
# model, request fields, time label, node states, stop reason, whether a time limit is needed
CASES: list[tuple[str, dict[str, Any], str, list[str], str, bool]] = [
    ("PM-322", {"initial": _ONE, "max_steps": 400}, "Step", _WALK, "step-limit", False),
    ("PM-322", {"params": {"increment": 0.5}, "variant": "once", "max_steps": 300}, "Step", _WALK,
     "step-limit", False),
    ("PM-041", {"initial": _ONE, "max_time": 4.0}, "Time", _WAVE, "time-limit", True),
    ("PM-041", {"initial": _ONE, "variant": "edge", "params": {"c": 2.0}, "max_steps": 30}, "Time", _WAVE,
     "step-limit", False),
    ("PM-043", {}, "Arrival time", _FRONT, "absorbed", False),
    ("PM-043", {"params": {"speed": 2.0, "spacing": 0.5}, "max_time": 1.0}, "Arrival time", _FRONT,
     "time-limit", False),
    ("PM-043", {"variant": "sources", "initial": {"mode": "nodes", "nodes": [31]}}, "Arrival time", _FRONT,
     "absorbed", False),
]


@pytest.mark.parametrize(("model", "fields", "label", "states", "why", "needs_time"), CASES,
                         ids=[f"{c[0]}-{c[1].get('variant', 'main')}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   states: list[str], why: str, needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["variants"][fields["variant"]] if "variant" in fields else spec["rule"]
    assert info["time_label"] == label and info["states"] == states
    assert info["needs_max_time"] is needs_time
    assert spec["source"]["implemented_from"] and spec["source"]["read"] in ("full", "sections")
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": _network(client, model), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    if model == "PM-322":
        assert scalars["steps"] == fields["max_steps"] and scalars["start_node"] == (4 if "initial" in fields
                                                                                     else scalars["start_node"])
        assert 1 <= scalars["links_crossed"] <= 90 and scalars["visited_nodes"] <= scalars["links_crossed"] + 1
    if model == "PM-041" and fields.get("variant") == "edge":
        # 30 steps of 1/c with c = 2; the weighted sum of the displacements stays at the degree of the start
        assert scalars["duration"] == pytest.approx(15.0) and scalars["weighted_sum"] == pytest.approx(3.0)
    if model == "PM-041" and "variant" not in fields:
        assert scalars["sum_of_displacements"] == pytest.approx(1.0, abs=1e-6)
        assert scalars["largest_energy_drift"] < 1e-6
    if model == "PM-043" and not fields:
        # flat front over 7 rows of 9 points at speed 1 and spacing 1: the last row at time 6
        assert scalars["n_alive"] == 63 and scalars["largest_arrival_time"] == pytest.approx(6.0)
    if model == "PM-043" and "max_time" in fields:
        # rows 0, 1 and 2 arrive at 0, 0.25 and 0.5; the fourth (0.75) and the fifth (1.0) too
        assert scalars["n_alive"] == 45 and scalars["front_time"] == pytest.approx(1.0)
    if fields.get("variant") == "sources":
        assert scalars["n_alive"] == 63 and scalars["n_narrow_band"] == 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    net = _network(client)
    # the wave of the vertex-based equation never stops: it needs a time limit; the edge-based one does not
    assert "time limit" in errors({"model": "PM-041", "network_id": net, "initial": _ONE})
    assert client.post("/api/experiments/check", json={"model": "PM-041", "network_id": net,
                                                       "variant": "edge"}).json()["ok"]
    # the front needs a square or cubic lattice
    assert "lattice" in errors({"model": "PM-043", "network_id": net})
    refused = client.post("/api/runs", json={"model": "PM-043", "network_id": net})
    assert refused.status_code == 422 and "lattice" in refused.text
    line = client.post("/api/networks", json={"generator": "lattice", "args": {"shape": [12], "periodic": False}})
    assert line.status_code == 200, line.text
    assert "lattice" in errors({"model": "PM-043", "network_id": line.json()["id"]})
    grid = _network(client, "PM-043")
    slow = client.post("/api/runs", json={"model": "PM-043", "network_id": grid, "params": {"speed": 0.0}})
    assert slow.status_code == 422, slow.text
    # the walk has one walker
    two = client.post("/api/runs", json={"model": "PM-322", "network_id": net,
                                         "initial": {"mode": "nodes", "nodes": [0, 1]}})
    assert two.status_code == 422 and "one" in two.text


def test_rules_are_dispatched_to_their_engines() -> None:
    walk, wave, front = (unde.models.get(m) for m in ("PM-322", "PM-041", "PM-043"))
    assert isinstance(engine_for("E1", walk.rule), ReinforcedWalkEngine)
    assert engine_for("E1", walk.rule_for("once")) is RULE_ENGINES["E1", "reinforced-walk"]
    assert isinstance(engine_for("E4", wave.rule), GraphWaveEngine)
    assert engine_for("E4", wave.rule_for("edge")) is RULE_ENGINES["E4", "graph-wave"]
    assert isinstance(engine_for("E10", front.rule), FastMarchingEngine)
    assert engine_for("E10", front.rule_for("sources")) is RULE_ENGINES["E10", "fast-marching"]
    for spec in (walk, wave, front):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-322", g)
    assert any("proportional to the weight" in s for s in told.steps)
    assert any("(1 + c)/(k + c)" in t for t in told.thresholds)
    assert any("first time" in s for s in unde.explain("PM-322", g, variant="once").steps)
    told = unde.explain("PM-041", g)
    assert any("max_time" in s for s in told.steps) and any("no finite speed" in s for s in told.steps)
    assert any("largest eigenvalue" in t for t in told.thresholds)
    assert any("2/d" in s for s in unde.explain("PM-041", g, variant="edge").steps)
    grid = unde.graphs.lattice([8, 6], periodic=False)
    told = unde.explain("PM-043", grid)
    assert any("narrow band" in s for s in told.steps) and any("first row" in s for s in told.steps)
    assert any("5 rows away" in t for t in told.thresholds)
    assert any("initial nodes" in s for s in unde.explain("PM-043", grid, variant="sources").steps)


def test_runs_are_reproducible() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-322", g, seed=4, max_steps=500)
    b = unde.simulate("PM-322", g, seed=4, max_steps=500)
    assert np.array_equal(a.series["position"], b.series["position"])
    walk = a.series["position"].astype(np.int64)
    links = {(int(u), int(v)) for u in range(40) for v in g.indices[g.indptr[u]:g.indptr[u + 1]]}
    assert all((int(u), int(v)) in links for u, v in itertools.pairwise(walk))
    grid = unde.graphs.lattice([10, 10], periodic=False)
    speed = np.linspace(0.5, 2.0, 100)
    one = unde.simulate("PM-043", grid, speed=speed)
    two = unde.simulate("PM-043", grid, speed=speed, seed=9)
    assert np.array_equal(one.node["arrival_time"], two.node["arrival_time"])
