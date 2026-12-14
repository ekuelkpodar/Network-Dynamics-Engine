"""Three models through the web service: greedy navigation in a small world
(PM-158), headway control against bus bunching (PM-279) and diffusion with a
source and a leak (PM-147).  Catalogue entry, check before the run,
explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e3_pumped import PumpedDiffusionEngine
from unde.engines.e4_headway import HeadwayControlEngine
from unde.engines.e10_navigation import STATES, GreedyNavigationEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str = "random_regular", **args: Any) -> str:
    args = args or {"n": 60, "k": 3}
    body: dict[str, Any] = {"generator": generator, "args": args}
    if generator != "lattice":
        body["seed"] = 3
    r = client.post("/api/networks", json=body)
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _upload(client: TestClient, text: str, directed: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": False})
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


# model, request fields, time label, stop reason
CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("PM-158", {}, "Step", "absorbed"),
    ("PM-158", {"params": {"alpha": 0.0, "q": 2}, "initial": {"mode": "nodes", "nodes": [0, 465]}},
     "Step", "absorbed"),
    ("PM-158", {"params": {"q": 0}, "initial": {"mode": "nodes", "nodes": [0, 465]}, "max_steps": 4},
     "Step", "step-limit"),
    ("PM-279", {}, "Control point", "step-limit"),
    ("PM-279", {"params": {"control": "none", "beta": 0.3, "buses": 40}}, "Control point", "absorbed"),
    ("PM-147", {}, "Time", "absorbed"),
    ("PM-147", {"params": {"gamma": 0.5}, "initial": {"mode": "nodes", "nodes": [7]}, "max_steps": 6},
     "Time", "step-limit"),
]


@pytest.mark.parametrize(("model", "fields", "label", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label
    assert info["states"] == (list(STATES) if model == "PM-158" else [])
    assert info["needs_max_time"] is False and info["single_start"] is (model == "PM-147")
    assert info["init_modes"] == ([] if model == "PM-279" else ["random", "nodes"])
    assert spec["source"]["implemented_from"] and spec["source"]["read"] in ("full", "sections")
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if model == "PM-279" else ["static"])
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if model == "PM-158":
        body["network_id"] = _network(client, "lattice", shape=[30, 30], periodic=True)
    elif model == "PM-147":
        body["network_id"] = _network(client)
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert job["frame_kind"] == ("states" if model == "PM-158" else "series")
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    if model == "PM-158":
        assert scalars["n_nodes"] == 900
        if "initial" in fields:
            # nodes 0 and 465 = (15, 15): 30 lattice steps apart on the 30 x 30 torus
            assert (scalars["source"], scalars["target"], scalars["start_distance"]) == (0, 465, 30)
        if why == "absorbed":
            assert scalars["delivered"] == 1 and scalars["distance_left"] == 0
            assert 1 <= scalars["steps"] <= scalars["start_distance"]
            assert scalars["long_range_steps"] <= scalars["steps"]
        else:
            # without long-range contacts every step is one lattice step
            assert scalars["delivered"] == 0 and scalars["steps"] == 4 and scalars["distance_left"] == 26
    elif model == "PM-279":
        assert scalars["buses"] == params.get("buses", 100)
        assert bool(scalars["bunched"]) == (why == "absorbed")
        if why == "absorbed":
            assert scalars["smallest_headway"] <= 0.0 and scalars["bunching_point"] == scalars["control_points"]
        else:
            assert scalars["control_points"] == 150 and scalars["smallest_headway"] > 0.0
            assert 0.4 < scalars["headway_sd"] < 0.8 and scalars["slack_needed"] > 0.0
    else:
        gamma = params.get("gamma", 8.0)
        assert scalars["n_nodes"] == 60 and abs(scalars["steady_total"] - 1.0 / gamma) < 1e-12
        assert bool(scalars["settled"]) == (why == "absorbed")
        if why == "absorbed":
            assert abs(scalars["total"] - 1.0 / gamma) < 1e-10
        else:
            assert scalars["source"] == 7 and abs(scalars["time"] - 6 / (4 * gamma)) < 1e-12
            assert abs(scalars["total"] - unde.analytic.pumped_diffusion_total(gamma, scalars["time"])) < 1e-12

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
    grid = _network(client, "lattice", shape=[8, 8], periodic=False)
    cube = _network(client, "lattice", shape=[4, 4, 4], periodic=True)
    directed = _upload(client, "0 1\n1 2\n2 0", directed=True)
    # greedy navigation needs the lattice its distances are measured on
    assert "two-dimensional lattice" in errors({"model": "PM-158", "network_id": net})
    assert "two-dimensional lattice" in errors({"model": "PM-158", "network_id": cube})
    assert "whole number" in errors({"model": "PM-158", "network_id": grid, "params": {"q": 1.5}})
    assert client.post("/api/experiments/check", json={"model": "PM-158", "network_id": grid}).json()["ok"]
    # the bus line brings no network
    assert "no network" in errors({"model": "PM-279", "network_id": net})
    assert "below 1" in errors({"model": "PM-279", "params": {"alpha": 1.0}})
    assert "whole number" in errors({"model": "PM-279", "params": {"buses": 2.5}})
    # the diffusion is defined on undirected networks and needs a leak
    assert "undirected" in errors({"model": "PM-147", "network_id": directed})
    assert "above 0" in errors({"model": "PM-147", "network_id": net, "params": {"gamma": 0.0}})


def test_rules_are_dispatched_to_their_engines() -> None:
    greedy, buses, heat = (unde.models.get(m) for m in ("PM-158", "PM-279", "PM-147"))
    assert isinstance(engine_for("E10", greedy.rule), GreedyNavigationEngine)
    assert engine_for("E10", greedy.rule) is RULE_ENGINES["E10", "greedy-navigation"]
    assert isinstance(engine_for("E4", buses.rule), HeadwayControlEngine)
    assert isinstance(engine_for("E3", heat.rule), PumpedDiffusionEngine)
    for spec in (greedy, buses, heat):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    # the earlier models of the same engines keep theirs
    assert engine_for("E3", unde.models.get("PM-031").rule) is not engine_for("E3", heat.rule)
    assert engine_for("E4", unde.models.get("PM-275").rule) is not engine_for("E4", buses.rule)


def test_explanations_name_the_rule_and_the_hints() -> None:
    lattice = unde.graphs.lattice([20, 20], periodic=True)
    told = unde.explain("PM-158", lattice)
    assert told.steps and told.watch and any("critical exponent" in t for t in told.thresholds)
    assert any("10 lattice steps" in t for t in told.thresholds)
    away = unde.explain("PM-158", lattice, params={"alpha": 0.5})
    assert any("n^0.5" in t for t in away.thresholds)
    held = unde.explain("PM-279")
    assert held.steps and held.watch and any("0.625" in t for t in held.thresholds)
    free = unde.explain("PM-279", params={"control": "none"})
    assert any("Table I" in t for t in free.thresholds)
    # a model that runs to the step limit says so and says that no time limit is needed
    assert any("150 control points" in s for s in held.steps)
    heat = unde.explain("PM-147", unde.graphs.random_regular(60, 3, seed=3))
    assert heat.steps and heat.watch and any("0.125" in t for t in heat.thresholds)
    assert unde.explain("PM-031", lattice).steps != heat.steps


def test_runs_are_reproducible() -> None:
    lattice = unde.graphs.lattice([25, 25], periodic=False)
    a = unde.simulate("PM-158", lattice, seed=4)
    b = unde.simulate("PM-158", lattice, seed=4)
    assert np.array_equal(a.node["visit_step"], b.node["visit_step"]) and a.scalars == b.scalars
    c = unde.simulate("PM-279", seed=4, max_steps=30)
    d = unde.simulate("PM-279", seed=4, max_steps=30)
    assert np.array_equal(c.node["deviation"], d.node["deviation"]) and c.scalars == d.scalars
    assert not np.array_equal(c.node["deviation"], unde.simulate("PM-279", seed=5, max_steps=30).node["deviation"])
    g = unde.graphs.random_regular(40, 4, seed=1)
    e = unde.simulate("PM-147", g, seed=4)
    f = unde.simulate("PM-147", g, seed=4)
    assert np.array_equal(e.node["amount"], f.node["amount"]) and e.scalars == f.scalars
    ens = unde.ensemble("PM-158", lattice, n=30, seed=1)
    assert np.all(ens.scalars["delivered"] == 1) and len(set(ens.scalars["source"])) > 20
