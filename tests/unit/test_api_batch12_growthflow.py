"""KPZ interface growth (PM-245) and the adaptive flow network of Physarum
(PM-249) through the web service: catalogue entry, check before the run,
explanation, a streamed single run to its end, and a small ensemble; and the
limits and refusals of the two engines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import ensemble, models, simulate
from unde.api.app import create_app
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e13_adaptive import NEGLIGIBLE, pressure_plan, solve_pressures
from unde.engines.e13_network_solver import edge_list
from unde.run.config import InitSpec
from unde.substrates import lattice, path
from unde.substrates.static import StaticGraph


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def grid(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "lattice",
                                              "args": {"shape": [5, 5], "periodic": False}})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


# model, whether it runs on a network, request fields
CASES: list[tuple[str, bool, dict[str, Any]]] = [
    ("PM-245", False, {"max_time": 20.0}),
    ("PM-245", False, {"params": {"lam": 0.0, "sites": 32, "D": 0.5}, "max_time": 5.0}),
    ("PM-245", False, {"params": {"lam": -2.0, "sites": 64, "dx": 0.5, "dt": 0.01}, "max_time": 4.0}),
    ("PM-249", True, {"max_time": 10.0}),
    ("PM-249", True, {"params": {"mu": 1.5, "dt": 0.1}, "max_time": 20.0,
                      "initial": {"mode": "nodes", "nodes": [0, 24]}}),
    ("PM-249", True, {"params": {"response": "saturating", "mu": 3.0, "a": 27.0}, "max_time": 10.0,
                      "initial": {"mode": "nodes", "nodes": [4, 20]}}),
]


@pytest.mark.parametrize(("model", "networked", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_growthflow_package_model_through_the_service(client: TestClient, grid: str, model: str,
                                                      networked: bool, fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, **fields}
    if networked:
        body["network_id"] = grid
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                             if k in ("model", "params", "network_id")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any("time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Time"
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] == "time-limit" and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient, grid: str) -> None:
    # neither model has an end of its own
    for body in ({"model": "PM-245"}, {"model": "PM-249", "network_id": grid}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"] and "time limit" in bad["errors"][0]
    for body in ({"model": "PM-245", "max_time": 5.0, "params": {"dt": 0.5}},
                 {"model": "PM-245", "max_time": 5.0, "params": {"sites": 2}},
                 {"model": "PM-245", "max_time": 5.0, "params": {"sites": 10.5}},
                 {"model": "PM-245", "max_time": 5.0, "params": {"nu": 0.0}},
                 {"model": "PM-245", "max_time": 5.0, "params": {"D": -1.0}},
                 {"model": "PM-245", "max_time": 5.0, "network_id": grid},
                 {"model": "PM-249", "max_time": 5.0},
                 {"model": "PM-249", "max_time": 5.0, "network_id": grid, "params": {"mu": 0.0}},
                 {"model": "PM-249", "max_time": 5.0, "network_id": grid, "params": {"dt": 0.0}},
                 {"model": "PM-249", "max_time": 5.0, "network_id": grid,
                  "params": {"response": "saturating", "a": 0.0}},
                 {"model": "PM-249", "max_time": 5.0, "network_id": grid,
                  "params": {"start_low": 0.9, "start_high": 0.2}},
                 {"model": "PM-249", "max_time": 5.0, "network_id": grid, "params": {"response": "linear"}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_specs_are_complete_and_dispatched() -> None:
    kpz, tubes = models.get("PM-245"), models.get("PM-249")
    assert kpz.rule.kind == "ode" and kpz.substrates == ("none",)
    assert engine_for(kpz.engine, kpz.rule) is ENGINES["E4"]
    assert tubes.rule.kind == "adaptive-flow"
    assert engine_for(tubes.engine, tubes.rule) is RULE_ENGINES[("E13", "adaptive-flow")]
    for spec in (kpz, tubes):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert spec.source.read == "full" and not spec.source.substitute
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason
    assert "PM-230" in models.BLOCKED and "could not be read" in models.BLOCKED["PM-230"]
    with pytest.raises(KeyError, match="not implemented"):
        models.get("PM-230")


def test_runs_repeat_with_the_seed_and_differ_without() -> None:
    graph = lattice([4, 4], periodic=False)
    for model, net, limits in (("PM-245", None, {"max_time": 3.0}), ("PM-249", graph, {"max_time": 3.0})):
        a, b, c = (simulate(model, net, seed=s, **limits) for s in (4, 4, 5))
        assert a.scalars == b.scalars and a.scalars != c.scalars
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name])
    many = ensemble("PM-249", graph, n=3, max_time=2.0, seed=1)
    one = simulate("PM-249", graph, max_time=2.0, seed=1, realisation=2)
    assert many.scalars["pressure_difference"][2] == one.scalars["pressure_difference"]


def test_interface_run_reports_heights_and_keeps_to_its_step() -> None:
    r = simulate("PM-245", params={"sites": 40, "D": 0.0}, max_time=2.0)
    # no noise and a flat start: nothing moves
    assert np.all(r.events["height"] == 0.0) and r.events["site"].tolist() == list(range(40))
    assert r.scalars["final_width"] == 0.0 and np.isnan(r.scalars["growth_exponent"])
    # a tilted start is not periodic: the jump at the ends relaxes, the mean height rises (lambda > 0)
    tilted = simulate("PM-245", params={"sites": 40, "D": 0.0},
                      initial=InitSpec(mode="values", values=[0.1 * i for i in range(40)]), max_time=2.0)
    assert tilted.scalars["mean_velocity"] > 0.0
    with pytest.raises(ValueError, match="one value per site"):
        simulate("PM-245", params={"sites": 40}, initial=InitSpec(mode="values", values=[0.0] * 3),
                 max_time=1.0)
    with pytest.raises(ValueError, match="not available"):
        simulate("PM-245", initial=InitSpec(mode="nodes", nodes=[0]), max_time=1.0)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-245")


def test_adaptive_flow_start_and_limits() -> None:
    graph = path(4)
    with pytest.raises(ValueError, match="two initial nodes"):
        simulate("PM-249", graph, initial=[0], max_time=1.0)
    with pytest.raises(ValueError, match="one conductivity per link"):
        simulate("PM-249", graph, initial=InitSpec(mode="nodes", nodes=[0, 3], values=[1.0]), max_time=1.0)
    with pytest.raises(ValueError, match="not be negative"):
        simulate("PM-249", graph, initial=InitSpec(mode="nodes", nodes=[0, 3], values=[1.0, -1.0, 1.0]),
                 max_time=1.0)
    two_parts = StaticGraph.from_edges(4, [0, 2], [1, 3])
    with pytest.raises(ValueError, match="connects"):
        simulate("PM-249", two_parts, initial=[0, 3], max_time=1.0)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-249", StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -2.0]), initial=[0, 2],
                 max_time=1.0)
    # the step limit ends a run as well; time is steps times dt
    r = simulate("PM-249", graph, {"dt": 0.1}, initial=[0, 3], max_time=100.0, max_steps=7)
    assert r.stop_reason == "step-limit" and r.t[-1] == pytest.approx(0.7) and len(r.t) == 8
    # a line of tubes carries the unit flux in every tube and ends at conductivity 1
    r = simulate("PM-249", graph, initial=[0, 3], max_time=40.0)
    assert r.events["flux"] == pytest.approx([1.0, 1.0, 1.0])
    assert r.events["conductivity"] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    assert r.scalars["pressure_difference"] == pytest.approx(3.0, abs=1e-5)
    assert np.isnan(r.node["pressure"]).sum() == 0


def test_vanished_tubes_do_not_break_the_pressure_solve() -> None:
    """Conductivities of exactly 0, and conductivities that have decayed below
    what the arithmetic resolves, carry no flux and leave the rest solvable."""
    graph = StaticGraph.from_edges(5, [0, 1, 1, 3], [1, 2, 3, 4])  # 0-1-2 with a dead end 1-3-4
    eu, ev, length = edge_list(graph)
    plan = pressure_plan(5, eu, ev, length, 0, 2)
    for tiny in (0.0, 5e-324, 1e-250):
        p, q = solve_pressures(plan, np.array([1.0, 1.0, tiny, tiny]))
        assert q.tolist() == [1.0, 1.0, 0.0, 0.0]
        assert p[:3].tolist() == [2.0, 1.0, 0.0] and np.isnan(p[3:]).all()
    assert NEGLIGIBLE < 1e-100
    with pytest.raises(RuntimeError, match="no tube conducts"):
        solve_pressures(plan, np.zeros(4))
    # a run of 800 time units takes the dead end through the smallest numbers and to 0
    r = simulate("PM-249", graph, {"dt": 0.5}, initial=[0, 2], max_time=800.0)
    assert r.stop_reason == "time-limit" and r.events["conductivity"][2:].max() < 1e-130
    assert r.events["conductivity"][:2] == pytest.approx([1.0, 1.0])
    assert r.node["final_state"].tolist() == [0, 2, 1, 3, 3]
