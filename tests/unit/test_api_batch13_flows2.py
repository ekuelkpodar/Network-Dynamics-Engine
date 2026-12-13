"""AC power flow (PM-150) through the web service: catalogue entry, check
before the run, explanation, a streamed single run to its end, and a small
ensemble; the limits and refusals of its engine; and the two models of the
same work package that are blocked (PM-151, PM-229)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from fastapi.testclient import TestClient

import unde.analytic
from unde import ensemble, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, e13_power, engine_for
from unde.engines.e13_power import (
    admittance_matrix,
    choose_slack,
    newton_step,
    series_admittance,
    solve_power_flow,
)
from unde.substrates import erdos_renyi, path
from unde.substrates.static import StaticGraph

N = 25
#: a 5 x 5 grid: generators with set-points at two corners and the centre, demand elsewhere
VOLTAGE = [1.02 if i in (0, 12, 24) else 0.0 for i in range(N)]
ACTIVE = [0.15 if i in (0, 24) else 0.2 if i == 12 else -0.02 for i in range(N)]
REACTIVE = [0.0 if i in (0, 12, 24) else -0.008 for i in range(N)]
GRID_PARAMS = {"active": ACTIVE, "reactive": REACTIVE, "voltage": VOLTAGE}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def grid(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "lattice",
                                              "args": {"shape": [5, 5], "periodic": False}})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


CASES: list[dict[str, Any]] = [
    {"params": GRID_PARAMS},
    {"params": {**GRID_PARAMS, "r_over_x": 0.3}},
    {"params": {**GRID_PARAMS, "r_over_x": 0.1, "tolerance": 1e-11,
                "voltage": [1.0] * N}},
]


@pytest.mark.parametrize("fields", CASES, ids=[f"PM-150-{i}" for i in range(len(CASES))])
def test_flows2_package_model_through_the_service(client: TestClient, grid: str,
                                                  fields: dict[str, Any]) -> None:
    detail = client.get("/api/models/PM-150")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Iteration" and not spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]

    body = {"model": "PM-150", "seed": 5, "network_id": grid, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says how many nodes are voltage-controlled"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                             if k in ("model", "params", "network_id")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any("slack node" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Iteration"
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] == "absorbed" and done["scalars"]["converged"] == 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 3})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_model_does_not_allow(client: TestClient, grid: str) -> None:
    for params in ({},                                                  # the three lists have no default
                   {**GRID_PARAMS, "active": ACTIVE[:-1]},              # one value per node
                   {**GRID_PARAMS, "voltage": [0.0] * N},               # no voltage-controlled node
                   {**GRID_PARAMS, "voltage": [-1.0, *VOLTAGE[1:]]},
                   {**GRID_PARAMS, "r_over_x": -0.1},
                   {**GRID_PARAMS, "tolerance": 0.0},
                   {**GRID_PARAMS, "reactive": 0.0}):
        bad = client.post("/api/experiments/check",
                          json={"model": "PM-150", "network_id": grid, "params": params}).json()
        assert not bad["ok"], params
    assert not client.post("/api/experiments/check", json={"model": "PM-150", "params": GRID_PARAMS}).json()["ok"]
    for blocked in ("PM-151", "PM-229"):
        row = client.get(f"/api/models/{blocked}").json()
        assert row["state"] == "blocked" and row["spec"] is None and "read in full" in row["blocked_reason"]


def test_spec_is_complete_and_dispatched_and_two_models_are_blocked() -> None:
    spec = models.get("PM-150")
    assert spec.engine == "E13" and spec.rule.kind == "ac-power-flow"
    assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[("E13", "ac-power-flow")]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert spec.source.read == "full" and not spec.source.substitute
    for p in spec.params:
        if p.kind == "vector":
            assert p.default is None and p.default_origin == "none"
        else:
            assert p.default_origin == "chosen" and p.default_reason
    assert "does not state the hydraulic model" in models.BLOCKED["PM-151"]
    assert "not a model" in models.BLOCKED["PM-229"]
    for blocked in ("PM-151", "PM-229"):
        with pytest.raises(KeyError, match="not implemented"):
            models.get(blocked)


def test_run_outputs_and_identical_realisations() -> None:
    graph = path(3)
    params = {"active": [0.5, -0.1, -0.05], "reactive": [0.0, -0.02, 0.0], "voltage": [1.0, 0.0, 0.0],
              "r_over_x": 0.2}
    r = simulate("PM-150", graph, params)
    assert r.stop_reason == "absorbed" and r.scalars["converged"] == 1
    assert set(r.series) == {"largest mismatch", "lowest voltage", "largest angle difference"}
    assert r.series["largest mismatch"][-1] <= 1e-8 < r.series["largest mismatch"][0]
    assert r.t[-1] == len(r.t) - 1  # one step per Newton iteration
    assert set(r.node) >= {"final_state", "voltage", "angle", "active_power", "reactive_power"}
    assert set(r.events) >= {"line_from", "line_to", "line_flow", "loss"}
    assert list(r.node["final_state"]) == [0, 2, 2]
    assert r.scalars["total_demand"] == pytest.approx(0.15)
    assert r.scalars["slack_power"] == pytest.approx(0.15 + r.scalars["total_loss"])
    assert r.scalars["total_loss"] > 0
    assert r.scalars["lowest_voltage"] < 1.0 == r.scalars["highest_voltage"]
    many = ensemble("PM-150", graph, params, n=3, seed=1)
    assert np.ptp(many.scalars["lowest_voltage"]) == 0.0
    assert many.scalars["lowest_voltage"][0] == r.scalars["lowest_voltage"]
    # nothing to solve: every equation is met at the flat start
    idle = simulate("PM-150", graph, {"active": [0.0] * 3, "reactive": [0.0] * 3, "voltage": [1.0, 0.0, 0.0]})
    assert idle.stop_reason == "absorbed" and idle.scalars["largest_mismatch"] == 0.0
    assert list(idle.node["voltage"]) == [1.0, 1.0, 1.0]


def test_limits_and_refusals_of_the_engine() -> None:
    graph = path(3)
    base = {"active": [0.5, -0.1, -0.05], "reactive": [0.0, -0.02, 0.0], "voltage": [1.0, 0.0, 0.0]}
    # a demand the line cannot carry: the step limit ends the run, and the summary says so
    heavy = simulate("PM-150", graph, {**base, "active": [0.0, 0.0, -5.0]})
    assert heavy.stop_reason == "step-limit" and heavy.scalars["converged"] == 0
    assert len(heavy.t) == 51  # the engine's own limit of 50 iterations
    short = simulate("PM-150", graph, base, max_steps=1)
    assert short.stop_reason == "step-limit" and short.scalars["converged"] == 0
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-150", graph, {**base, "reactive": [0.0, 0.0]})
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-150", graph, {k: [*v, 0.0] for k, v in base.items()})
    with pytest.raises(ValueError, match="voltage-controlled node"):
        simulate("PM-150", StaticGraph.from_edges(4, [0, 2], [1, 3]),
                 {"active": [0.0] * 4, "reactive": [0.0] * 4, "voltage": [1.0, 0.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="susceptances"):
        simulate("PM-150", StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -2.0]), base)
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-150", StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), base)
    with pytest.raises(ValueError, match=">= 0"):
        simulate("PM-150", graph, {**base, "voltage": [1.0, -0.5, 0.0]})


def test_kernels() -> None:
    # slack choice: the controlled node with the largest P of each part, the first among equals
    label = np.array([0, 0, 0, 1, 1, 2])
    controlled = np.array([True, False, True, True, True, False])
    assert list(choose_slack(label, controlled, np.array([0.2, 9.0, 0.2, -1.0, -0.5, 3.0]))) == [0, 4, -1]
    # a line with r/x = 0 is a pure susceptance; with r/x = 1, y = b (1 - i) / 2
    assert series_admittance(np.array([4.0]), 0.0)[0] == pytest.approx(-4.0j)
    assert series_admittance(np.array([4.0]), 1.0)[0] == pytest.approx(2.0 - 2.0j)
    ybus = admittance_matrix(2, np.array([0]), np.array([1]), series_admittance(np.array([4.0]), 0.0))
    assert ybus.toarray() == pytest.approx(np.array([[-4.0j, 4.0j], [4.0j, -4.0j]]))
    v, ok, iterations = solve_power_flow(ybus, [0.0, -0.8], [0.0, 0.0], [1.0, 0.0], [0], tolerance=1e-12)
    assert ok and 2 <= iterations <= 8
    assert abs(v[1]) == pytest.approx(unde.analytic.power_flow_two_node_voltage(0.8, 0.0, 0.0, 0.25)[0])
    # the low-voltage root is a solution too, and is found from a start near it
    low, ok, _ = solve_power_flow(ybus, [0.0, -0.8], [0.0, 0.0], [1.0, 0.0], [0], tolerance=1e-12,
                                  start=[1.0, 0.2 - 0.2j])
    assert ok and abs(low[1]) == pytest.approx(np.hypot(0.5 * (1 - np.sqrt(1 - 0.16)), 0.2))
    _, ok, iterations = solve_power_flow(ybus, [0.0, -5.0], [0.0, 0.0], [1.0, 0.0], [0], max_iterations=7)
    assert not ok and iterations == 7
    # at zero voltage the equations are singular: the iteration says so and does not go on
    with pytest.raises(RuntimeError, match="cannot continue"), np.errstate(all="ignore"):
        newton_step(ybus, np.array([1.0, 0.0], complex), np.array([0.0, -0.8]), np.zeros(2),
                    np.array([1]), np.array([1]))


def test_large_systems_are_solved_within_a_memory_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Above the limits the Newton systems are not factorised but solved
    iteratively, with the same result; a system the iterative method cannot
    solve ends the run with "size-limit" and no solution is claimed."""
    rng = np.random.default_rng(4)
    n = 60
    graph = erdos_renyi(n, 6.0, seed=8)
    voltage = np.where(rng.random(n) < 0.3, 1.0, 0.0)
    voltage[0] = 1.0
    params = {"active": np.where(voltage > 0, 0.05, -0.02), "reactive": np.where(voltage > 0, 0.0, -0.005),
              "voltage": voltage, "r_over_x": 0.2, "tolerance": 1e-10}
    for isolated in np.flatnonzero(np.diff(graph.indptr) == 0):
        params["voltage"][isolated] = 1.0
    exact = simulate("PM-150", graph, params)
    assert exact.stop_reason == "absorbed"
    monkeypatch.setattr(e13_power, "DIRECT_LIMIT", 0)
    monkeypatch.setattr(e13_power, "FILL_BUDGET", 0)
    iterative = simulate("PM-150", graph, params)
    assert iterative.stop_reason == "absorbed" and iterative.scalars["converged"] == 1
    assert iterative.node["voltage"] == pytest.approx(exact.node["voltage"], abs=1e-8)
    assert iterative.node["angle"] == pytest.approx(exact.node["angle"], abs=1e-8)
    # a long chain is too badly conditioned for the few iterative steps allowed here
    monkeypatch.setattr(e13_power, "ITERATIVE_STEPS", 50)
    chain = simulate("PM-150", path(400), {"active": [0.0] + [-1e-6] * 399, "reactive": [0.0] * 400,
                                           "voltage": [1.0] + [0.0] * 399})
    assert chain.stop_reason == "size-limit" and chain.scalars["converged"] == 0
    with pytest.raises(e13_power.SystemTooLarge, match="too large"):
        e13_power.solve_linear(sp.diags_array([np.ones(399), -2.0 * np.ones(400), np.ones(399)],
                                              offsets=[-1, 0, 1], format="csc"), np.ones(400))
    monkeypatch.undo()
    whole = simulate("PM-150", path(400), {"active": [0.0] + [-1e-6] * 399, "reactive": [0.0] * 400,
                                           "voltage": [1.0] + [0.0] * 399})
    assert whole.stop_reason == "absorbed"
