"""The power dispatch cascade (PM-081) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble; the refusals of its engine; and the two models of the
same package that are blocked (PM-127, PM-128)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import ensemble, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e7_dispatch import dispatch, line_flows, tree_case
from unde.engines.e13_network_solver import dc_power_flow, edge_list
from unde.run.config import InitSpec
from unde.substrates import lattice, path
from unde.substrates.static import StaticGraph

# a 4 x 4 grid: generators at two opposite corners, load at every other node
_CAPACITY = [8.0] + [0.0] * 14 + [8.0]
_DEMAND = [0.0] + [1.0] * 14 + [0.0]
_GRID_PARAMS: dict[str, Any] = {"capacity": _CAPACITY, "demand": _DEMAND, "limit": [3.0]}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def grid(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "lattice",
                                              "args": {"shape": [4, 4], "periodic": False}})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


CASES: list[dict[str, Any]] = [
    {"params": _GRID_PARAMS},
    {"params": {**_GRID_PARAMS, "level": 0.8, "p1": 0.5, "limit": [1.5] * 24}},
    {"params": {**_GRID_PARAMS, "level": 1.2, "gamma": 1.5, "margin": 0.05, "W": 10.0}},
]


@pytest.mark.parametrize("fields", CASES, ids=[f"PM-081-{i}" for i in range(len(CASES))])
def test_grid_package_model_through_the_service(client: TestClient, grid: str,
                                                fields: dict[str, Any]) -> None:
    detail = client.get("/api/models/PM-081")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Round" and not spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and len(spec["rule"]["states"]) == 5

    body = {"model": "PM-081", "seed": 5, "network_id": grid, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                             if k in ("model", "params", "network_id")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any("no time limit is needed" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Round"
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] == "absorbed" and 0.0 <= done["scalars"]["load_shed"] <= 1.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_model_does_not_allow(client: TestClient, grid: str) -> None:
    base = {"model": "PM-081", "network_id": grid}
    for params in ({},  # the three lists have no default
                   {**_GRID_PARAMS, "demand": [0.0] * 16},
                   {**_GRID_PARAMS, "capacity": [-1.0, *_CAPACITY[1:]]},
                   {**_GRID_PARAMS, "limit": [0.0]},
                   {**_GRID_PARAMS, "p1": 1.5},
                   {**_GRID_PARAMS, "gamma": 0.5},
                   {**_GRID_PARAMS, "gamma": 2.5},
                   {**_GRID_PARAMS, "margin": 1.0},
                   {**_GRID_PARAMS, "level": 0.0},
                   {**_GRID_PARAMS, "W": 0.0}):
        bad = client.post("/api/experiments/check", json={**base, "params": params}).json()
        assert not bad["ok"], params
    assert not client.post("/api/experiments/check",
                           json={"model": "PM-081", "params": _GRID_PARAMS}).json()["ok"]
    # lists of the wrong length are found when the run is set up on the network
    for params in ({**_GRID_PARAMS, "capacity": _CAPACITY[:-1]}, {**_GRID_PARAMS, "limit": [1.0, 2.0]}):
        refused = client.post("/api/runs", json={**base, "params": params})
        assert refused.status_code in (400, 422), refused.text
        assert "one value per" in refused.text


def test_spec_is_complete_and_dispatched_and_the_others_are_blocked() -> None:
    spec = models.get("PM-081")
    assert spec.engine == "E7" and spec.rule.kind == "dispatch-cascade"
    assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[("E7", "dispatch-cascade")]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert spec.source.read == "full" and not spec.source.substitute
    for p in spec.params:
        if p.kind == "vector":
            assert p.default is None and p.default_origin == "none"
        else:
            assert p.default_origin == "source" and p.default_reason
    for blocked in ("PM-127", "PM-128"):
        assert "review" in models.BLOCKED[blocked]
        with pytest.raises(KeyError, match="not implemented"):
            models.get(blocked)


def test_runs_repeat_with_the_seed() -> None:
    graph = lattice([4, 4], periodic=False)
    params = {**_GRID_PARAMS, "level": 0.9, "gamma": 1.8, "p1": 0.5, "limit": [1.5]}
    a, b, c = (simulate("PM-081", graph, params, seed=s) for s in (4, 4, 5))
    assert a.scalars == b.scalars and a.scalars != c.scalars
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])
    many = ensemble("PM-081", graph, params, n=3, seed=1)
    one = simulate("PM-081", graph, params, seed=1, realisation=2)
    assert many.scalars["load_shed"][2] == one.scalars["load_shed"]
    # without fluctuation and with p1 = 1 nothing is random
    fixed = [simulate("PM-081", graph, _GRID_PARAMS, seed=s).scalars for s in (1, 2)]
    assert fixed[0] == fixed[1]


def test_flows_are_those_of_the_dc_power_flow_engine() -> None:
    """The engine takes its line flows from the kernel of E13; on a whole
    network they are the flows :func:`dc_power_flow` gives for the same injections."""
    rng = np.random.default_rng(3)
    base = lattice([4, 5], periodic=False)
    eu0, ev0, _ = edge_list(base)
    graph = StaticGraph.from_edges(20, eu0, ev0, rng.uniform(0.5, 2.0, eu0.size))
    eu, ev, b = edge_list(graph)
    capacity = np.zeros(20)
    capacity[[0, 19]] = 10.0
    demand = np.where(capacity > 0, 0.0, 1.0)
    every = np.ones(eu.size, np.bool_)
    gen, served = dispatch(20, eu, ev, b, np.full(eu.size, 50.0), every, capacity, demand, 100.0)
    assert served == pytest.approx(demand) and gen.sum() == pytest.approx(18.0)
    injection = gen - served
    injection -= injection.sum() / 20  # remove the rounding of the balance
    flow = line_flows(20, eu, ev, b, every, injection)
    assert flow == pytest.approx(dc_power_flow(graph, injection)["line_flow"], abs=1e-9)
    # lines out of service carry nothing, and a part cut off from every generator gets nothing
    chain = path(4)
    cu, cv, cb = edge_list(chain)
    live = np.array([True, False, True])
    gen, served = dispatch(4, cu, cv, cb, np.full(3, 9.0), live, np.array([5.0, 0, 0, 0]),
                           np.array([0, 1.0, 1.0, 1.0]), 100.0)
    assert served == pytest.approx([0.0, 1.0, 0.0, 0.0]) and gen == pytest.approx([1.0, 0, 0, 0])
    assert line_flows(4, cu, cv, cb, live, gen - served) == pytest.approx([1.0, 0.0, 0.0])


def test_limits_and_refusals_of_the_engine() -> None:
    chain = path(3)  # generator - load - load, lines 0-1 and 1-2
    params = {"capacity": [10.0, 0.0, 0.0], "demand": [0.0, 1.0, 1.0], "level": 0.4,
              "limit": [5.0, 2.0]}
    r = simulate("PM-081", chain, params)
    # demand 2 at each load; the outer line (limit 2) is at its limit, goes out, and one load is lost
    assert r.stop_reason == "absorbed" and r.scalars["lines_out"] == 1
    assert r.scalars["load_shed"] == pytest.approx(0.5) and len(r.t) == 3
    assert r.node["final_state"].tolist() == [0, 1, 3]
    assert r.node["served"] == pytest.approx([0.0, 2.0, 0.0])
    # the step limit ends a run as well
    r = simulate("PM-081", chain, params, max_steps=1)
    assert r.stop_reason == "step-limit" and r.scalars["lines_out"] == 1
    # a price of load shed below the cost of generation serves nothing
    r = simulate("PM-081", chain, {**params, "W": 0.5})
    assert r.scalars["load_shed"] == pytest.approx(1.0) and r.scalars["lines_out"] == 0
    # a node can be generator and load at once
    r = simulate("PM-081", chain, {**params, "demand": [1.0, 1.0, 0.0], "level": 0.5})
    assert r.scalars["load_shed"] == 0.0 and r.node["served"] == pytest.approx([2.5, 2.5, 0.0])
    assert r.events["line_flow"] == pytest.approx([2.5, 0.0])
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-081", chain, {**params, "capacity": [1.0, 0.0]})
    with pytest.raises(ValueError, match="one value per line"):
        simulate("PM-081", path(5), {"capacity": [1.0, 0, 0, 0, 0], "demand": [0, 1.0, 1, 1, 1],
                                     "limit": [1.0, 2.0]})
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-081", StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -1.0]), params)
    with pytest.raises(ValueError, match="at least one line"):
        simulate("PM-081", StaticGraph.from_edges(3, [], []), {**params, "limit": [1.0]})
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-081", StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), params)
    with pytest.raises(ValueError, match="4 to 7"):
        tree_case(8)
    # the model has no free initial condition: one is ignored, as for the other solvers
    assert simulate("PM-081", chain, params, initial=InitSpec()).scalars["lines_out"] == 1
