"""Backpressure scheduling (PM-157), unslotted ALOHA random access (PM-281)
and belief propagation on trees (PM-289) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_aloha import RandomAccessEngine
from unde.engines.e4_beliefs import BeliefPropagationEngine
from unde.engines.e9_backpressure import BackpressureEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "random_regular", "args": {"n": 30, "k": 3}, "seed": 3})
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


# a tree of 15 nodes: node i hangs below node (i - 1) // 2
TREE = "\n".join(f"{(i - 1) // 2} {i}" for i in range(1, 15))
# the four nodes of the source's example in a row, links pointing down from node 0
CHAIN = "0 1\n1 2\n2 3"
# four nodes in a row, without directions
LINE = "0 1\n1 2\n2 3\n"

# model, network (None: no network; "regular": random regular, 30 nodes; else an edge list),
# directed, request fields, time label, stop reason
CASES: list[tuple[str, str | None, bool, dict[str, Any], str, str]] = [
    ("PM-157", "regular", False, {"max_time": 300}, "Slot", "time-limit"),
    ("PM-157", LINE, False, {"max_time": 400, "params": {"arrival_rate": 0.3, "sources": [3],
                                                         "constraint": "none"}}, "Slot", "time-limit"),
    ("PM-157", "regular", False, {"max_time": 200, "params": {"destinations": [0, 7], "service_probability": 0.5,
                                                              "arrival_rate": 0.002}}, "Slot", "time-limit"),
    ("PM-281", None, False, {"max_time": 3400.0}, "Time", "time-limit"),
    ("PM-281", None, False, {"max_time": 3400.0, "params": {"users": 2000}}, "Time", "size-limit"),
    ("PM-289", TREE, False, {"initial": {"mode": "nodes", "nodes": [11]}}, "Step", "absorbed"),
    ("PM-289", TREE, False, {"initial": {"mode": "random", "count": 2}, "params": {"schedule": "random"}},
     "Step", "absorbed"),
    ("PM-289", CHAIN, True, {"initial": {"mode": "nodes", "nodes": [3]}, "params": {"evidence": [0, 0, 1]}},
     "Step", "absorbed"),
]


@pytest.mark.parametrize(("model", "text", "directed", "fields", "label", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, text: str | None, directed: bool,
                                   fields: dict[str, Any], label: str, why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == []
    assert info["needs_max_time"] is (model != "PM-289")
    assert info["init_modes"] == (["random", "nodes"] if model == "PM-289" else [])
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if model == "PM-281" else ["static"])
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/test_batch17_")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if text is not None:
        body["network_id"] = _network(client) if text == "regular" else _upload(client, text, directed)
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    if model == "PM-157":
        assert scalars["slots"] == fields["max_time"]
        assert scalars["n_destinations"] == len(params.get("destinations", [0]))
        assert scalars["packets_arrived"] == scalars["packets_delivered"] + scalars["packets_in_network"]
        assert scalars["packets_arrived"] > 0
        if text == LINE:
            # one source three links away sending 0.3 packets per slot over links that may all work at once
            assert scalars["n_nodes"] == 4 and scalars["n_links"] == 6
            assert scalars["packets_delivered"] > 0.2 * 400
    elif model == "PM-281":
        assert scalars["users"] == params.get("users", 162)
        assert scalars["packets_sent"] >= scalars["packets_delivered"] + scalars["packets_lost"]
        assert scalars["packets_delivered"] <= scalars["messages"]
        if why == "time-limit":
            # 162 users offer 0.0918 packets per packet duration; 100 000 packet durations
            assert scalars["offered_utilization"] == pytest.approx(162 * 0.034 / 60)
            assert scalars["utilization"] == pytest.approx(scalars["offered_utilization"], rel=0.1)
            assert scalars["traffic"] > scalars["utilization"]
        else:
            assert scalars["packets_waiting"] > 20_000
    else:
        assert bool(scalars["converged"])
        if text is CHAIN:
            # node 3 is seen to have the third value
            assert scalars["n_nodes"] == 4 and scalars["evidence_nodes"] == 1
            assert scalars["messages_changed"] == 3 and scalars["steps_with_changes"] == 3
        else:
            assert scalars["n_nodes"] == 15 and scalars["n_values"] == 3 and scalars["depth_of_tree"] == 3
            assert scalars["evidence_nodes"] == fields["initial"].get("count", 1)
    stored = client.get(f"/api/results/{done['result_id']}")
    assert stored.status_code == 200, stored.text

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
    tree = _upload(client, TREE)
    # no end state: a time limit is required
    assert "time limit" in errors({"model": "PM-157", "network_id": net})
    assert "time limit" in errors({"model": "PM-281"})
    # on these one-way links packets from nodes 1 and 2 cannot get to node 0
    arrows = _upload(client, "0 1\n1 2", directed=True)
    assert errors({"model": "PM-157", "network_id": arrows, "max_time": 10})
    assert client.post("/api/experiments/check", json={"model": "PM-157", "network_id": arrows, "max_time": 10,
                                                       "params": {"destinations": [2]}}).json()["ok"]
    assert errors({"model": "PM-157", "network_id": net, "max_time": 10, "params": {"destinations": [30]}})
    assert errors({"model": "PM-157", "network_id": net, "max_time": 10, "params": {"service_probability": 0}})
    assert errors({"model": "PM-281", "network_id": net, "max_time": 10})
    assert errors({"model": "PM-281", "max_time": 10, "params": {"users": 2.5}})
    # a network with a cycle is not a tree
    assert "tree" in errors({"model": "PM-289", "network_id": net})
    assert errors({"model": "PM-289", "network_id": tree, "params": {"prior": [0.5, 0.2]}})
    assert errors({"model": "PM-289", "network_id": tree, "params": {"evidence": [1, 1]}})
    assert client.post("/api/experiments/check", json={"model": "PM-289", "network_id": tree}).json()["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    for model, code, kind, cls in (("PM-157", "E9", "backpressure", BackpressureEngine),
                                   ("PM-281", "E1", "random-access", RandomAccessEngine),
                                   ("PM-289", "E4", "belief-propagation", BeliefPropagationEngine)):
        spec = unde.models.get(model)
        assert spec.engine == code and isinstance(engine_for(code, spec.rule), cls)
        assert engine_for(code, spec.rule) is RULE_ENGINES[code, kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    assert "PM-157" not in unde.models.BLOCKED and "PM-281" not in unde.models.BLOCKED
    assert "PM-289" not in unde.models.BLOCKED


def test_explanations_name_the_rules_and_the_hints() -> None:
    g = unde.graphs.random_regular(30, 3, seed=3)
    routing = unde.explain("PM-157", g)
    assert routing.steps and routing.watch
    assert any("Theorem 3.2" in t for t in routing.thresholds)
    assert any("needs a time limit" in s for s in routing.steps)
    # 29 senders at 0.05 packets per slot are more than one node can receive
    heavy = unde.explain("PM-157", g, {"arrival_rate": 0.05})
    assert any("must grow without end" in t for t in heavy.thresholds)

    radio = unde.explain("PM-281")
    assert any("needs a time limit" in s for s in radio.steps)
    assert any("324 users" in t for t in radio.thresholds)
    assert any("Above the limit" in t for t in unde.explain("PM-281", None, {"users": 400}).thresholds)
    assert any("are short" in t for t in unde.explain("PM-281", None, {"retransmission_spread": 5}).thresholds)

    tree = unde.StaticGraph.from_edges(15, [(i - 1) // 2 for i in range(1, 15)], list(range(1, 15)))
    beliefs = unde.explain("PM-289", tree)
    assert any("No time limit" in s for s in beliefs.steps)
    assert any("15 variables with 3 values" in t and "3 links" in t for t in beliefs.thresholds)
    assert beliefs.steps != routing.steps != radio.steps


def test_runs_are_reproducible() -> None:
    g = unde.graphs.random_regular(30, 3, seed=1)
    a = unde.simulate("PM-157", g, seed=4, max_time=200)
    b = unde.simulate("PM-157", g, seed=4, max_time=200)
    assert np.array_equal(a.node["queue"], b.node["queue"]) and a.scalars == b.scalars
    c = unde.simulate("PM-281", seed=4, max_time=1000.0)
    d = unde.simulate("PM-281", seed=4, max_time=1000.0)
    assert c.scalars == d.scalars and c.scalars["packets_delivered"] > 0
    tree = unde.StaticGraph.from_edges(15, [(i - 1) // 2 for i in range(1, 15)], list(range(1, 15)))
    ens = unde.ensemble("PM-289", tree, {"schedule": "random"}, initial=[11], n=6, seed=2)
    assert np.all(ens.scalars["converged"] == 1)
    # the settled beliefs do not depend on the order of the updates
    assert np.ptp(ens.scalars["root_belief_0"]) < 1e-12
