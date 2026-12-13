"""Three models through the web service: randomized gossip averaging
(PM-235), distributed subgradient consensus (PM-290) and the model of
expressed and private opinions (PM-268).  Catalogue entry, check before the
run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e3_consensus import (
    ConsensusSubgradientEngine,
    ExpressedPrivateEngine,
    GossipAveragingEngine,
)


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "random_regular", "args": {"n": 60, "k": 3}, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _upload(client: TestClient, text: str, directed: bool = False, weighted: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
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
    ("PM-235", {}, "Clock ticks", "absorbed"),
    ("PM-235", {"params": {"contact": "metropolis"}, "initial": {"mode": "nodes", "nodes": [0, 7]},
                "max_steps": 20}, "Clock ticks", "step-limit"),
    ("PM-235", {"params": {"contact": "max-degree"}, "initial": {"mode": "random", "count": 6}},
     "Clock ticks", "absorbed"),
    ("PM-290", {}, "Round", "step-limit"),
    ("PM-290", {"params": {"alpha": 0.05}, "initial": {"mode": "random", "count": 10}, "max_steps": 300},
     "Round", "step-limit"),
    ("PM-268", {}, "Round", "absorbed"),
    ("PM-268", {"params": {"susceptibility": 0.9, "resilience": 0.3, "self_weight": 0.1,
                           "public_opinion": "global"}, "initial": {"mode": "random", "count": 12},
                "max_steps": 3}, "Round", "step-limit"),
    ("PM-268", {"params": {"public_opinion": "local-weighted", "susceptibility": 1.0}}, "Round", "absorbed"),
]


@pytest.mark.parametrize(("model", "fields", "label", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert info["init_modes"] == ["random-values", "random", "nodes"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] in ("full", "sections")
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": _network(client), **fields}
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
    start = fields.get("initial", {})
    assert scalars["n_nodes"] == 60
    if model == "PM-235":
        # the sum of the values never changes: with marked nodes the average is their share
        if start:
            marked = len(start["nodes"]) if start["mode"] == "nodes" else start["count"]
            assert abs(scalars["average"] - marked / 60) < 1e-12
        assert abs(scalars["mean_value"] - scalars["average"]) < 1e-12
        assert 0.0 < scalars["second_eigenvalue"] < 1.0
        assert bool(scalars["agreed"]) == (why == "absorbed")
        assert scalars["clock_ticks"] == (20 * 60 if why == "step-limit" else scalars["clock_ticks"])
        assert scalars["clock_ticks"] % 60 == 0
    elif model == "PM-290":
        assert scalars["step_size"] == params.get("alpha", 0.01)
        assert scalars["rounds"] == fields.get("max_steps", 1000)
        assert scalars["optimum_low"] <= scalars["optimum_high"]
        assert scalars["cost_gap_at_mean"] >= -1e-12 and scalars["cost_gap_at_time_average"] >= -1e-12
        assert scalars["lowest_estimate"] <= scalars["mean_estimate"] <= scalars["highest_estimate"]
        # after these many rounds the mean estimate is close to a minimiser of the summed cost
        assert scalars["optimum_low"] - 0.1 <= scalars["mean_estimate"] <= scalars["optimum_high"] + 0.1
    else:
        assert bool(scalars["settled"]) == (why == "absorbed")
        assert scalars["lowest_private"] <= scalars["mean_private"] <= scalars["highest_private"]
        assert scalars["lowest_expressed"] <= scalars["mean_expressed"] <= scalars["highest_expressed"]
        assert scalars["mean_gap"] <= scalars["largest_gap"] + 1e-15
        if params.get("susceptibility") == 1.0:
            # nobody is attached to the first opinion: all opinions, private and expressed, agree
            assert scalars["private_spread"] < 1e-9 and scalars["expressed_spread"] < 1e-9
        if why == "absorbed" and "susceptibility" not in params:
            # equal resilience: the expressed opinions are closer together than the private ones
            assert scalars["expressed_spread"] < scalars["private_spread"]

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
    directed = _upload(client, "0 1\n1 2\n2 0", directed=True)
    # pairwise averaging and the subgradient method need links that work both ways
    assert "undirected" in errors({"model": "PM-235", "network_id": directed})
    assert "undirected" in errors({"model": "PM-290", "network_id": directed})
    assert "greater than 0" in errors({"model": "PM-290", "network_id": net, "params": {"alpha": 0.0}})
    # opinions: the listening network may be directed; the parameters are shares
    assert client.post("/api/experiments/check", json={"model": "PM-268", "network_id": directed}).json()["ok"]
    assert "<= 1" in errors({"model": "PM-268", "network_id": net, "params": {"susceptibility": 1.2}})
    assert "one per node" in errors({"model": "PM-268", "network_id": net, "params": {"resilience": [0.5, 0.5]}})
    # pairwise averaging: a node without links could never take part
    lonely = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 30, "mean_degree": 1.0}, "seed": 1})
    assert lonely.status_code == 200, lonely.text
    assert "no links" in errors({"model": "PM-235", "network_id": str(lonely.json()["id"])})


def test_rules_are_dispatched_to_their_engines() -> None:
    gossip, subgradient, opinion = (unde.models.get(m) for m in ("PM-235", "PM-290", "PM-268"))
    assert isinstance(engine_for("E3", gossip.rule), GossipAveragingEngine)
    assert engine_for("E3", gossip.rule) is RULE_ENGINES["E3", "gossip-averaging"]
    assert isinstance(engine_for("E3", subgradient.rule), ConsensusSubgradientEngine)
    assert isinstance(engine_for("E3", opinion.rule), ExpressedPrivateEngine)
    for spec in (gossip, subgradient, opinion):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    # the earlier linear-operator models keep their engine
    assert engine_for("E3", unde.models.get("PM-047").rule) is not engine_for("E3", opinion.rule)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    for model in ("PM-235", "PM-290", "PM-268"):
        told = unde.explain(model, g)
        assert told.steps and told.watch and told.thresholds
    assert any("eigenvalue" in t for t in unde.explain("PM-235", g).thresholds)
    assert any("time limit" in s or "limit" in s for s in unde.explain("PM-290", g).steps)
    # the earlier opinion models keep their own text
    assert unde.explain("PM-047", g).steps != unde.explain("PM-268", g).steps


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-235", g, seed=4, max_steps=10)
    b = unde.simulate("PM-235", g, seed=4, max_steps=10)
    assert np.array_equal(a.node["value"], b.node["value"])
    assert abs(a.node["value"].sum() - a.node["initial_value"].sum()) < 1e-12
    c = unde.simulate("PM-290", g, seed=4, max_steps=50)
    d = unde.simulate("PM-290", g, seed=4, max_steps=50)
    assert np.array_equal(c.node["estimate"], d.node["estimate"])
    e = unde.simulate("PM-268", g, seed=4)
    f = unde.simulate("PM-268", g, seed=4)
    assert np.array_equal(e.node["private_opinion"], f.node["private_opinion"])
    assert np.array_equal(e.node["expressed_opinion"], f.node["expressed_opinion"])
