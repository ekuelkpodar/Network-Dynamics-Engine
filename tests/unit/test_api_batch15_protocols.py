"""Three models through the web service: Push-Sum gossip (PM-294), block
propagation (PM-295) and path-vector routing on the stable paths problem
(PM-299).  Catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_protocols import BlockPropagationEngine, PathVectorEngine
from unde.engines.e3_pushsum import PushSumEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "random_regular", "args": {"n": 60, "k": 3}, "seed": 3})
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
    ("PM-294", {}, "Round", "absorbed"),
    ("PM-294", {"params": {"mechanism": "neighbour", "loss": 0.2}, "initial": {"mode": "nodes", "nodes": [0, 7]},
                "max_steps": 20}, "Round", "step-limit"),
    ("PM-294", {"params": {"mechanism": "flooding"}, "initial": {"mode": "random", "count": 6}},
     "Round", "absorbed"),
    ("PM-295", {"max_time": 30000.0}, "Time", "time-limit"),
    ("PM-295", {"params": {"block_interval": 20.0, "relay_delay": 2.0}, "max_time": 4000.0},
     "Time", "time-limit"),
    ("PM-299", {"max_steps": 400}, "Messages processed", "step-limit"),
    ("PM-299", {"params": {"instance": "good-gadget", "schedule": "round-robin"}},
     "Messages processed", "absorbed"),
    ("PM-299", {"params": {"instance": "custom", "paths": [1, 0, -1, 2, 1, 0, -1, 2, 0]}},
     "Messages processed", "absorbed"),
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
    assert info["needs_max_time"] is (model == "PM-295") and info["single_start"] is False
    assert info["init_modes"] == (["random-values", "random", "nodes"] if model == "PM-294" else [])
    assert spec["source"]["implemented_from"] and spec["source"]["read"] in ("full", "sections")
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if model == "PM-299" else ["static"])
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if model != "PM-299":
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    if model == "PM-294":
        assert scalars["n_nodes"] == 60
        start = fields.get("initial", {})
        if start:
            marked = len(start["nodes"]) if start["mode"] == "nodes" else start["count"]
            assert abs(scalars["average"] - marked / 60) < 1e-12
        # nothing is lost: the sums still add up to n x the average, the weights to n
        assert abs(scalars["total_sum"] - 60 * scalars["average"]) < 1e-9
        assert abs(scalars["total_weight"] - 60.0) < 1e-9
        assert bool(scalars["agreed"]) == (why == "absorbed")
        if why == "absorbed":
            assert scalars["largest_relative_error"] < 1e-9
        else:
            assert scalars["rounds"] == 20
    elif model == "PM-295":
        assert scalars["n_nodes"] == 60
        assert scalars["blocks_found"] == scalars["chain_height"] + scalars["blocks_off_chain"] > 0
        assert 0 <= scalars["forked_heights"] <= scalars["blocks_off_chain"]
        assert 0.0 <= scalars["fork_rate"] <= 1.0
        if params:
            # a block every 20 with about 8 needed to reach a node: forks are common
            assert scalars["forked_heights"] > 10 and 0.1 < scalars["fork_rate"] < 0.6
    else:
        solvable = {"bad-gadget": 0, "good-gadget": 1, "custom": 1}[params.get("instance", "bad-gadget")]
        assert scalars["n_stable_assignments"] == solvable
        assert bool(scalars["converged"]) == (why == "absorbed") == bool(scalars["assignment_is_stable"])
        assert (scalars["messages_waiting"] == 0) == (why == "absorbed")
        if why == "step-limit":
            assert scalars["messages_processed"] == 400 and scalars["path_changes"] > 100
        else:
            assert scalars["nodes_with_path"] == scalars["n_nodes"] - 1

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
    assert "undirected" in errors({"model": "PM-294", "network_id": directed})
    assert "undirected" in errors({"model": "PM-295", "network_id": directed, "max_time": 10.0})
    assert "below 1" in errors({"model": "PM-294", "network_id": net, "params": {"loss": 1.0}})
    # block propagation has no natural end
    assert "time limit" in errors({"model": "PM-295", "network_id": net})
    assert "greater than 1" in errors({"model": "PM-295", "network_id": net, "max_time": 10.0,
                                       "params": {"block_interval": 1.0}})
    # the stable paths problem brings its own graph
    assert "no network" in errors({"model": "PM-299", "network_id": net})
    assert "origin" in errors({"model": "PM-299", "params": {"instance": "custom", "paths": [1, 2]}})
    # 'neighbour': a node without links has nobody to send to
    lonely = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 30, "mean_degree": 1.0}, "seed": 1})
    assert lonely.status_code == 200, lonely.text
    body = {"model": "PM-294", "network_id": str(lonely.json()["id"]), "params": {"mechanism": "neighbour"}}
    assert "no links" in errors(body)
    assert client.post("/api/experiments/check", json={**body, "params": {}}).json()["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    push, blocks, paths = (unde.models.get(m) for m in ("PM-294", "PM-295", "PM-299"))
    assert isinstance(engine_for("E3", push.rule), PushSumEngine)
    assert engine_for("E3", push.rule) is RULE_ENGINES["E3", "push-sum"]
    assert isinstance(engine_for("E1", blocks.rule), BlockPropagationEngine)
    assert isinstance(engine_for("E1", paths.rule), PathVectorEngine)
    for spec in (push, blocks, paths):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    # the earlier models of the same engines keep theirs
    assert engine_for("E3", unde.models.get("PM-235").rule) is not engine_for("E3", push.rule)
    assert engine_for("E1", unde.models.get("PM-003").rule) is not engine_for("E1", blocks.rule)


def test_explanations_name_the_rule_and_the_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    for model in ("PM-294", "PM-295"):
        told = unde.explain(model, g)
        assert told.steps and told.watch and told.thresholds
    assert any("potential" in t for t in unde.explain("PM-294", g).thresholds)
    assert any("Eq. 2" in t for t in unde.explain("PM-295", g).thresholds)
    # a model that needs a time limit says so
    assert any("time limit" in s for s in unde.explain("PM-295", g).steps)
    told = unde.explain("PM-299")
    assert told.steps and told.watch and any("no stable assignment" in t for t in told.thresholds)
    assert unde.explain("PM-235", g).steps != unde.explain("PM-294", g).steps


def test_runs_are_reproducible() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-294", g, seed=4, max_steps=10)
    b = unde.simulate("PM-294", g, seed=4, max_steps=10)
    assert np.array_equal(a.node["estimate"], b.node["estimate"])
    assert abs(a.node["sum"].sum() - a.node["initial_value"].sum()) < 1e-12
    c = unde.simulate("PM-295", g, seed=4, max_time=20000.0)
    d = unde.simulate("PM-295", g, seed=4, max_time=20000.0)
    assert np.array_equal(c.node["head_block"], d.node["head_block"]) and c.scalars == d.scalars
    e = unde.simulate("PM-299", seed=4, max_steps=300)
    f = unde.simulate("PM-299", seed=4, max_steps=300)
    assert np.array_equal(e.node["path_rank"], f.node["path_rank"]) and e.scalars == f.scalars
    ens = unde.ensemble("PM-299", params={"instance": "disagree"}, n=20, seed=1, max_steps=2000)
    assert set(np.unique(ens.scalars["converged"])) == {0, 1}
