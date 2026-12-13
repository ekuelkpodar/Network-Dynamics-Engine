"""Three models of learning through the web service: logit response dynamics
(PM-114), learning from neighbours (PM-272) and regret matching (PM-303).
Catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_games import MatrixGameEngine
from unde.engines.e1_neighbour_learning import NeighbourLearningEngine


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


_TWO = ["strategy 0", "strategy 1"]
_ACTIONS = ["known action", "new action"]
_RPS = [0, -1, 1, 1, 0, -1, -1, 1, 0]
_BELIEFS = [0.3 + 0.4 * ((7 * i) % 60) / 60 for i in range(60)]
# model, request fields, time label, node states of the catalogue entry, stop reason, time limit needed
CASES: list[tuple[str, dict[str, Any], str, list[str], str, bool]] = [
    ("PM-114", {"max_time": 12.0}, "Time", _TWO, "time-limit", True),
    ("PM-114", {"params": {"payoffs": [5, 0, 3, 4], "beta": 0.5, "start": "uniform"}, "max_time": 6.0},
     "Time", _TWO, "time-limit", True),
    ("PM-114", {"params": {"payoffs": _RPS}, "initial": {"mode": "random", "count": 20}, "max_time": 5.0},
     "Time", _TWO, "time-limit", True),
    ("PM-303", {"initial": {"mode": "random", "count": 25}, "max_steps": 60}, "Time", _TWO, "", False),
    ("PM-303", {"params": {"payoffs": _RPS, "start": "uniform", "inertia": 1.5}, "max_steps": 80},
     "Time", _TWO, "step-limit", False),
    ("PM-303", {"params": {"payoffs": [1, 0, 0, 1], "start": "uniform"}}, "Time", _TWO, "absorbed", False),
    ("PM-272", {"initial": {"mode": "random", "count": 8}, "max_steps": 150}, "Period", _ACTIONS, "", False),
    ("PM-272", {"params": {"truth": "worse", "success": 0.7}, "initial": {"mode": "nodes", "nodes": [1, 2, 3]}},
     "Period", _ACTIONS, "absorbed", False),
    ("PM-272", {"initial": {"mode": "values", "values": _BELIEFS}, "max_steps": 100}, "Period", _ACTIONS,
     "", False),
]


@pytest.mark.parametrize(("model", "fields", "label", "states", "why", "needs_time"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   states: list[str], why: str, needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == states
    assert info["needs_max_time"] is needs_time and info["single_start"] is False
    assert info["init_modes"] == (["random", "nodes", "values"] if model == "PM-272" else ["random", "nodes"])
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert n_frames > 0 and done["stop_reason"] and done["scalars"] and done["result_id"]
    if why:
        assert done["stop_reason"] == why
    scalars = done["scalars"]
    if model == "PM-272":
        assert scalars["final_new_action"] + scalars["final_known_action"] == 60
        assert done["stop_reason"] in ("absorbed", "step-limit")
        assert (done["stop_reason"] == "absorbed") == bool(scalars["all_known_action"])
    else:
        k = scalars["n_strategies"]
        assert k == (3 if fields.get("params", {}).get("payoffs") == _RPS else 2)
        assert sum(scalars[f"final_strategy_{v}"] for v in range(k)) == 60
        # three strategies: the run names its own node states
        assert init["states"] == [f"strategy {v}" for v in range(k)]
    if model == "PM-303":
        assert scalars["largest_regret"] >= 0.0
        assert (done["stop_reason"] == "absorbed") == bool(scalars["settled"])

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
    weighted = _upload(client, "0 1 2.5\n1 2 1.0\n2 0 1.0", weighted=True)
    # logit response: a time limit, an undirected network, a square payoff matrix, beta >= 0
    assert "time limit" in errors({"model": "PM-114", "network_id": net})
    assert "undirected" in errors({"model": "PM-114", "network_id": directed, "max_time": 1})
    assert "square payoff matrix" in errors({"model": "PM-114", "network_id": net, "max_time": 1,
                                             "params": {"payoffs": [1, 0, 2]}})
    assert "beta" in errors({"model": "PM-114", "network_id": net, "max_time": 1, "params": {"beta": -1}})
    heavy = client.post("/api/runs", json={"model": "PM-114", "network_id": weighted, "max_time": 1})
    assert heavy.status_code == 422 and "without link weights" in heavy.text
    # regret matching: the inertia must exceed 1; undirected
    assert "greater than 1" in errors({"model": "PM-303", "network_id": net, "params": {"inertia": 1.0}})
    assert "undirected" in errors({"model": "PM-303", "network_id": directed})
    # learning from neighbours: theta strictly between 1/2 and 1, beliefs strictly inside (0, 1);
    # one-sided observation (a directed network) is allowed
    assert "between 1/2 and 1" in errors({"model": "PM-272", "network_id": net, "params": {"success": 0.5}})
    assert "between 0 and 1" in errors({"model": "PM-272", "network_id": net,
                                        "params": {"prior_others": 0.0}})
    one_sided = client.post("/api/experiments/check", json={"model": "PM-272", "network_id": directed}).json()
    assert one_sided["ok"], one_sided
    short = client.post("/api/runs", json={"model": "PM-272", "network_id": net,
                                           "initial": {"mode": "values", "values": [0.5, 0.5]}})
    assert short.status_code == 422 and "one starting belief per node" in short.text
    sure = client.post("/api/runs", json={"model": "PM-272", "network_id": net,
                                          "initial": {"mode": "values", "values": [1.0] * 60}})
    assert sure.status_code == 422 and "strictly between 0 and 1" in sure.text


def test_rules_are_dispatched_to_their_engines() -> None:
    logit, learning, regret = (unde.models.get(m) for m in ("PM-114", "PM-272", "PM-303"))
    assert isinstance(engine_for("E1", logit.rule), MatrixGameEngine)
    assert engine_for("E1", regret.rule) is RULE_ENGINES["E1", "matrix-game"]
    assert isinstance(engine_for("E1", learning.rule), NeighbourLearningEngine)
    for spec in (logit, learning, regret):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-114", g)
    assert any("exp(β" in s for s in told.steps) and any("max_time" in s for s in told.steps)
    assert any("risk dominant" in t for t in told.thresholds)
    assert any("has a potential" in t for t in told.thresholds)
    cyclic = unde.explain("PM-114", g, {"payoffs": _RPS})
    assert any("no potential" in t for t in cyclic.thresholds)
    told = unde.explain("PM-303", g)
    assert any("regret" in s for s in told.steps) and any("No time limit" in s for s in told.steps)
    # chicken with 3 neighbours: (2 - 1) x 3 x 2 = 6
    assert any("must exceed 6 " in t for t in told.thresholds)
    told = unde.explain("PM-272", g)
    assert any("Bayes" in s for s in told.steps) and any("no time limit is needed" in s for s in told.steps)
    assert any("6 more successes than failures" in t for t in told.thresholds)
    assert any("Theorem 3.2" in t for t in told.thresholds)


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-114", g, seed=4, max_time=20.0)
    b = unde.simulate("PM-114", g, seed=4, max_time=20.0)
    assert a.scalars["changes"] == b.scalars["changes"]
    assert np.array_equal(a.node["final_state"], b.node["final_state"])
    assert a.stop_reason == "time-limit" and a.t[-1] == 20.0
    assert np.all(a.series["strategy 0"] + a.series["strategy 1"] == 40)
    assert abs(a.scalars["time_share_strategy_0"] + a.scalars["time_share_strategy_1"] - 1.0) < 1e-12
    r = unde.simulate("PM-303", g, initial=10, seed=2, max_steps=200)
    again = unde.simulate("PM-303", g, initial=10, seed=2, max_steps=200)
    assert np.array_equal(r.series["largest regret"], again.series["largest regret"])
    assert np.array_equal(r.node["final_state"], again.node["final_state"])
    assert np.all(r.series["strategy 0"] + r.series["strategy 1"] == 40)
    assert r.series["largest regret"][0] == 0.0 and r.scalars["periods"] == r.t.size - 1
    # everybody yields at the start except ten: the payoff series starts from the game's numbers
    assert r.series["strategy 1"][0] == 10
    still = unde.simulate("PM-303", g, {"payoffs": [3, 3, 3, 3]}, seed=2, max_steps=50)
    assert still.stop_reason == "absorbed" and still.scalars["changes"] == 0
    n = unde.simulate("PM-272", g, initial=5, seed=3)
    assert np.array_equal(n.node["belief"], unde.simulate("PM-272", g, initial=5, seed=3).node["belief"])
    assert n.series["new action"][0] == 5 and np.all(n.series["known action"] + n.series["new action"] == 40)
    assert n.scalars["successes"] <= n.scalars["trials"]
    assert np.all((n.node["belief"] > 0) & (n.node["belief"] < 1) | (n.node["final_state"] == 1))
    nobody = unde.simulate("PM-272", g, {"prior_seeded": 0.4}, initial=5, seed=3)
    assert nobody.stop_reason == "absorbed" and nobody.scalars["abandoned_period"] == 1
    assert nobody.scalars["trials"] == 0
