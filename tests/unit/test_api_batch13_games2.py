"""Three models through the web service: experience-weighted attraction
learning (PM-301), the network game with strategic complements (PM-304) and
non-Bayesian social learning (PM-234).  Catalogue entry, check before the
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
from unde.engines.e1_games import MatrixGameEngine
from unde.engines.e3_complements import ComplementsGameEngine
from unde.engines.e4_social_learning import SocialLearningEngine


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
_EIGHT = [f"state {s}" for s in range(8)]
_RPS = [0, -1, 1, 1, 0, -1, -1, 1, 0]
# model, request fields, time label, node states of the catalogue entry, stop reason
CASES: list[tuple[str, dict[str, Any], str, list[str], str]] = [
    ("PM-301", {}, "Time", _TWO, "step-limit"),
    ("PM-301", {"params": {"payoffs": _RPS, "initial_attractions": [0.5, 0, 0], "sensitivity": 0.3},
                "max_steps": 40}, "Time", _TWO, "step-limit"),
    ("PM-301", {"params": {"delta": 0.0, "rho": 0.0, "phi": 1.0, "initial_experience": 1.0}, "max_steps": 30},
     "Time", _TWO, "step-limit"),
    ("PM-304", {}, "Walk length", [], "absorbed"),
    ("PM-304", {"params": {"lam": 0.3, "gamma": 0.5, "alpha": 2.0}, "max_steps": 5}, "Walk length", [],
     "step-limit"),
    ("PM-234", {"initial": {"mode": "random", "count": 6}, "max_steps": 60}, "Period", _EIGHT, "step-limit"),
    ("PM-234", {"params": {"start": "uniform", "n_states": 3, "truth": 2, "self_reliance": 0.2,
                           "signal_marked": 0.8, "signal_other": 0.3}, "max_steps": 80},
     "Period", _EIGHT, "step-limit"),
    ("PM-234", {"params": {"signal_marked": 0.4, "signal_other": 0.4},
                "initial": {"mode": "nodes", "nodes": [0, 7]}, "max_steps": 50}, "Period", _EIGHT, "step-limit"),
]
_MODES = {"PM-301": [], "PM-304": [], "PM-234": ["random", "nodes"]}


@pytest.mark.parametrize(("model", "fields", "label", "states", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   states: list[str], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == states
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert info["init_modes"] == _MODES[model]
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
    assert init["type"] == "init"
    assert init["kind"] == job["frame_kind"] == ("series" if model == "PM-304" else "states")
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    if model == "PM-301":
        k = scalars["n_strategies"]
        assert k == (3 if params.get("payoffs") == _RPS else 2)
        assert sum(scalars[f"final_strategy_{v}"] for v in range(k)) == 60
        assert init["states"] == [f"strategy {v}" for v in range(k)]
        assert scalars["periods"] == fields.get("max_steps", 200)
        assert scalars["experience_weight"] >= 1.0
    elif model == "PM-304":
        assert scalars["n_nodes"] == 60 and scalars["total_effort"] > 0.0
        # a 3-regular network: every centrality is 1 / (1 - 3 a), the largest eigenvalue 3
        a = params.get("lam", 0.1) / params.get("beta", 1.0)
        assert abs(scalars["largest_eigenvalue"] - 3.0) < 1e-6
        assert abs(scalars["total_centrality"] - 60 / (1 - 3 * a)) < 1e-6
        assert 0 <= scalars["key_player"] < 60
        assert (scalars["series_gap"] < 1e-9) == (why == "absorbed")
    else:
        k = params.get("n_states", 8)
        assert init["states"] == [f"state {s}" for s in range(k)]
        assert scalars["n_states"] == k and 0 <= scalars["nodes_favouring_truth"] <= 60
        assert 0.0 <= scalars["lowest_belief_in_truth"] <= scalars["mean_belief_in_truth"] <= 1.0
        assert scalars["periods"] == fields["max_steps"]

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
    # attraction learning: a square payoff matrix, one initial attraction per strategy, undirected
    assert "square payoff matrix" in errors({"model": "PM-301", "network_id": net, "params": {"payoffs": [1, 2, 3]}})
    assert "one number per strategy" in errors({"model": "PM-301", "network_id": net,
                                                "params": {"initial_attractions": [1, 2, 3]}})
    assert "undirected" in errors({"model": "PM-301", "network_id": directed})
    # complements game: the decay must stay below 1 / largest eigenvalue (3 here: lam < beta / 3)
    assert "largest eigenvalue" in errors({"model": "PM-304", "network_id": net, "params": {"lam": 0.34}})
    assert client.post("/api/experiments/check", json={"model": "PM-304", "network_id": net,
                                                       "params": {"lam": 0.33}}).json()["ok"]
    assert "must be positive" in errors({"model": "PM-304", "network_id": net, "params": {"beta": 0.0}})
    assert client.post("/api/experiments/check", json={"model": "PM-304", "network_id": directed}).json()["ok"]
    # social learning: the true state is one of the states; signals have full support
    assert "number of a state" in errors({"model": "PM-234", "network_id": net, "params": {"truth": 8}})
    assert "strictly between 0 and 1" in errors({"model": "PM-234", "network_id": net,
                                                 "params": {"signal_marked": 1.0}})
    assert "n_states must be" in errors({"model": "PM-234", "network_id": net, "params": {"n_states": 1}})
    assert client.post("/api/experiments/check", json={"model": "PM-234", "network_id": directed}).json()["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    attraction, game, social = (unde.models.get(m) for m in ("PM-301", "PM-304", "PM-234"))
    assert isinstance(engine_for("E1", attraction.rule), MatrixGameEngine)
    assert engine_for("E1", attraction.rule) is RULE_ENGINES["E1", "matrix-game"]
    assert isinstance(engine_for("E3", game.rule), ComplementsGameEngine)
    assert isinstance(engine_for("E4", social.rule), SocialLearningEngine)
    for spec in (attraction, game, social):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    for model in ("PM-301", "PM-304", "PM-234"):
        told = unde.explain(model, g)
        assert told.steps and told.watch and told.thresholds
        assert any("time limit" in s for s in told.steps)
    # the earlier matrix-game models keep their own text
    assert any("regret" in s for s in unde.explain("PM-303", g).steps)
    assert not any("regret" in s for s in unde.explain("PM-301", g).steps)
    assert any("eigenvalue" in t for t in unde.explain("PM-304", g).thresholds)


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-301", g, seed=4, max_steps=50)
    b = unde.simulate("PM-301", g, seed=4, max_steps=50)
    assert np.array_equal(a.node["final_state"], b.node["final_state"])
    assert np.array_equal(a.node["attraction_0"], b.node["attraction_0"])
    assert np.all(a.series["strategy 0"] + a.series["strategy 1"] == 40) and a.stop_reason == "step-limit"
    # attractions that would overflow end the run instead of the arithmetic
    big = unde.simulate("PM-301", g, {"phi": 1.0, "rho": 0.0, "payoffs": [1e149, 0, 0, 1e149]}, seed=1,
                        max_steps=1000)
    assert big.stop_reason == "size-limit"
    e = unde.simulate("PM-304", g)
    # 4-regular: x = 1 / (1 - 0.4) for everybody with the default numbers
    assert e.stop_reason == "absorbed" and np.allclose(e.node["effort"], 1 / 0.6)
    assert np.allclose(e.node["centrality_summed"], e.node["centrality"], rtol=1e-9)
    s = unde.simulate("PM-234", g, initial=4, seed=3, max_steps=100)
    again = unde.simulate("PM-234", g, initial=4, seed=3, max_steps=100)
    assert np.array_equal(s.node["belief_0"], again.node["belief_0"])
    total = sum(s.node[f"belief_{k}"] for k in range(8))
    assert np.allclose(total, 1.0, atol=1e-12)
    assert np.all(sum(s.series[f"state {k}"] for k in range(8)) == 40)
