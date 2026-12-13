"""The independent cascade with negative opinions (PM-102), the local public
goods game (PM-305) and tag-based cooperation (PM-273) through the web
service: catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, e1_cooperation, engine_for
from unde.substrates import barabasi_albert, directed_random, ring


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def network(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "barabasi_albert", "args": {"n": 60, "m": 2},
                                              "seed": 3})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


# model, whether it runs on a network, request fields
CASES: list[tuple[str, bool, dict[str, Any]]] = [
    ("PM-102", True, {"initial": {"mode": "random", "count": 3}}),
    ("PM-102", True, {"params": {"q": 0.5, "edge_probabilities": "uniform", "p": 0.4},
                      "initial": {"mode": "nodes", "nodes": [0, 5]}}),
    ("PM-305", True, {"initial": {"mode": "random", "count": 10}}),
    ("PM-305", True, {"params": {"delta": 0.5, "epsilon": 0.05, "e_star": 2.0},
                      "initial": {"mode": "random", "count": 20}, "max_steps": 500}),
    ("PM-273", False, {"max_steps": 60}),
    ("PM-273", False, {"params": {"N": 30, "P": 5, "c": 0.4}, "max_steps": 40}),
]


@pytest.mark.parametrize(("model", "on_network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_cooperation_package_model_through_the_service(client: TestClient, network: str, model: str,
                                                       on_network: bool, fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]

    body = {"model": model, "seed": 5, **fields}
    if on_network:
        body["network_id"] = network
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient, network: str) -> None:
    for body in ({"model": "PM-102", "network_id": network, "params": {"q": 1.5}},
                 {"model": "PM-102", "network_id": network, "params": {"edge_probabilities": "random"}},
                 {"model": "PM-305", "network_id": network, "params": {"e_star": 0.0}},
                 {"model": "PM-305", "network_id": network, "params": {"delta": 0.0}},
                 {"model": "PM-305", "network_id": network, "params": {"delta": 1.5}},
                 {"model": "PM-305", "network_id": network, "params": {"epsilon": -0.1}},
                 {"model": "PM-273", "params": {"N": 1}},
                 {"model": "PM-273", "params": {"N": 10.5}},
                 {"model": "PM-273", "params": {"P": 0}},
                 {"model": "PM-273", "params": {"p_tag": 1.5}},
                 {"model": "PM-273", "params": {"N": 1_000_000, "P": 50}},
                 {"model": "PM-273", "network_id": network}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body
    # weights asked for on a network without weights: the check says so, and the run is refused
    body = {"model": "PM-102", "network_id": network, "params": {"edge_probabilities": "edge-weights"}}
    told = client.post("/api/experiments/check", json=body).json()
    assert any("no weights" in h["text"] for h in told["hints"])
    with pytest.raises(ValueError, match="no weights"):
        simulate("PM-102", ring(10), edge_probabilities="edge-weights")


def test_specs_are_complete_and_dispatched() -> None:
    for model, kind in (("PM-102", "signed-cascade"), ("PM-305", "best-response"),
                        ("PM-273", "tag-donation")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason


def test_runs_repeat_with_the_seed_and_differ_without() -> None:
    g = barabasi_albert(200, 3, seed=1)
    for model, graph, extra in (("PM-102", g, {"initial": 5}),
                                ("PM-305", g, {"initial": 40, "params": {"epsilon": 0.2}}),
                                ("PM-273", None, {"max_steps": 200})):
        a, b, c = (simulate(model, graph, seed=s, **extra) for s in (4, 4, 5))
        assert a.scalars == b.scalars and a.scalars != c.scalars
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name])


def test_signed_cascade_follows_directed_links_and_counts_every_node_once() -> None:
    g = directed_random(300, 3.0, seed=2)
    r = simulate("PM-102", g, initial=10, seed=1, edge_probabilities="uniform", p=0.5)
    assert r.stop_reason == "absorbed"
    state, when = r.node["final_state"], r.node["activation_round"]
    assert np.array_equal(np.isnan(when), state == 0)
    assert r.scalars["cascade_size"] == np.count_nonzero(state) == r.scalars["n_positive"] + r.scalars["n_negative"]
    assert r.series["positive"][-1] + r.series["negative"][-1] + r.series["neutral"][-1] == 300
    # a node activated in round t > 0 has an in-neighbour activated in round t - 1; a negative one
    # cannot give a positive node
    for v in np.flatnonzero(when > 0):
        before = g.in_indices[g.in_indptr[v]:g.in_indptr[v + 1]]
        feeders = before[when[before] == when[v] - 1]
        assert feeders.size > 0
        if state[v] == 1:
            assert np.any(state[feeders] == 1)
    # with quality 0 everybody activated is negative; a step limit ends the run early
    assert simulate("PM-102", g, initial=10, seed=1, q=0.0).scalars["n_positive"] == 0
    cut = simulate("PM-102", g, initial=10, seed=1, edge_probabilities="uniform", p=1.0, max_steps=1)
    assert cut.stop_reason == "step-limit" and cut.scalars["duration"] == 1


def test_best_reply_run_ends_at_an_equilibrium_a_two_cycle_or_the_step_limit() -> None:
    g = ring(10)
    settled = simulate("PM-305", g, initial=[0, 2, 4, 6, 8], seed=0)
    assert settled.stop_reason == "absorbed" and settled.scalars["period"] == 1
    assert settled.scalars["steps"] == 0 and settled.scalars["n_full"] == 5
    assert np.array_equal(settled.node["available"], np.where(np.arange(10) % 2 == 0, 1.0, 2.0))
    swing = simulate("PM-305", g, initial=[0], seed=0)
    assert swing.stop_reason == "absorbed" and swing.scalars["period"] == 2 and swing.scalars["equilibrium"] == 0
    short = simulate("PM-305", barabasi_albert(300, 3, seed=1), initial=60, seed=1, epsilon=0.3, max_steps=2)
    assert short.stop_reason == "step-limit" and short.scalars["period"] == 0
    assert e1_cooperation.NONE == 0 and settled.scalars["states"][0] == "no contribution"


def test_tag_run_lasts_for_the_step_limit_and_keeps_tolerances_non_negative() -> None:
    r = simulate("PM-273", seed=2, max_steps=300, sigma=0.5)
    assert r.stop_reason == "step-limit" and r.scalars["generations"] == 300 and r.t[-1] == 300.0
    assert r.events["agent_tolerance"].min() >= 0.0 and r.events["agent_tag"].size == 100
    assert 0.0 <= r.series["donation rate"].min() and r.series["donation rate"].max() <= 1.0
    # without mutation no new tag appears: the number of different tags can only fall
    frozen = simulate("PM-273", seed=2, max_steps=50, p_tag=0.0, p_tol=0.0)
    assert np.unique(frozen.events["agent_tag"]).size <= np.unique(simulate(
        "PM-273", seed=2, max_steps=1, p_tag=0.0, p_tol=0.0).events["agent_tag"]).size
