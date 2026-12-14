"""The network coordination game (PM-056) and liquidity hoarding (PM-138)
through the web service: catalogue entry, check before the run, explanation,
a streamed single run to its end, and a small ensemble; and how the two
engines behave at their limits.  Proportional response dynamics (PM-298) is
blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import ensemble, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.models.catalogue import BLOCKED
from unde.substrates import StaticGraph, barabasi_albert, directed_random, ring


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def network(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "barabasi_albert", "args": {"n": 60, "m": 2},
                                              "seed": 3})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


def _upload(client: TestClient, text: str, directed: bool = False, weighted: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


CASES: list[tuple[str, dict[str, Any]]] = [
    ("PM-056", {"initial": {"mode": "random", "count": 6}}),
    ("PM-056", {"params": {"q": 0.5, "revision": "keep-action-1"}, "initial": {"mode": "nodes", "nodes": [0, 1]}}),
    ("PM-056", {"params": {"q": 0.7}, "initial": {"mode": "random", "count": 30}, "max_steps": 50}),
    ("PM-138", {"initial": {"mode": "random", "count": 1}}),
    ("PM-138", {"params": {"haircut": 0.2, "liquid_assets": 0.035, "withdrawal": 0.5},
                "initial": {"mode": "nodes", "nodes": [0]}}),
    ("PM-138", {"params": {"haircut": 0.4}, "initial": {"mode": "random", "count": 1}}),
]


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(CASES)])
def test_markets3_package_model_through_the_service(client: TestClient, network: str, model: str,
                                                    fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert len(spec["states"]) == 2 and spec["init_modes"] == ["random", "nodes"]

    body = {"model": model, "network_id": network, "seed": 5, **fields}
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
    for body in ({"model": "PM-056", "network_id": network, "params": {"q": 0.0}},
                 {"model": "PM-056", "network_id": network, "params": {"q": 1.0}},
                 {"model": "PM-056", "network_id": network, "params": {"q": 1.2}},
                 {"model": "PM-056", "network_id": network, "params": {"revision": "sometimes"}},
                 {"model": "PM-056"},
                 {"model": "PM-138", "network_id": network, "params": {"haircut": 1.0}},
                 {"model": "PM-138", "network_id": network, "params": {"initial_haircut": -0.1}},
                 {"model": "PM-138", "network_id": network, "params": {"haircut": 0.5, "own_haircut": 0.6}},
                 {"model": "PM-138", "network_id": network, "params": {"withdrawal": 1.5}},
                 {"model": "PM-138", "network_id": network, "params": {"liquid_assets": -0.01}},
                 {"model": "PM-138", "network_id": network, "params": {"liquid_assets": [0.02, 0.03]}},
                 {"model": "PM-138"},
                 {"model": "PM-298", "network_id": network}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body
    # the coordination game needs an undirected network without weights; hoarding takes both kinds
    directed = _upload(client, "0 1\n1 2\n2 0\n2 3", directed=True)
    weighted = _upload(client, "0 1 0.5\n1 2 2.0\n2 0 1.0", weighted=True)
    for net in (directed, weighted):
        bad = client.post("/api/experiments/check", json={"model": "PM-056", "network_id": net}).json()
        assert not bad["ok"] and ("undirected" in bad["errors"][0] or "weights" in bad["errors"][0])
    assert client.post("/api/experiments/check", json={"model": "PM-138", "network_id": directed}).json()["ok"]
    with pytest.raises(ValueError, match="without link weights"):
        simulate("PM-056", StaticGraph.from_edges(3, [0, 1], [1, 2], weights=[1.0, 2.0]), initial=[0])
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-056", directed_random(10, 2.0, seed=1), initial=[0])
    with pytest.raises(ValueError, match="one per bank"):
        simulate("PM-138", ring(5), initial=[0], liquid_assets=[0.02, 0.03])


def test_specs_are_complete_dispatched_and_the_third_model_is_blocked() -> None:
    for model, kind in (("PM-056", "threshold-play"), ("PM-138", "funding-withdrawal")):
        spec = models.get(model)
        assert spec.rule.kind == kind and spec.engine == "E2"
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason
    assert "PM-298" in BLOCKED and "could not be read" in BLOCKED["PM-298"]
    with pytest.raises(KeyError):
        models.get("PM-298")


def test_runs_repeat_with_the_seed_and_ensembles_match_single_runs() -> None:
    g = barabasi_albert(200, 3, seed=1)
    d = directed_random(200, 1.5, seed=2)
    for model, graph, extra in (("PM-056", g, {"initial": 40, "params": {"q": 0.4, "revision": "keep-action-1"}}),
                                ("PM-138", d, {"initial": 1})):
        a, b = (simulate(model, graph, seed=4, **extra) for _ in range(2))
        # a group with no member has no cohesion (NaN), which never compares equal
        assert all(a.scalars[k] == b.scalars[k] or a.scalars[k] != a.scalars[k] for k in a.scalars)
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name])
        many = ensemble(model, graph, n=6, seed=9, **extra)
        key = "n_action_1" if model == "PM-056" else "n_hoarding"
        for k in range(6):
            one = simulate(model, graph, seed=9, realisation=k, **extra)
            assert one.scalars[key] == many.scalars[key][k]
        assert len(set(many.scalars[key].tolist())) > 1


def test_coordination_run_ends_at_an_equilibrium_a_two_cycle_or_the_step_limit() -> None:
    line = ring(30)
    settled = simulate("PM-056", line, initial=[4, 5], q=0.4)
    assert settled.stop_reason == "absorbed" and settled.scalars["period"] == 1
    assert settled.scalars["equilibrium"] == 1 and settled.scalars["contagion"] == 1
    assert settled.scalars["duration"] == 14.0 and settled.scalars["states"] == ["action 0", "action 1"]
    blink = simulate("PM-056", line, initial=[4], q=0.4)
    assert blink.stop_reason == "absorbed" and blink.scalars["period"] == 2 and blink.scalars["equilibrium"] == 0
    short = simulate("PM-056", line, initial=[4, 5], q=0.4, max_steps=3)
    assert short.stop_reason == "step-limit" and short.scalars["period"] == 0
    assert short.scalars["n_action_1"] == 8 and short.t[-1] == 3.0
    # an equilibrium given at the start is left alone; a node without neighbours keeps its action
    lonely = StaticGraph.from_edges(4, [0, 1], [1, 2])
    kept = simulate("PM-056", lonely, initial=[3], q=0.5)
    assert kept.scalars["duration"] == 0.0 and kept.node["final_state"].tolist() == [0, 0, 0, 1]
    assert kept.scalars["equilibrium"] == 1 and kept.scalars["contagion"] == 0
    assert np.isnan(kept.scalars["cohesion_action_1"]) and kept.scalars["cohesion_action_0"] == 1.0


def test_hoarding_run_counts_rounds_and_honours_a_step_limit() -> None:
    chain = StaticGraph.from_edges(8, list(range(7)), list(range(1, 8)), directed=True)
    run = simulate("PM-138", chain, initial=[0])
    assert run.stop_reason == "absorbed" and run.scalars["duration"] == 7.0
    assert run.node["hoarding_round"].tolist() == [float(i) for i in range(8)]
    assert run.series["hoarding"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 8]
    assert run.scalars["systemic"] == 1 and run.scalars["states"] == ["liquid", "hoarding"]
    cut = simulate("PM-138", chain, initial=[0], max_steps=3)
    assert cut.stop_reason == "step-limit" and cut.scalars["n_hoarding"] == 4
    # withdrawals travel from lender to borrower, not back
    assert simulate("PM-138", chain, initial=[7]).scalars["n_hoarding"] == 1
    assert simulate("PM-138", chain, initial=[7]).scalars["systemic"] == 1  # 1 of 8 is above 10%
    assert simulate("PM-138", directed_random(100, 0.0, seed=1), initial=[0]).scalars["systemic"] == 0
    # nobody withdraws anything: nobody else is affected
    assert simulate("PM-138", chain, initial=[0], withdrawal=0.0).scalars["n_hoarding"] == 1
