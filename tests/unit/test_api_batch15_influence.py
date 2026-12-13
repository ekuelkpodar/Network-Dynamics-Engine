"""Two models through the web service: the general threshold model (PM-017)
and the triggering model (PM-018).  Catalogue entry, check before the run,
explanation, a streamed single run to its end, and a small ensemble; what
their engine refuses; and the model of the same package that is blocked
(PM-023)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e2_sets import FUNCTIONS, SetActivationEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def random_net(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "directed_random",
                                              "args": {"n": 80, "mean_degree": 3.0}, "seed": 3})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


@pytest.fixture(scope="module")
def weighted_net(client: TestClient) -> str:
    """A directed ring of 30 nodes with a chord from every node; the two link
    weights into a node are 0.25 or 0.5 (ring) and 0.4 (chord)."""
    lines = [f"{i} {(i + 1) % 30} {0.25 * (1 + i % 2)}" for i in range(30)]
    lines += [f"{i} {(i + 7) % 30} 0.4" for i in range(30)]
    made = client.post("/api/networks/upload", json={"text": "\n".join(lines), "directed": True,
                                                     "weighted": True})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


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


_START = {"mode": "random", "count": 6}
# model, network, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-017", "random", {}),
    ("PM-017", "random", {"params": {"threshold_function": "independent", "weights": "uniform", "p": 0.4},
                          "initial": _START}),
    ("PM-017", "weighted", {"params": {"threshold_function": "linear", "weights": "edge-weights"},
                            "initial": {"mode": "nodes", "nodes": [0, 15]}}),
    ("PM-017", "random", {"params": {"threshold_function": "any-neighbour", "level": [0.7] * 80},
                          "initial": _START}),
    ("PM-017", "weighted", {"params": {"threshold_function": "all-neighbours"}, "initial": _START}),
    ("PM-017", "weighted", {"params": {"threshold_function": "by-count", "levels": [0.0, 0.5, 1.0]},
                            "initial": _START}),
    ("PM-018", "random", {}),
    ("PM-018", "weighted", {"params": {"triggering_sets": "at-most-one", "weights": "edge-weights"},
                            "initial": {"mode": "nodes", "nodes": [3]}}),
    ("PM-018", "random", {"params": {"triggering_sets": "all-or-none", "level": 0.9}, "initial": _START}),
]


@pytest.mark.parametrize(("model", "net", "fields"), CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, random_net: str, weighted_net: str, model: str,
                                   net: str, fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == "Round" and info["states"] == ["inactive", "active"]
    assert not info["needs_max_time"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, "network_id": random_net if net == "random" else weighted_net,
            **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert any("no time limit is needed" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == ["active", "inactive", "newly active"] and job["time_label"] == "Round"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert done["scalars"] and done["result_id"] and done["stop_reason"] == "absorbed"
    scalars = done["scalars"]
    start = len(fields.get("initial", {}).get("nodes", [])) or fields.get("initial", {}).get("count", 1)
    n = 80 if net == "random" else 30
    assert scalars["n_start"] == start <= scalars["cascade_size"] <= n
    assert scalars["active_share"] == scalars["cascade_size"] / n
    assert n_frames >= 1 and scalars["duration"] <= n_frames

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_models_refuse(client: TestClient, random_net: str,
                                                    weighted_net: str) -> None:
    def bad(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], body
        return " ".join(out["errors"])

    for params in ({"threshold_function": "at-most-one"}, {"weights": "random"}, {"p": 1.5}, {"level": -0.1},
                   {"levels": [0.2, 0.5]}, {"levels": [0.0, 0.8, 0.5]}, {"levels": [0.0, 2.0]}):
        bad({"model": "PM-017", "network_id": random_net, "params": params})
    for params in ({"triggering_sets": "linear"}, {"weights": "edge-weight"}, {"p": -0.5}, {"level": 1.5}):
        bad({"model": "PM-018", "network_id": random_net, "params": params})
    # found when the run is set up on the network
    for model, params, text in (
        ("PM-017", {"weights": "edge-weights"}, "no weights"),
        ("PM-018", {"weights": "edge-weights"}, "no weights"),
        ("PM-017", {"threshold_function": "linear", "weights": "uniform", "p": 0.9}, "sum to at most 1"),
        ("PM-018", {"triggering_sets": "at-most-one", "weights": "uniform", "p": 0.9}, "sum to at most 1"),
        ("PM-018", {"triggering_sets": "all-or-none", "level": [0.5, 0.5]}, "one value per node"),
    ):
        refused = client.post("/api/runs", json={"model": model, "network_id": random_net, "params": params})
        assert refused.status_code in (400, 422) and text in refused.text, (model, params, refused.text)
    assert client.post("/api/experiments/check", json={"model": "PM-018", "network_id": weighted_net,
                                                       "params": {"weights": "edge-weights"}}).json()["ok"]


def test_specs_are_complete_and_dispatched_and_the_third_model_is_blocked() -> None:
    general, triggering = unde.models.get("PM-017"), unde.models.get("PM-018")
    for spec in (general, triggering):
        assert spec.engine == "E2" and isinstance(engine_for("E2", spec.rule), SetActivationEngine)
        assert engine_for("E2", spec.rule) is RULE_ENGINES["E2", "set-activation"]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert spec.source.read == "full" and not spec.source.substitute
        assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
        assert unde.explain(spec.id)
        function = next(p for p in spec.params if p.name == spec.rule.function)
        assert function.choices == FUNCTIONS[spec.rule.form]
    assert "No copy could be read" in unde.models.BLOCKED["PM-023"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-023")


def test_explanations_name_the_rule_and_the_parameters() -> None:
    g = unde.graphs.directed_random(60, 3.0, seed=1)
    told = unde.explain("PM-017", g)
    assert any("threshold" in s and "uniformly" in s for s in told.steps)
    assert any("at most 1" in t and "which holds" in t for t in told.thresholds)
    refused = unde.explain("PM-017", g, params={"weights": "uniform", "p": 0.9})
    assert any("will be refused" in t for t in refused.thresholds)
    assert any("Theorem 4.1" in t for t in
               unde.explain("PM-017", g, params={"threshold_function": "all-neighbours"}).thresholds)
    assert any("at least 2 active neighbours" in t for t in
               unde.explain("PM-017", g, params={"threshold_function": "by-count"}).thresholds)
    told = unde.explain("PM-018", g)
    assert any("triggering set" in s for s in told.steps) and any("live" in s for s in told.steps)
    assert any("members on average" in t for t in told.thresholds)
    assert any("first active neighbour" in t for t in
               unde.explain("PM-018", g, params={"triggering_sets": "all-or-none"}).thresholds)


def test_runs_repeat_with_the_seed_and_respect_their_limits() -> None:
    g = unde.graphs.directed_random(200, 4.0, seed=2)
    init = unde.InitSpec(mode="random", count=10)
    for model in ("PM-017", "PM-018"):
        a, b, c = (unde.simulate(model, g, seed=s, initial=init) for s in (4, 4, 5))
        assert a.scalars == b.scalars and all(np.array_equal(a.series[k], b.series[k]) for k in a.series)
        assert any(not np.array_equal(a.node[k], c.node[k], equal_nan=True) for k in a.node)
        many = unde.ensemble(model, g, n=3, seed=1, initial=init)
        one = unde.simulate(model, g, seed=1, realisation=2, initial=init)
        assert many.scalars["cascade_size"][2] == one.scalars["cascade_size"]
        # the series is consistent with the node data, and activation only grows
        when = a.node["activation_round"]
        assert np.all(np.diff(a.series["active"]) >= 0)
        assert a.series["active"][-1] == a.scalars["cascade_size"] == int(np.sum(~np.isnan(when)))
        for t, k in zip(a.t, a.series["newly active"], strict=True):
            assert k == int(np.sum(when == t))
        # a run stopped by a step limit is the start of the full run
        few = unde.simulate(model, g, seed=4, initial=init, max_steps=2)
        assert few.stop_reason == "step-limit" and np.array_equal(few.series["active"], a.series["active"][:3])
    # a chain with certain links: one node per round; a step limit ends it after that many rounds
    chain = unde.StaticGraph.from_edges(40, list(range(39)), list(range(1, 40)), directed=True)
    start = unde.InitSpec(mode="nodes", nodes=[0])
    for model, params in (("PM-017", {}), ("PM-017", {"threshold_function": "all-neighbours"}),
                          ("PM-018", {}), ("PM-018", {"triggering_sets": "at-most-one"}),
                          ("PM-018", {"triggering_sets": "all-or-none", "level": 1.0})):
        r = unde.simulate(model, chain, params, initial=start)
        assert r.scalars["cascade_size"] == 40 and r.scalars["duration"] == 39 and r.stop_reason == "absorbed"
        assert r.node["activation_round"].tolist() == list(range(40))
        r = unde.simulate(model, chain, params, initial=start, max_steps=3)
        assert r.stop_reason == "step-limit" and r.scalars["cascade_size"] == 4
    # nothing spreads against the direction of a link, with link value 0, or with an all-zero table
    assert unde.simulate("PM-018", chain, initial=unde.InitSpec(mode="nodes", nodes=[39])).scalars["cascade_size"] == 1
    for model in ("PM-017", "PM-018"):
        r = unde.simulate(model, chain, {"weights": "uniform", "p": 0.0}, initial=start)
        assert r.scalars["cascade_size"] == 1 and r.stop_reason == "absorbed" and len(r.t) == 2
    r = unde.simulate("PM-017", chain, {"threshold_function": "by-count", "levels": [0.0, 0.0]}, initial=start)
    assert r.scalars["cascade_size"] == 1
    # an undirected link counts in both directions
    ring = unde.graphs.ring(30)
    r = unde.simulate("PM-018", ring, {"triggering_sets": "all-or-none", "level": 1.0}, initial=start)
    assert r.scalars["cascade_size"] == 30 and r.scalars["duration"] == 15
    with pytest.raises(ValueError, match="sum to at most 1"):
        unde.simulate("PM-017", ring, {"weights": "uniform", "p": 0.6})
    with pytest.raises(ValueError, match="one value per node"):
        unde.simulate("PM-017", ring, {"threshold_function": "any-neighbour", "level": [0.1, 0.2]})
