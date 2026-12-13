"""Two models through the web service: the influence graph of cascading
outages (PM-129) and the infection with random transmission delays (PM-016).
Catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble; what their engines refuse; and the model of
the same package that is blocked (PM-130)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e2_delay import TransmissionDelayEngine, link_rates
from unde.engines.e6_influence import InfluenceGraphEngine, estimate_influence_graph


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
    """A directed ring of 30 nodes with a chord from every node, with link weights."""
    lines = [f"{i} {(i + 1) % 30} {1.0 + i % 3}" for i in range(30)]
    lines += [f"{i} {(i + 7) % 30} 0.5" for i in range(30)]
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


_OUTAGE = ["in service", "out", "out in this generation"]
_INFECTION = ["not infected", "infected"]
# model, network, request fields, time label, node states, stop reason
CASES: list[tuple[str, str, dict[str, Any], str, list[str], str]] = [
    ("PM-129", "random", {}, "Generation", _OUTAGE, "absorbed"),
    ("PM-129", "weighted", {"params": {"lambda0": 3.0, "lambda1": 0.5},
                            "initial": {"mode": "nodes", "nodes": [2, 11]}}, "Generation", _OUTAGE, "absorbed"),
    ("PM-129", "weighted", {"variant": "every-component", "params": {"lambda0": [2.0] * 30},
                            "initial": {"mode": "random", "count": 2}}, "Generation", _OUTAGE, "absorbed"),
    ("PM-016", "random", {"max_time": 10.0}, "Time", _INFECTION, "time-limit"),
    ("PM-016", "random", {"params": {"alpha_min": 0.5, "alpha_max": 0.5, "transmission": "rayleigh"}},
     "Time", _INFECTION, "absorbed"),
    ("PM-016", "weighted", {"params": {"rates": "edge-weights", "transmission": "power-law", "delta": 0.5},
                            "initial": {"mode": "nodes", "nodes": [0, 15]}, "max_time": 5.0}, "Time",
     _INFECTION, "time-limit"),
]


@pytest.mark.parametrize(("model", "net", "fields", "label", "states", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, random_net: str, weighted_net: str, model: str,
                                   net: str, fields: dict[str, Any], label: str, states: list[str],
                                   why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["variants"][fields["variant"]] if "variant" in fields else spec["rule"]
    assert info["time_label"] == label and info["states"] == states and not info["needs_max_time"]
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
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert any("no time limit is needed" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert done["scalars"] and done["result_id"] and done["stop_reason"] == why
    scalars = done["scalars"]
    if model == "PM-129":
        start = len(fields.get("initial", {}).get("nodes", [])) or fields.get("initial", {}).get("count", 1)
        assert scalars["initial_outages"] == start <= scalars["cascade_size"]
        assert scalars["dependent_outages"] == scalars["cascade_size"] - start
        assert n_frames >= 1
    else:
        assert 1 <= scalars["n_infected"] and scalars["last_infection_time"] <= fields.get("max_time", np.inf)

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

    for params in ({"lambda0": -1.0}, {"lambda1": [0.5, -0.1]}):
        bad({"model": "PM-129", "network_id": random_net, "params": params})
    for params in ({"alpha_min": 2.0, "alpha_max": 1.0}, {"alpha_min": -0.1}, {"delta": 0.0},
                   {"transmission": "gamma"}, {"rates": "random"}):
        bad({"model": "PM-016", "network_id": random_net, "params": params})
    # found when the run is set up on the network: a list of the wrong length, rates without weights
    refused = client.post("/api/runs", json={"model": "PM-129", "network_id": random_net,
                                             "params": {"lambda1": [0.5, 0.6]}})
    assert refused.status_code in (400, 422) and "one value per node" in refused.text
    refused = client.post("/api/runs", json={"model": "PM-016", "network_id": random_net,
                                             "params": {"rates": "edge-weights"}})
    assert refused.status_code in (400, 422) and "no weights" in refused.text
    assert client.post("/api/experiments/check", json={"model": "PM-016", "network_id": weighted_net,
                                                       "params": {"rates": "edge-weights"}}).json()["ok"]


def test_specs_are_complete_and_dispatched_and_the_third_model_is_blocked() -> None:
    outage, delay = unde.models.get("PM-129"), unde.models.get("PM-016")
    assert outage.engine == "E6" and delay.engine == "E2"
    assert isinstance(engine_for("E6", outage.rule), InfluenceGraphEngine)
    assert engine_for("E6", outage.rule_for("every-component")) is RULE_ENGINES["E6", "influence-graph"]
    assert isinstance(engine_for("E2", delay.rule), TransmissionDelayEngine)
    assert engine_for("E2", delay.rule) is RULE_ENGINES["E2", "transmission-delay"]
    for spec in (outage, delay):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert spec.source.read == "full" and not spec.source.substitute
        assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
        assert unde.explain(spec.id)
    assert all(p.default_origin == "source" for p in delay.params)
    assert all(p.default_origin == "chosen" for p in outage.params)
    assert "review" in unde.models.BLOCKED["PM-130"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-130")


def test_explanations_name_the_rule_and_the_parameters() -> None:
    g = unde.graphs.directed_random(60, 3.0, seed=1)
    told = unde.explain("PM-129", g)
    assert any("exactly one" in s for s in told.steps)
    assert any("below 1" in t for t in told.thresholds) and any("Eq. 20" in t for t in told.thresholds)
    other = unde.explain("PM-129", g, variant="every-component")
    assert any("none or several" in s for s in other.steps)
    assert any("1 or more" in t for t in unde.explain("PM-129", g, params={"lambda1": 1.5}).thresholds)
    told = unde.explain("PM-016", g)
    assert any("max_time" in s and "T = 10" in s for s in told.steps)
    assert any("1/α" in t for t in told.thresholds)
    slow = unde.explain("PM-016", g, params={"transmission": "power-law", "alpha_max": 2.0})
    assert any("infinite" in t for t in slow.thresholds)


def test_runs_repeat_with_the_seed_and_respect_their_limits() -> None:
    g = unde.graphs.directed_random(200, 4.0, seed=2)
    for model, params in (("PM-129", {"lambda0": 2.0}), ("PM-016", {})):
        a, b, c = (unde.simulate(model, g, params, seed=s) for s in (4, 4, 5))
        assert a.scalars == b.scalars and all(np.array_equal(a.series[k], b.series[k]) for k in a.series)
        assert any(not np.array_equal(a.node[k], c.node[k], equal_nan=True) for k in a.node)
        many = unde.ensemble(model, g, params, n=3, seed=1)
        one = unde.simulate(model, g, params, seed=1, realisation=2)
        key = "cascade_size" if model == "PM-129" else "n_infected"
        assert many.scalars[key][2] == one.scalars[key]
    # the infection: a run stopped by a time limit or a step limit is the start of the full run
    full = unde.simulate("PM-016", g, seed=7)
    assert full.stop_reason == "absorbed" and np.all(np.diff(full.t) >= 0)
    cut = unde.simulate("PM-016", g, seed=7, max_time=3.0)
    assert cut.stop_reason == "time-limit" and cut.scalars["last_infection_time"] <= 3.0
    assert cut.scalars["n_infected"] == int((full.node["infection_time"] <= 3.0).sum())
    few = unde.simulate("PM-016", g, seed=7, max_steps=5)
    assert few.stop_reason == "step-limit" and few.scalars["n_infected"] == 6
    assert np.array_equal(few.t, full.t[:6])
    # the rates of the uniform draw belong to the network, not to the run
    assert np.array_equal(link_rates(g, "uniform-draw", 0.01, 1.0), link_rates(g, "uniform-draw", 0.01, 1.0))
    # a link with rate 0 never transmits; a node without out-links ends the cascade
    chain = unde.StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, 2.0], directed=True)
    assert unde.simulate("PM-016", chain, {"alpha_min": 0.0, "alpha_max": 0.0},
                         initial=unde.InitSpec(mode="nodes", nodes=[0])).scalars["n_infected"] == 1
    assert unde.simulate("PM-016", chain, {"rates": "edge-weights"},
                         initial=unde.InitSpec(mode="nodes", nodes=[2])).scalars["n_infected"] == 1
    # the outages: a rate of 0 stops the cascade at once; a step limit ends it after that many generations
    r = unde.simulate("PM-129", g, {"lambda0": 0.0}, seed=1)
    assert r.scalars["cascade_size"] == 1 and r.stop_reason == "absorbed" and len(r.t) == 2
    r = unde.simulate("PM-129", unde.graphs.ring(40), {"lambda0": 100.0, "lambda1": 100.0}, max_steps=3,
                      initial=unde.InitSpec(mode="nodes", nodes=[0]))
    assert r.stop_reason == "step-limit" and r.scalars["cascade_size"] == 7
    with pytest.raises(ValueError, match="one value per node"):
        unde.simulate("PM-129", g, {"lambda1": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="not negative"):
        unde.simulate("PM-129", unde.StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -1.0], directed=True))


def test_estimated_counters_can_be_used_as_the_network() -> None:
    """Cascades in, influence graph out, cascades again: the route the source describes."""
    cascades = [[[0], [1, 2]], [[0], [1]], [[3], [0], [2]], [[1]], [[2, 3], [1]]]
    est = estimate_influence_graph(cascades, 4)
    graph = unde.StaticGraph.from_scipy(est["counters"], directed=True)
    assert graph.directed and graph.weights is not None and graph.n_nodes == 4
    rates = np.nan_to_num(est["lambda0"], nan=0.0)
    out = unde.ensemble("PM-129", graph, {"lambda0": rates.tolist(), "lambda1": 0.5}, n=50, seed=1)
    assert out.scalars["cascade_size"].min() >= 1 and out.scalars["cascade_size"].max() <= 4
