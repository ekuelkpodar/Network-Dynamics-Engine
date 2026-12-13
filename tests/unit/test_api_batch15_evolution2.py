"""Three models through the web service: selection on graphs (PM-057),
image scoring (PM-274) and the grammar-learning equation (PM-054).  Catalogue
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
from unde.engines.e1_selection import GraphSelectionEngine, ImageScoringEngine
from unde.engines.e4_ode import SYSTEMS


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
    ("PM-057", {}, "Generations", "absorbed"),
    ("PM-057", {"params": {"r": 3.0, "update": "edge"}, "initial": {"mode": "nodes", "nodes": [0, 7, 9]}},
     "Generations", "absorbed"),
    ("PM-057", {"params": {"r": 1.0}, "initial": {"mode": "random", "count": 30}, "max_steps": 2},
     "Generations", "step-limit"),
    ("PM-274", {"max_steps": 150}, "Generation", "step-limit"),
    ("PM-274", {"params": {"n": 30, "m": 300, "information": "onlookers", "baseline_to": "donor"},
                "max_steps": 40}, "Generation", "step-limit"),
    ("PM-274", {"params": {"m": 125, "mutation": 0.0}}, "Generation", "absorbed"),
    ("PM-054", {"max_time": 200.0}, "Time", "time-limit"),
    ("PM-054", {"params": {"n": 6, "learning": "memoryless", "b": 60}, "max_time": 300.0}, "Time", "time-limit"),
    ("PM-054", {"params": {"n": 4, "a": [0.3], "learning": "batch", "b": 1}, "max_time": 100.0,
                "initial": {"mode": "values", "values": [0.7, 0.1, 0.1, 0.1]}}, "Time", "time-limit"),
]


@pytest.mark.parametrize(("model", "fields", "label", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["single_start"] is False
    assert info["needs_max_time"] is (model == "PM-054")
    assert info["states"] == (["resident", "mutant"] if model == "PM-057" else [])
    assert spec["substrates"] == (["static"] if model == "PM-057" else ["none"])
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if model == "PM-057":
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert job["frame_kind"] == ("states" if model == "PM-057" else "series")
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    start = fields.get("initial", {})
    if model == "PM-057":
        assert scalars["n_nodes"] == 60
        assert scalars["final_mutant"] + scalars["final_resident"] == 60
        marked = {"nodes": len(start.get("nodes", [])), "random": start.get("count", 1)}[start.get("mode", "random")]
        assert scalars["initial_mutants"] == marked
        assert scalars["replacements"] <= scalars["events"]
        if why == "absorbed":
            assert scalars["fixed"] + scalars["extinct"] == 1
            assert scalars["final_mutant"] == (60 if scalars["fixed"] else 0)
            assert scalars["absorbed_time"] == scalars["duration"]
        else:
            assert scalars["fixed"] == scalars["extinct"] == 0 and scalars["events"] == 2 * 60
    elif model == "PM-274":
        assert 0.0 <= scalars["cooperative_share"] <= 1.0 and 0.0 <= scalars["helping_rate"] <= 1.0
        assert -5 <= scalars["most_common_strategy"] <= 6
        if why == "absorbed":
            # no mutation: one strategy is left
            assert scalars["strategies_present"] == 1 and scalars["generations"] < 30_000
            assert scalars["final_average_strategy"] == scalars["most_common_strategy"]
        else:
            assert scalars["generations"] == fields["max_steps"]
        # payoffs: every interaction adds the baseline, and a helping one b - c on top
        m, n = params.get("m", 300), params.get("n", 100)
        added = 0.1 * (1 if params.get("baseline_to") == "donor" else 2)
        expected = m * (added + scalars["last_helping_rate"] * 0.9) / n
        assert scalars["last_average_payoff"] == pytest.approx(expected, abs=1e-9)
    else:
        n = int(params.get("n", 10))
        assert scalars["total_share"] == pytest.approx(1.0, abs=1e-9)
        assert scalars["duration"] == fields["max_time"]
        assert 1 <= scalars["dominant_type"] <= n
        assert scalars["largest_share"] == max(scalars[f"final_share_{i}"] for i in range(1, n + 1))
        assert 0.0 < scalars["final_coherence"] <= 1.0
        if not params:
            # accuracy 0.95 is above both thresholds: one grammar dominates, at the exact share
            high = max(unde.analytic.one_grammar_equilibria(0.95, 0.5, 10))
            assert scalars["largest_share"] == pytest.approx(high, abs=1e-6)
        if params.get("learning") == "batch":
            # one sentence and four grammars: accuracy below the threshold, all end equally common
            assert scalars["learning_accuracy"] == pytest.approx(
                unde.analytic.batch_learner_accuracy(0.3, 4, 1), abs=1e-12)
            assert scalars["largest_share"] == pytest.approx(0.25, abs=1e-6)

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
    # selection on graphs needs a network; a directed, weighted one is accepted
    assert "network" in errors({"model": "PM-057"})
    directed = _upload(client, "0 1 2.0\n1 2 1.0\n2 0 0.5\n0 2 1.5", directed=True, weighted=True)
    for update in ("vertex", "edge"):
        assert client.post("/api/experiments/check", json={"model": "PM-057", "network_id": directed,
                                                           "params": {"update": update}}).json()["ok"]
    assert "one of" in errors({"model": "PM-057", "network_id": net, "params": {"update": "death-birth"}})
    # image scoring: whole numbers, payoffs that cannot be negative, a population the records fit
    assert errors({"model": "PM-274", "params": {"n": 10.5}})
    assert errors({"model": "PM-274", "params": {"baseline": 0.05}})
    assert errors({"model": "PM-274", "params": {"n": 50_000, "information": "onlookers"}})
    assert errors({"model": "PM-274", "params": {"m": 1e9}})
    # the equation has no natural end, and its tables must fit the number of grammars
    assert "time limit" in errors({"model": "PM-054"})
    assert errors({"model": "PM-054", "max_time": 10.0, "params": {"a": [0.5, 0.5, 0.5]}})
    assert errors({"model": "PM-054", "max_time": 10.0, "params": {"n": 500}})
    assert errors({"model": "PM-054", "max_time": 10.0,
                   "params": {"n": 3, "a": [1, 0.2, 0.3, 0.2, 1, 0.3, 0.3, 0.2, 1], "learning": "batch"}})


def test_rules_are_dispatched_to_their_engines() -> None:
    selection, image, grammar = (unde.models.get(m) for m in ("PM-057", "PM-274", "PM-054"))
    assert isinstance(engine_for("E1", selection.rule), GraphSelectionEngine)
    assert engine_for("E1", selection.rule) is RULE_ENGINES["E1", "graph-selection"]
    assert isinstance(engine_for("E1", image.rule), ImageScoringEngine)
    assert "replicator-mutator" in SYSTEMS and grammar.rule.kind == "ode"
    for spec in (selection, image, grammar):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
    # the earlier replicator equation keeps its own system of the same engine
    earlier = unde.models.get("PM-053").rule
    assert earlier.kind == "ode" and earlier.system != grammar.rule.system


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-057", g)
    assert told.steps and told.watch and told.thresholds
    assert any("0.09121" in t for t in told.thresholds)  # Eq. 1 for N = 60, r = 1.1
    star = unde.explain("PM-057", unde.graphs.star(60))
    assert star.thresholds != told.thresholds
    for model in ("PM-274", "PM-054"):
        told = unde.explain(model)
        assert told.steps and told.watch and told.thresholds
    assert any("time limit" in s for s in unde.explain("PM-054").steps)
    assert any("0.8284" in t for t in unde.explain("PM-054").thresholds)


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-057", g, seed=4, max_steps=3, params={"r": 1.0}, initial={"mode": "random", "count": 20})
    b = unde.simulate("PM-057", g, seed=4, max_steps=3, params={"r": 1.0}, initial={"mode": "random", "count": 20})
    assert np.array_equal(a.node["final_state"], b.node["final_state"])
    assert a.scalars["final_mutant"] + a.scalars["final_resident"] == 40
    c = unde.simulate("PM-274", seed=4, max_steps=50)
    d = unde.simulate("PM-274", seed=4, max_steps=50)
    assert c.scalars == d.scalars
    e = unde.simulate("PM-054", seed=4, max_time=50.0)
    f = unde.simulate("PM-054", seed=4, max_time=50.0)
    assert e.scalars == f.scalars and abs(e.scalars["total_share"] - 1.0) < 1e-9


def test_ensemble_runs_of_selection_equal_single_runs() -> None:
    # the ensemble does all steps of a run inside the kernel; the events must be the same
    from unde.run.config import InitSpec, StopSpec

    spec = unde.models.get("PM-057")
    engine: Any = engine_for("E1", spec.rule)
    cases = [(unde.graphs.star(30), {"r": 1.3}, StopSpec()),
             (unde.graphs.barabasi_albert(50, 2, seed=1), {"r": 0.9, "update": "edge"}, StopSpec()),
             (unde.graphs.star(40), {"r": 1.0}, StopSpec(max_steps=3))]
    for graph, params, stop in cases:
        compiled = engine.compile(spec, graph, spec.resolve_params(params))
        for seed in range(40):
            fast, reason = engine._one(compiled, InitSpec(), seed, stop)
            state = engine.initialise(compiled, InitSpec(), seed)
            why = engine.advance(state, stop)
            slow = engine.scalars(state)
            assert ("absorbed", "time-limit", "step-limit", "size-limit")[reason] == why
            assert fast.keys() == slow.keys()
            assert all(fast[k] == slow[k] or (fast[k] != fast[k] and slow[k] != slow[k]) for k in slow)
