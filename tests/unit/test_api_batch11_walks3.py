"""Three walk models through the web service: the continuous-time quantum walk
(PM-148), the non-backtracking random walk (PM-167) and the rotor walk
(PM-321).  Catalogue entry, check before the run, explanation, a streamed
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
from unde.engines.e1_rotor import RotorWalkEngine
from unde.engines.e3_linear import LinearOperatorEngine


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


_ONE = {"mode": "nodes", "nodes": [4]}
_ROTOR = ["unvisited", "visited", "walker"]
# model, request fields, time label, node states, frame kind, stop reason, whether a time limit is needed
CASES: list[tuple[str, dict[str, Any], str, list[str], str, str, bool]] = [
    ("PM-148", {"initial": _ONE, "max_time": 3.0}, "Time", [], "values", "time-limit", True),
    ("PM-148", {"params": {"gamma": 0.5}, "max_time": 2.0}, "Time", [], "values", "time-limit", True),
    ("PM-148", {"initial": _ONE, "variant": "classical", "max_time": 3.0}, "Time", [], "values",
     "time-limit", True),
    ("PM-167", {"initial": _ONE, "max_steps": 300}, "Step", [], "walker", "step-limit", False),
    ("PM-167", {"initial": _ONE, "variant": "distribution", "max_steps": 40}, "Iteration", [], "values",
     "", False),
    ("PM-321", {"initial": _ONE}, "Step", _ROTOR, "states", "absorbed", False),
    ("PM-321", {"params": {"arrows": "first"}, "max_steps": 100}, "Step", _ROTOR, "states", "step-limit", False),
    ("PM-321", {"params": {"sink": [0, 7]}, "variant": "open", "max_steps": 600}, "Step", [*_ROTOR, "sink"],
     "states", "step-limit", False),
]


@pytest.mark.parametrize(("model", "fields", "label", "states", "kind", "why", "needs_time"), CASES,
                         ids=[f"{c[0]}-{c[1].get('variant', 'main')}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   states: list[str], kind: str, why: str, needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["variants"][fields["variant"]] if "variant" in fields else spec["rule"]
    assert info["time_label"] == label and info["states"] == states
    assert info["needs_max_time"] is needs_time
    assert info["single_start"] is not (fields.get("variant") in ("classical", "distribution"))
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == kind
    assert n_frames > 0 and done["stop_reason"] and done["scalars"] and done["result_id"]
    if why:
        assert done["stop_reason"] == why
    if model == "PM-321" and "variant" not in fields and why == "absorbed":
        # 60 nodes with 3 links each: the circuit has 180 moves
        assert done["scalars"]["on_circuit"] == 1 and done["scalars"]["n_link_directions"] == 180
        assert done["scalars"]["steps"] == done["scalars"]["steps_before_circuit"] + 180
        assert done["scalars"]["start_node"] == 4
    if fields.get("variant") == "open":
        assert done["scalars"]["steps"] == 600 and done["scalars"]["walkers_left"] > 0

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
    line = _upload(client, "0 1\n1 2\n2 3")
    pieces = _upload(client, "0 1\n1 2\n2 0\n3 4\n4 5\n5 3")
    # quantum walk: a time limit, an undirected network, one start node
    assert "time limit" in errors({"model": "PM-148", "network_id": net, "initial": _ONE})
    assert "undirected" in errors({"model": "PM-148", "network_id": directed, "max_time": 1})
    two = client.post("/api/runs", json={"model": "PM-148", "network_id": net, "max_time": 1,
                                         "initial": {"mode": "nodes", "nodes": [0, 1]}})
    assert two.status_code == 422 and "exactly one node" in two.text
    # non-backtracking walk: undirected, two neighbours everywhere
    assert "undirected" in errors({"model": "PM-167", "network_id": directed})
    assert "at least two" in errors({"model": "PM-167", "network_id": line})
    stuck = client.post("/api/runs", json={"model": "PM-167", "network_id": line})
    assert stuck.status_code == 422 and "at least two" in stuck.text
    # rotor walk: connected; a directed network needs balanced nodes; sinks are node numbers
    apart = client.post("/api/runs", json={"model": "PM-321", "network_id": pieces})
    assert apart.status_code == 422 and "connected" in apart.text
    lopsided = _upload(client, "0 1\n1 2\n2 0\n0 2", directed=True)
    uneven = client.post("/api/runs", json={"model": "PM-321", "network_id": lopsided})
    assert uneven.status_code == 422 and "incoming" in uneven.text
    cycle = client.post("/api/experiments/check", json={"model": "PM-321", "network_id": directed}).json()
    assert cycle["ok"], cycle
    assert "sink" in errors({"model": "PM-321", "network_id": net, "variant": "open",
                             "params": {"sink": [1.5]}})
    outside = client.post("/api/runs", json={"model": "PM-321", "network_id": net, "variant": "open",
                                             "params": {"sink": [999]}})
    assert outside.status_code == 422 and "outside" in outside.text
    on_sink = client.post("/api/runs", json={"model": "PM-321", "network_id": net, "variant": "open",
                                             "params": {"sink": [4]}, "initial": _ONE})
    assert on_sink.status_code == 422 and "sink" in on_sink.text


def test_rules_are_dispatched_to_their_engines() -> None:
    quantum, walk, rotor = (unde.models.get(m) for m in ("PM-148", "PM-167", "PM-321"))
    assert isinstance(engine_for("E1", rotor.rule), RotorWalkEngine)
    assert engine_for("E1", rotor.rule_for("open")) is RULE_ENGINES["E1", "rotor-walk"]
    for spec, variants in ((quantum, (None, "classical")), (walk, (None, "distribution"))):
        for variant in variants:
            assert isinstance(engine_for("E3", spec.rule_for(variant)), LinearOperatorEngine)
    for spec in (quantum, walk, rotor):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-148", g)
    assert any("amplitude" in s for s in told.steps) and any("max_time" in s for s in told.steps)
    assert any("back on the start node" in t for t in told.thresholds)
    told = unde.explain("PM-167", g)
    assert any("never goes straight back" in s for s in told.steps)
    assert any("Theorem 1.1" in t for t in told.thresholds)
    other = unde.explain("PM-167", g, variant="distribution")
    assert any("every link in each direction" in s for s in other.steps)
    told = unde.explain("PM-321", g)
    assert any("strict rotation" in s for s in told.steps)
    assert any("circuit of 180 moves" in t for t in told.thresholds)
    assert any("moves on average" in t for t in told.thresholds)
    opened = unde.explain("PM-321", g, variant="open")
    assert any("sinks" in s for s in opened.steps)
    uneven = unde.graphs.barabasi_albert(50, 2, seed=1)
    if int(uneven.out_degree.min()) >= 2:
        assert any("in proportion" in t for t in unde.explain("PM-167", uneven).thresholds)


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-167", g, seed=4, max_steps=500)
    b = unde.simulate("PM-167", g, seed=4, max_steps=500)
    assert np.array_equal(a.series["position"], b.series["position"])
    walk = a.series["position"]
    assert np.all(walk[2:] != walk[:-2])
    flow = unde.simulate("PM-167", g, variant="distribution", initial=[3], max_steps=400)
    assert flow.stop_reason == "absorbed" and np.allclose(flow.node["final_value"], 1 / 40)
    q = unde.simulate("PM-148", g, seed=2, max_time=4.0)
    assert np.allclose(q.series["sum"], 1.0) and q.node["initial_value"].max() == 1.0
    r1 = unde.simulate("PM-321", g, seed=6)
    r2 = unde.simulate("PM-321", g, seed=6)
    assert r1.stop_reason == "absorbed" and r1.scalars == r2.scalars
    assert r1.t.size == r1.scalars["steps"] + 1
    assert r1.series["unvisited"][-1] == 0 and r1.series["walker"][0] == 1
    limited = unde.simulate("PM-321", g, seed=6, max_steps=10)
    assert limited.stop_reason == "step-limit" and limited.scalars["steps_before_circuit"] == -1
