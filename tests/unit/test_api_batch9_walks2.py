"""Three walk models through the web service: extreme events of random walkers
(PM-204), fractional diffusion (PM-033) and the self-avoiding walk (PM-168).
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
from unde.engines.e1_avoid import SelfAvoidingWalkEngine
from unde.engines.e3_linear import LinearOperatorEngine
from unde.engines.e3_walkers import WalkerLoadEngine


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "barabasi_albert",
                                           "args": {"n": 120, "m": 2}, "seed": 3})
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
# model, request fields, time label, node states, frame kind, stop reason, whether a time limit is needed
CASES: list[tuple[str, dict[str, Any], str, list[str], str, str, bool]] = [
    ("PM-204", {"max_steps": 40}, "Step", ["ordinary load", "extreme load"], "states", "step-limit", False),
    ("PM-204", {"params": {"walkers_per_link": 5, "threshold": 2, "start": "uniform"}, "max_steps": 40},
     "Step", ["ordinary load", "extreme load"], "states", "step-limit", False),
    ("PM-033", {"params": {}, "initial": _ONE, "max_time": 3.0}, "Time", [], "values", "time-limit", True),
    ("PM-033", {"params": {"gamma": 0.75}, "initial": _ONE, "variant": "walker", "max_steps": 200},
     "Step", [], "walker", "step-limit", False),
    ("PM-033", {"params": {"gamma": 0.25}, "initial": _ONE, "variant": "distribution", "max_steps": 50},
     "Iteration", [], "values", "", False),
    ("PM-168", {"initial": _ONE}, "Step", ["unvisited", "visited", "walker"], "states", "absorbed", False),
    ("PM-168", {"variant": "non-reversal"}, "Step", ["unvisited", "visited", "walker"], "states",
     "absorbed", False),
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
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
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
    if model == "PM-204":
        assert done["scalars"]["steps"] == 40
        assert done["scalars"]["walkers"] == round(body.get("params", {}).get("walkers_per_link", 2) * 237)  # the network has 237 links
    if model == "PM-168":
        assert 1 <= done["scalars"]["length"] < 120 and done["scalars"]["ended"] == 1
        # one frame per step, and a last one for the attempt on which the walk ended
        assert n_frames == done["scalars"]["length"] + 1
        if "initial" in fields:
            assert done["scalars"]["start_node"] == 4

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
    pieces = _upload(client, "0 1\n1 2\n2 0\n3 4\n4 5\n5 3")
    directed = _upload(client, "0 1\n1 2\n2 0", directed=True)
    # fractional diffusion: a time limit, an exponent in range, a connected undirected network
    assert "time limit" in errors({"model": "PM-033", "network_id": net, "initial": _ONE})
    assert "gamma" in errors({"model": "PM-033", "network_id": net, "initial": _ONE, "max_time": 1,
                              "params": {"gamma": 1.5}})
    assert "connected" in errors({"model": "PM-033", "network_id": pieces, "max_time": 1,
                                  "initial": {"mode": "nodes", "nodes": [0]}})
    assert "undirected" in errors({"model": "PM-033", "network_id": directed, "max_time": 1,
                                   "initial": {"mode": "nodes", "nodes": [0]}})
    zero = client.post("/api/runs", json={"model": "PM-033", "network_id": net, "initial": _ONE,
                                          "max_time": 1, "params": {"gamma": 0}})
    assert zero.status_code == 422 and "above 0" in zero.text
    # walkers: a positive number of them, an undirected connected network
    assert "greater than 0" in errors({"model": "PM-204", "network_id": net,
                                       "params": {"walkers_per_link": 0}})
    assert "start" in errors({"model": "PM-204", "network_id": net, "params": {"start": "elsewhere"}})
    assert "undirected" in errors({"model": "PM-204", "network_id": directed})
    apart = client.post("/api/runs", json={"model": "PM-204", "network_id": pieces})
    assert apart.status_code == 422 and "connected" in apart.text
    # self-avoiding walk: undirected; the non-reversal walk needs two neighbours everywhere
    assert "undirected" in errors({"model": "PM-168", "network_id": directed})
    line = _upload(client, "0 1\n1 2\n2 3")
    stuck = client.post("/api/runs", json={"model": "PM-168", "network_id": line, "variant": "non-reversal"})
    assert stuck.status_code == 422 and "at least two" in stuck.text
    fine = client.post("/api/experiments/check", json={"model": "PM-168", "network_id": line}).json()
    assert fine["ok"], fine


def test_rules_are_dispatched_to_their_engines() -> None:
    walkers, frac, saw = (unde.models.get(m) for m in ("PM-204", "PM-033", "PM-168"))
    assert isinstance(engine_for("E3", walkers.rule), WalkerLoadEngine)
    assert engine_for("E3", walkers.rule) is RULE_ENGINES["E3", "walker-load"]
    assert isinstance(engine_for("E1", saw.rule), SelfAvoidingWalkEngine)
    assert engine_for("E1", saw.rule_for("non-reversal")) is RULE_ENGINES["E1", "self-avoiding-walk"]
    for variant in (None, "walker", "distribution"):
        assert isinstance(engine_for("E3", frac.rule_for(variant)), LinearOperatorEngine)
    for spec in (walkers, frac, saw):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.barabasi_albert(120, 2, seed=3)
    told = unde.explain("PM-204", g)
    assert any("standard deviations above its own mean" in s for s in told.steps)
    assert any("binomial" in t for t in told.thresholds)
    told = unde.explain("PM-033", g, {"gamma": 0.5})
    assert any("L^γ" in s for s in told.steps)
    assert any("Global time" in t for t in told.thresholds)
    walker = unde.explain("PM-033", g, {"gamma": 0.5}, variant="walker")
    assert any("Lévy flight" in s for s in walker.steps)
    told = unde.explain("PM-168", g)
    assert any("blocked" in s for s in told.steps)
    assert any("Eq. 23" in t for t in told.thresholds) and any("Eq. 17" in t for t in told.thresholds)
    other = unde.explain("PM-168", g, variant="non-reversal")
    assert any("run into itself" in s for s in other.steps)


def test_walker_load_run_is_reproducible_and_conserves_walkers() -> None:
    g = unde.graphs.barabasi_albert(80, 2, seed=1)
    a = unde.simulate("PM-204", g, seed=4, max_steps=25)
    b = unde.simulate("PM-204", g, seed=4, max_steps=25)
    assert np.array_equal(a.node["final_load"], b.node["final_load"])
    assert a.node["final_load"].sum() == a.scalars["walkers"] == 2 * g.n_edges
    assert np.array_equal(a.node["final_state"], a.node["final_load"] > a.node["threshold"])
    assert a.t.size == 26 and a.series["ordinary load"][0] + a.series["extreme load"][0] == 80
    many = unde.ensemble("PM-204", g, n=3, seed=4, max_steps=25)
    assert many.scalars["extreme_events"][0] == a.scalars["extreme_events"]
