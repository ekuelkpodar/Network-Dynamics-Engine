"""Distributed Bellman-Ford (PM-300) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble.  Signed consensus (PM-110) and the Kalman consensus
filter (PM-297) are blocked and say why."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e3_distance import DistributedShortestPathEngine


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


# the four-node example of the verification tests: distances to node 0 are 0, 3, 1, 8
WEIGHTED = "0 1 4\n0 2 1\n1 2 2\n1 3 5\n2 3 9"
# nodes 3 and 4 reach only each other
SPLIT = "0 1\n1 2\n3 4"

# network (None: random regular, 60 nodes), request fields, stop reason
CASES: list[tuple[str | None, dict[str, Any], str]] = [
    (None, {}, "absorbed"),
    (None, {"params": {"order": "random", "start": "zero", "destination": 7}}, "absorbed"),
    (WEIGHTED, {"params": {"start": "zero"}}, "absorbed"),
    (WEIGHTED, {"params": {"order": "random"}}, "absorbed"),
    (SPLIT, {}, "absorbed"),
    (SPLIT, {"params": {"start": "zero"}, "max_steps": 30}, "step-limit"),
]


@pytest.mark.parametrize(("text", "fields", "why"), CASES, ids=[f"PM-300-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, text: str | None, fields: dict[str, Any],
                                   why: str) -> None:
    model = "PM-300"
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == "Round" and info["states"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False and info["init_modes"] == []
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    net = _network(client) if text is None else _upload(client, text, weighted=text is WEIGHTED)
    body = {"model": model, "seed": 5, "network_id": net, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Round"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    assert bool(scalars["converged"]) == (why == "absorbed")
    assert scalars["destination"] == fields.get("params", {}).get("destination", 0)
    if text is None:
        assert scalars["n_nodes"] == 60 == scalars["nodes_correct"] == scalars["nodes_reachable"]
        assert scalars["n_links"] == 180
    elif text is WEIGHTED:
        assert scalars["nodes_correct"] == 4 and scalars["largest_distance"] == 8.0
    else:
        assert scalars["nodes_reachable"] == 3 and scalars["largest_distance"] == 2.0
        assert scalars["nodes_correct"] == (5 if why == "absorbed" else 3)
        if why == "step-limit":
            assert scalars["rounds"] == 30 and scalars["rounds_to_correct"] == -1
    # the stored result can be fetched, also when some estimates are infinite
    stored = client.get(f"/api/results/{done['result_id']}")
    assert stored.status_code == 200, stored.text

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_model_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    net = _network(client)
    assert "only the nodes 0 to 59" in errors({"model": "PM-300", "network_id": net, "params": {"destination": 60}})
    assert "number of a node" in errors({"model": "PM-300", "network_id": net, "params": {"destination": 2.5}})
    # directed networks are allowed: a link is one-way
    directed = _upload(client, "1 0\n2 1\n0 2", directed=True)
    assert client.post("/api/experiments/check", json={"model": "PM-300", "network_id": directed}).json()["ok"]


def test_blocked_models_say_why(client: TestClient) -> None:
    for model, word in (("PM-110", "Altafini"), ("PM-297", "Olfati-Saber")):
        assert word in unde.models.BLOCKED[model] and "REGISTRY_ISSUES 19.C" in unde.models.BLOCKED[model]
        with pytest.raises(KeyError):
            unde.models.get(model)


def test_rule_is_dispatched_to_its_engine() -> None:
    spec = unde.models.get("PM-300")
    assert isinstance(engine_for("E3", spec.rule), DistributedShortestPathEngine)
    assert engine_for("E3", spec.rule) is RULE_ENGINES["E3", "distributed-shortest-path"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)
    # the earlier models of the same engine keep theirs
    assert engine_for("E3", unde.models.get("PM-294").rule) is not engine_for("E3", spec.rule)


def test_explanation_names_the_rule_and_the_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-300", g)
    assert told.steps and told.watch and told.thresholds
    assert any("Proposition 2" in t for t in told.thresholds)
    assert any("No time limit" in s for s in told.steps)
    rounds = unde.analytic.bellman_ford_rounds(g, 0)
    assert any(f"after {rounds} rounds" in t for t in told.thresholds)
    low = unde.explain("PM-300", g, {"start": "zero"})
    assert any("link lengths" in t for t in low.thresholds)
    assert unde.explain("PM-294", g).steps != told.steps


def test_runs_are_reproducible() -> None:
    g = unde.graphs.random_regular(40, 4, seed=1)
    a = unde.simulate("PM-300", g, {"order": "random", "start": "zero"}, seed=4)
    b = unde.simulate("PM-300", g, {"order": "random", "start": "zero"}, seed=4)
    assert np.array_equal(a.node["estimate"], b.node["estimate"]) and a.scalars == b.scalars
    ens = unde.ensemble("PM-300", g, {"order": "random"}, n=6, seed=2)
    assert np.all(ens.scalars["converged"] == 1) and np.all(ens.scalars["nodes_correct"] == 40)
