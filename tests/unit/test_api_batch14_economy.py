"""The production-network shock model (PM-140) through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble.  Also: the two models of the package that are
blocked are listed as such."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e3_production import ProductionNetworkEngine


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


_STAR = "\n".join(f"0 {j}" for j in range(1, 12))
# request fields, the network (None: a 3-regular network of 60 nodes; else an edge list), stop reason
CASES: list[tuple[dict[str, Any], str | None, str]] = [
    ({}, None, "absorbed"),
    ({"params": {"alpha": 0.2, "sigma": 0.1, "shock_law": "laplace", "own_share": 0.3}, "max_steps": 5},
     None, "step-limit"),
    ({"params": {"shock_law": "uniform"}}, _STAR, "absorbed"),
]


@pytest.mark.parametrize(("fields", "edges", "why"), CASES, ids=[f"PM-140-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], edges: str | None,
                                   why: str) -> None:
    label = "Order of interconnection"
    detail = client.get("/api/models/PM-140")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert info["init_modes"] == []
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    net = _network(client) if edges is None else _upload(client, edges, directed=True)
    body = {"model": "PM-140", "seed": 5, "network_id": net, **fields}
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    alpha, sigma = params.get("alpha", 0.45), params.get("sigma", 0.058)
    if edges is None:
        # a regular network: every sector has influence 1/60
        assert scalars["n_nodes"] == 60
        assert abs(scalars["influence_norm"] - 1 / np.sqrt(60)) < 1e-12
        assert abs(scalars["aggregate_volatility"] - sigma / np.sqrt(60)) < 1e-12
        assert abs(scalars["amplification"] - 1.0) < 1e-10
    else:
        # the star: the centre has influence 1 - alpha + alpha / n
        assert scalars["n_nodes"] == 12 and scalars["most_influential_sector"] == 0
        assert abs(scalars["largest_influence"] - (1 - alpha + alpha / 12)) < 1e-12
        assert scalars["amplification"] > 1.5
    assert abs(scalars["aggregate_output"]) < 8 * scalars["aggregate_volatility"]
    assert (scalars["series_gap"] < 1e-9) == (why == "absorbed")
    if why == "step-limit":
        assert scalars["orders_summed"] == fields["max_steps"]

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
    assert "strictly between 0 and 1" in errors({"model": "PM-140", "network_id": net, "params": {"alpha": 1.0}})
    assert "one number per node" in errors({"model": "PM-140", "network_id": net,
                                            "params": {"own_share": [0.1, 0.2]}})
    assert "one of" in errors({"model": "PM-140", "network_id": net, "params": {"shock_law": "cauchy"}})
    negative = _upload(client, "0 1 1.0\n1 2 -2.0\n2 0 1.0", directed=True, weighted=True)
    assert "negative" in errors({"model": "PM-140", "network_id": negative})
    directed = _upload(client, "0 1\n1 2\n2 0", directed=True)
    assert client.post("/api/experiments/check", json={"model": "PM-140", "network_id": directed}).json()["ok"]


def test_rule_is_dispatched_to_its_engine_and_blocked_models_are_listed() -> None:
    spec = unde.models.get("PM-140")
    assert isinstance(engine_for("E3", spec.rule), ProductionNetworkEngine)
    assert engine_for("E3", spec.rule) is RULE_ENGINES["E3", "production-network"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)
    for blocked in ("PM-142", "PM-222"):
        assert "REGISTRY_ISSUES 17.B" in unde.models.BLOCKED[blocked]
        with pytest.raises(KeyError):
            unde.models.get(blocked)


def test_explanation_names_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 3, seed=3)
    told = unde.explain("PM-140", g)
    assert told.steps and told.watch and told.thresholds
    assert any("time limit" in s for s in told.steps)
    assert any("balanced" in t for t in told.thresholds)
    star = unde.graphs.star(30)
    assert any("node 0" in t for t in unde.explain("PM-140", star).thresholds)


def test_runs_are_reproducible_and_differ_only_in_the_shocks() -> None:
    g = unde.graphs.barabasi_albert(80, 2, seed=1)
    a, b, c = (unde.simulate("PM-140", g, seed=s) for s in (4, 4, 5))
    assert np.array_equal(a.node["shock"], b.node["shock"])
    assert a.scalars["aggregate_output"] == b.scalars["aggregate_output"]
    assert not np.array_equal(a.node["shock"], c.node["shock"])
    assert np.array_equal(a.node["influence"], c.node["influence"])
    assert abs(a.node["influence"].sum() - 1.0) < 1e-12
