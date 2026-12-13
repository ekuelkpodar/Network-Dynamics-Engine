"""Three models of activity over time through the web service: novelty-decay
attention (PM-195), the cascading Poisson activity model (PM-228) and the
Galves–Löcherbach neuron network (PM-242).  Catalogue entry, check before the
run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e5_activity import (
    CascadingPoissonEngine,
    DiscountedGrowthEngine,
    SpikeChainEngine,
)
from unde.models import get


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    if which == "directed":
        r = client.post("/api/networks", json={"generator": "directed_random",
                                               "args": {"n": 80, "mean_degree": 1.5}, "seed": 3})
    elif which == "weighted":
        text = "\n".join(f"{i} {(i + 1) % 12} {(-1.0) ** i * (1 + i % 3)}" for i in range(12))
        r = client.post("/api/networks/upload", json={"text": text, "directed": True, "weighted": True})
    else:
        r = client.post("/api/networks", json={"generator": "erdos_renyi",
                                               "args": {"n": 80, "mean_degree": 3}, "seed": 3})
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


# model, network, request fields, time label, node states, frame kind, stop reason, needs a time limit
CASES: list[tuple[str, str, dict[str, Any], str, list[str], str, str, bool]] = [
    ("PM-195", "none", {}, "Step", [], "series", "step-limit", False),
    ("PM-195", "none", {"params": {"mu": 0.02, "noise": "lognormal", "decay_exponent": 1.0,
                                   "decay_rate": 0.05, "initial_count": 30}, "max_steps": 200},
     "Step", [], "series", "step-limit", False),
    ("PM-228", "none", {"max_time": 336.0}, "Time", [], "series", "time-limit", True),
    ("PM-228", "none", {"params": {"per_week": 50, "burst_rate": 10, "weekly": [1, 1, 1, 1, 1, 1, 1],
                                   "daily": [0, 1, 2, 1], "burst_sizes": [0.5, 0, 0.5]}, "max_time": 168.0},
     "Time", [], "series", "time-limit", True),
    ("PM-242", "directed", {"max_steps": 150}, "Step", ["quiet", "spike"], "states", "step-limit", False),
    ("PM-242", "undirected", {"params": {"spontaneous": 0.05, "gain": 0.1, "leak": 0.8}, "max_steps": 100},
     "Step", ["quiet", "spike"], "states", "step-limit", False),
    ("PM-242", "weighted", {"params": {"gain": 0.3}, "max_steps": 100},
     "Step", ["quiet", "spike"], "states", "step-limit", False),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "states", "kind", "why", "needs_time"),
                         CASES, ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, network: str, fields: dict[str, Any],
                                   label: str, states: list[str], kind: str, why: str,
                                   needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == states
    assert info["needs_max_time"] is needs_time
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if network == "none" else ["static"])
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == kind
    assert n_frames > 0 and done["stop_reason"] == why and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-195":
        assert scalars["steps"] == fields.get("max_steps", 1440)
        assert scalars["final_count"] > fields.get("params", {}).get("initial_count", 1.0)
    if model == "PM-228":
        assert scalars["n_events"] >= scalars["n_active_intervals"] > 0
        assert scalars["duration"] < fields["max_time"]
    if model == "PM-242":
        assert scalars["steps"] == fields["max_steps"] and scalars["n_spikes"] > 0
        assert scalars["final_quiet"] + scalars["final_spike"] == scalars["n_nodes"]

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

    net = _network(client, "directed")
    assert "time limit" in errors({"model": "PM-228"})
    assert "seven" in errors({"model": "PM-228", "max_time": 10, "params": {"weekly": [1, 1, 1]}})
    assert "not all zero" in errors({"model": "PM-228", "max_time": 10, "params": {"daily": [0, 0]}})
    assert "burst_sizes" in errors({"model": "PM-228", "max_time": 10, "params": {"burst_sizes": [0.5, -0.5]}})
    assert "per_week" in errors({"model": "PM-228", "max_time": 10, "params": {"per_week": 0}})
    assert "mu" in errors({"model": "PM-195", "params": {"mu": 0}})
    assert "noise" in errors({"model": "PM-195", "params": {"noise": "normal"}})
    assert "no network" in errors({"model": "PM-195", "network_id": net})
    assert "network" in errors({"model": "PM-242"})
    assert "spontaneous" in errors({"model": "PM-242", "network_id": net, "params": {"spontaneous": 1.5}})
    assert "gain" in errors({"model": "PM-242", "network_id": net, "params": {"gain": -1}})


def test_each_rule_kind_has_its_own_engine() -> None:
    for model, cls, kind in (("PM-195", DiscountedGrowthEngine, "discounted-growth"),
                             ("PM-228", CascadingPoissonEngine, "cascading-poisson"),
                             ("PM-242", SpikeChainEngine, "spike-chain")):
        spec = get(model)
        assert spec.engine == "E5" and spec.rule.kind == kind
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, cls) and engine is RULE_ENGINES["E5", kind]


def test_growth_stops_before_the_count_overflows() -> None:
    from unde import simulate

    r = simulate("PM-195", None, {"mu": 50.0, "mean_to_variance": 1.0, "decay_rate": 0.0}, seed=1)
    assert r.stop_reason == "size-limit" and 0 < r.scalars["final_count"] < float("inf")
    assert r.scalars["log_growth"] <= 700.0
