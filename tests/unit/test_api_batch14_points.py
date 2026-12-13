"""Three models through the web service: the household epidemic with two
levels of mixing (PM-264), the spatio-temporal self-exciting point process
(PM-096) and the topic-aware cascade (PM-103).  Catalogue entry, check before
the run, explanation, a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from unde import explain, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_households import TwoLevelMixingEngine
from unde.engines.e2_monotone import MonotoneActivationEngine
from unde.engines.e5_spatial import SpatialHawkesEngine
from unde.spec import ActivationRule
from unde.substrates.generators import erdos_renyi, interdependent
from unde.substrates.higher_order import equal_groups


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _generated(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _network_for(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    if which == "households":
        return _generated(client, "equal_groups", {"n": 1500, "size": 5})
    if which == "mixed households":
        return _generated(client, "gatherings", {"n": 1200, "shares": [0.1, 0.2, 0.3, 0.4]})
    if which == "ring":
        return _generated(client, "ring", {"n": 600})
    if which == "layers":
        return _generated(client, "interdependent", {"n": 300, "mean_degree_a": 5.0, "mean_degree_b": 4.0})
    if which == "weighted":
        text = "\n".join(f"{u} {v} {w}" for u, v, w in [(0, 1, 0.5), (1, 2, 0.4), (0, 2, 0.3), (2, 3, 0.9),
                                                        (3, 0, 0.6), (3, 4, 0.5), (1, 4, 0.2)])
        r = client.post("/api/networks/upload", json={"text": text, "directed": True, "weighted": True})
        assert r.status_code == 200, r.text
        return str(r.json()["id"])
    assert which == "er"
    return _generated(client, "erdos_renyi", {"n": 300, "mean_degree": 6})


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


# model, network, request fields, stop reason of the single run, time label, kind of frame
CASES: list[tuple[str, str, dict[str, Any], str, str, str]] = [
    ("PM-264", "households", {"initial": {"mode": "random", "count": 20}}, "absorbed", "Time", "states"),
    ("PM-264", "mixed households", {"params": {"period": "gamma", "lambda_G": 0.9},
                                    "initial": {"mode": "random", "count": 10}}, "absorbed", "Time", "states"),
    ("PM-264", "ring", {"params": {"period": "constant", "lambda_L": 0.7, "lambda_G": 0.8},
                        "initial": {"mode": "nodes", "nodes": [0, 300]}, "max_time": 2.0},
     "time-limit", "Time", "states"),
    ("PM-096", "none", {"max_time": 4.0}, "time-limit", "Time", "series"),
    ("PM-096", "none", {"params": {"m": 2.0, "omega": 0.05}, "max_time": 100.0, "max_steps": 3000},
     "step-limit", "Time", "series"),
    ("PM-103", "er", {"initial": {"mode": "random", "count": 5}}, "absorbed", "Round", "states"),
    ("PM-103", "layers", {"params": {"topic_mix": [0.9, 0.1], "strength": [0.4, 0.1]},
                          "initial": {"mode": "random", "count": 5}}, "absorbed", "Round", "states"),
    ("PM-103", "weighted", {"params": {"topic_mix": [0.5, 0.5], "strength": [1.0, 0.5]},
                            "variant": "linear-threshold", "initial": {"mode": "nodes", "nodes": [0]}},
     "absorbed", "Round", "states"),
]


@pytest.mark.parametrize(("model", "network", "fields", "why", "label", "frames"), CASES,
                         ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, network: str, fields: dict[str, Any],
                                   why: str, label: str, frames: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label
    assert info["needs_max_time"] is (model == "PM-096")
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    net = _network_for(client, network)
    if net is not None:
        body["network_id"] = net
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == frames
    assert n_frames > 0 and done["stop_reason"] == why and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-264":
        assert scalars["final_size"] >= 1
        assert scalars["local_infections"] + scalars["global_infections"] < scalars["final_size"]
        if network == "ring":
            assert scalars["threshold"] is None  # the household formulas do not apply
        else:
            assert scalars["threshold"] > 0 and scalars["groups_infected"] > 0
    if model == "PM-096":
        assert scalars["n_events"] == scalars["n_background"] + scalars["n_triggered"] > 0
        assert scalars["n_inside"] <= scalars["n_events"]
    if model == "PM-103":
        assert scalars["cascade_size"] >= 1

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
        return " ".join(out["errors"]).lower()

    er = _network_for(client, "er")
    groups = _network_for(client, "households")
    layers = _network_for(client, "layers")
    assert "time limit" in errors({"model": "PM-096"})
    assert "no network" in errors({"model": "PM-096", "network_id": er, "max_time": 1.0})
    assert "sigma" in errors({"model": "PM-096", "params": {"sigma": 0}, "max_time": 1.0})
    assert "runs on" in errors({"model": "PM-264", "network_id": layers})
    assert "period_mean" in errors({"model": "PM-264", "network_id": groups, "params": {"period_mean": 0}})
    assert "period must be one of" in errors({"model": "PM-264", "network_id": groups,
                                             "params": {"period": "weibull"}})
    assert "runs on" in errors({"model": "PM-103", "network_id": groups})
    assert "sum to 1" in errors({"model": "PM-103", "network_id": er, "params": {"topic_mix": [0.5, 0.2, 0.2]}})
    assert "2 layers" in errors({"model": "PM-103", "network_id": layers})
    assert "[0, 1]" in errors({"model": "PM-103", "network_id": er, "params": {"strength": [2.0, 0.1, 0.1]}})
    # the linear-threshold variant on a network without weights: too much weight into a node
    assert "sum to more than 1" in errors({"model": "PM-103", "network_id": er, "variant": "linear-threshold",
                                           "params": {"strength": [1.0, 1.0, 1.0]}})


def test_each_model_runs_on_its_engine() -> None:
    for model, cls, kind in (("PM-264", TwoLevelMixingEngine, "two-level-mixing"),
                             ("PM-096", SpatialHawkesEngine, "spatial-hawkes")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, cls) and engine is RULE_ENGINES[spec.engine, kind]
    topics = models.get("PM-103")
    assert topics.engine == "E2" and isinstance(topics.rule, ActivationRule) and topics.rule.topic_mix
    assert type(engine_for("E2", topics.rule)) is MonotoneActivationEngine  # the existing engine, reused
    assert set(topics.variants) == {"linear-threshold"}


def test_topic_fields_come_together() -> None:
    with pytest.raises(ValueError, match="both"):
        ActivationRule(mechanism="edge-probability", probability="p", topic_mix="g")
    with pytest.raises(ValueError, match="topic-aware"):
        ActivationRule(mechanism="edge-weight-cutoff", cutoff="c", topic_mix="g", topic_strength="q")
    # the rules without topics are unchanged
    assert models.get("PM-015").rule.topic_mix is None


def test_explanations_follow_the_parameters() -> None:
    homes = explain("PM-264", equal_groups(500, 5, seed=1), {})
    told = " ".join(homes.thresholds)
    assert "R_* = 1.517" in told and "0.3296" in told and "50.8%" in told and "0.329" in told
    assert "household" in " ".join(homes.steps) and "no time limit" in " ".join(homes.steps).lower()
    calm = " ".join(explain("PM-264", equal_groups(500, 5, seed=1), {"lambda_G": 0.2}).thresholds)
    assert "stays small" in calm
    big = " ".join(explain("PM-264", equal_groups(400, 40, seed=1), {}).thresholds)
    assert "larger than 30" in big
    loop = " ".join(explain("PM-264", erdos_renyi(100, 4.0, seed=1), {}).thresholds)
    assert "R_G" in loop and "R_*" not in loop

    events = explain("PM-096", None, {})
    told = " ".join(events.thresholds)
    assert "cluster of 4 events" in told and "200 events per unit time" in told
    assert "time limit" in " ".join(events.steps)
    assert "grows without bound" in " ".join(explain("PM-096", None, {"m": 1.2}).thresholds)

    item = explain("PM-103", erdos_renyi(100, 4.0, seed=1), {})
    assert "0.14" in " ".join(item.thresholds)
    assert "independent cascade" in " ".join(item.steps)
    other = explain("PM-103", erdos_renyi(100, 4.0, seed=1), {}, variant="linear-threshold")
    assert "linear threshold" in " ".join(other.steps)
    layered = explain("PM-103", interdependent(100, 4.0, seed=1), {"topic_mix": [0.5, 0.5], "strength": [0.2, 0.4]})
    assert "0.3" in " ".join(layered.thresholds)


def test_limits_end_runs_that_would_not_end() -> None:
    assert simulate("PM-096", None, {"m": 5.0, "omega": 0.01}, seed=1, max_time=1e6,
                    max_steps=5000).stop_reason == "step-limit"
    # a huge global rate: everyone is infected almost at once and the run still ends
    quick = simulate("PM-264", equal_groups(2000, 4, seed=1), {"lambda_G": 1e9}, initial=1, seed=1)
    assert quick.stop_reason == "absorbed" and quick.scalars["final_size"] == 2000
    engine = engine_for("E1", models.get("PM-264").rule)
    assert isinstance(engine, TwoLevelMixingEngine)
    saved = engine.pending_limit
    try:
        engine.pending_limit = 100
        capped = simulate("PM-264", equal_groups(2000, 4, seed=1), {"lambda_G": 1e9}, initial=1, seed=1)
    finally:
        engine.pending_limit = saved
    assert capped.stop_reason == "size-limit"
    states = np.bincount(capped.node["final_state"], minlength=3)
    assert states.sum() == 2000
