"""Three models run by engine E5 without a network, through the web service:
the renewal-equation epidemic (PM-164), SEISMIC (PM-144) and the long-term
citation model (PM-196).  Catalogue entry, check before the run, explanation,
a streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde import explain, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e5_popularity import AgeingAttachmentEngine, DelayedOffspringEngine
from unde.models import get
from unde.spec import DelayedOffspringRule


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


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


# model, request fields, stop reason of the single run
CASES: list[tuple[str, dict[str, Any], str]] = [
    ("PM-164", {"params": {"seeds": 20}, "max_time": 12.0}, "time-limit"),
    ("PM-164", {"params": {"R": 0.7, "seeds": 30}}, "absorbed"),
    ("PM-164", {"params": {"seeds": 20, "change_factor": 0.3, "change_time": 40.0}, "max_steps": 400},
     "step-limit"),
    ("PM-144", {}, "absorbed"),
    ("PM-144", {"params": {"p": 0.002, "n_first": 50000, "n_mean": 300, "observe_at": 600,
                           "alpha": 0.803, "gamma": 0.2}, "max_time": 7200.0}, "time-limit"),
    ("PM-196", {}, "absorbed"),
    ("PM-196", {"params": {"fitness": 1.0, "immediacy": 7.0, "longevity": 0.5}, "max_time": 900.0},
     "time-limit"),
]


@pytest.mark.parametrize(("model", "fields", "why"), CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == "Time" and info["states"] == []
    assert info["needs_max_time"] is False
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["substrates"] == ["none"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["stop_reason"] == why and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-164":
        assert scalars["n_events"] >= fields["params"]["seeds"]
        assert (scalars["waiting"] == 0) is (why == "absorbed")
    if model == "PM-144":
        assert scalars["reshares"] == scalars["n_events"] - 1 > 0
        assert scalars["reshares_at_observation"] <= scalars["reshares"]
        assert scalars["estimated_infectiousness"] > 0 and scalars["predicted_reshares"] > 0
    if model == "PM-196":
        assert scalars["citations"] > 0 and scalars["ultimate_impact"] > scalars["expected_citations"] > 0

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

    net = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 30, "mean_degree": 3},
                                             "seed": 3}).json()["id"]
    for model in ("PM-164", "PM-144", "PM-196"):
        assert "no network" in errors({"model": model, "network_id": net})
    assert "seeds" in errors({"model": "PM-164", "params": {"seeds": 2.5}})
    assert "generation_sd" in errors({"model": "PM-164", "params": {"generation_sd": 0}})
    assert ">= 0" in errors({"model": "PM-164", "params": {"R": -1}})
    assert "theta" in errors({"model": "PM-144", "params": {"theta": 1.0}})
    assert "s0" in errors({"model": "PM-144", "params": {"s0": 0}})
    assert "longevity" in errors({"model": "PM-196", "params": {"longevity": 0}})
    assert "fitness" in errors({"model": "PM-196", "params": {"fitness": -0.1}})


def test_each_rule_kind_has_its_own_engine() -> None:
    for model, cls, kind in (("PM-164", DelayedOffspringEngine, "delayed-offspring"),
                             ("PM-144", DelayedOffspringEngine, "delayed-offspring"),
                             ("PM-196", AgeingAttachmentEngine, "ageing-attachment")):
        spec = get(model)
        assert spec.engine == "E5" and spec.rule.kind == kind
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, cls) and engine is RULE_ENGINES["E5", kind]


def test_rule_fields_come_in_groups() -> None:
    base = {"rate": "p", "kernel": "plateau-power", "kernel_a": "a", "kernel_b": "b"}
    DelayedOffspringRule(**base)  # type: ignore[arg-type]
    for extra in ({"weight": "n"}, {"change_time": "t"}, {"forecast_at": "t", "forecast_alpha": "a"},
                  {"forecast_at": "t", "forecast_alpha": "a", "forecast_gamma": "g"}):
        with pytest.raises(ValueError, match=r"together|forecast"):
            DelayedOffspringRule(**base, **extra)  # type: ignore[arg-type]


def test_explanations_follow_the_parameters() -> None:
    growing = " ".join(explain("PM-164", None, {}).thresholds)
    assert "0.2" in growing and "doubling" in growing
    ending = " ".join(explain("PM-164", None, {"R": 0.5}).thresholds)
    assert "every outbreak ends" in ending and "2 infections" in ending
    cut = " ".join(explain("PM-164", None, {"change_factor": 0.5}).thresholds)
    assert "After the change" in cut and "0.87" in cut
    post = " ".join(explain("PM-144", None, {}).thresholds)
    assert "0.01" in post and "200 reshares" in post
    assert "no finite number" in " ".join(explain("PM-144", None, {"p": 0.05}).thresholds)
    paper = " ".join(explain("PM-196", None, {}).thresholds)
    assert "499.1" in paper and "1604" in paper


def test_limits_end_runs_that_would_not_end() -> None:
    grown = simulate("PM-164", None, {"seeds": 10}, seed=1)
    assert grown.stop_reason == "step-limit" and grown.scalars["n_events"] == 100_010
    assert simulate("PM-144", None, {"p": 1e6}, seed=1).stop_reason == "size-limit"
    assert simulate("PM-196", None, {"fitness": 40.0}, seed=1, max_steps=2000).stop_reason == "step-limit"
