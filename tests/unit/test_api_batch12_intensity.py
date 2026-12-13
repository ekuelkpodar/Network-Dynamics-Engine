"""Two models run by engine E5 without a network, through the web service:
the reinforced Poisson process (PM-143) and the Hawkes intensity process
(PM-145).  Catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble.  Continuous-time branching
(PM-084) is blocked and says why."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde import explain, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e5_intensity import IntensityRecursionEngine
from unde.engines.e5_popularity import AgeingAttachmentEngine
from unde.spec import AgeingAttachmentRule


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


# model, request fields, stop reason of the single run, time label
CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("PM-143", {}, "absorbed", "Time"),
    ("PM-143", {"params": {"fitness": 2.0, "observe_at": 5.0, "predict_at": 12.0}, "max_time": 20.0},
     "time-limit", "Time"),
    ("PM-143", {"params": {"fitness": 1.5}, "max_time": 6.0}, "time-limit", "Time"),
    ("PM-145", {}, "step-limit", "Step"),
    ("PM-145", {"params": {"mu": 79.85, "theta": 5.37, "c": 0.46, "C": 0.008, "gamma": 301.5, "eta": 4336.0,
                           "promotion": [20.0, 30.0, 48.0, 27.0, 7.0]}, "max_steps": 60}, "step-limit", "Step"),
    ("PM-145", {"params": {"C": 80.0}, "max_steps": 5000}, "size-limit", "Step"),
]


@pytest.mark.parametrize(("model", "fields", "why", "label"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], why: str,
                                   label: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["states"] == []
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
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["stop_reason"] == why and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-143":
        assert scalars["citations"] > 0 and scalars["ultimate_impact"] > 0
        if fields.get("max_time") == 6.0:  # stopped before the observation time: nothing to report yet
            assert scalars["estimated_fitness"] is None and scalars["events_at_prediction"] is None
        else:
            assert 0 < scalars["events_at_observation"] <= scalars["events_at_prediction"] <= scalars["citations"]
            assert scalars["estimated_fitness"] > 0 and scalars["bayes_prediction_sd"] > 0
            assert scalars["predicted_events"] >= scalars["events_at_observation"]
            assert scalars["bayes_predicted_events"] >= scalars["events_at_observation"]
    if model == "PM-145":
        assert scalars["total"] >= scalars["total_from_outside"] > 0 and scalars["branching_factor"] > 0
        if why == "size-limit":
            assert scalars["steps"] < 5000 and scalars["endogenous_response"] is None  # infinite
        else:
            assert scalars["steps"] == fields.get("max_steps", 120) and scalars["endogenous_response"] >= 1.0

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
    for model in ("PM-143", "PM-145"):
        assert "no network" in errors({"model": model, "network_id": net})
    assert "predict_at" in errors({"model": "PM-143", "params": {"predict_at": 8.0}})
    assert "observe_at" in errors({"model": "PM-143", "params": {"observe_at": 0}})
    assert "prior_rate" in errors({"model": "PM-143", "params": {"prior_rate": 0}})
    assert "longevity" in errors({"model": "PM-143", "params": {"longevity": 0}})
    assert "theta" in errors({"model": "PM-145", "params": {"theta": 0}})
    assert "parameter c must" in errors({"model": "PM-145", "params": {"c": 0}})
    assert ">= 0" in errors({"model": "PM-145", "params": {"mu": -1}})
    assert "promotion" in errors({"model": "PM-145", "params": {"promotion": [1.0, -2.0]}})


def test_the_blocked_model_says_why(client: TestClient) -> None:
    assert "PM-084" in models.BLOCKED and "15.D.3" in models.BLOCKED["PM-084"]
    assert all(m.id != "PM-084" for m in models.implemented())
    detail = client.get("/api/models/PM-084").json()
    assert "substitute" in detail["blocked_reason"] and detail["state"] == "blocked" and detail["spec"] is None


def test_each_rule_kind_has_its_own_engine() -> None:
    for model, cls, kind in (("PM-143", AgeingAttachmentEngine, "ageing-attachment"),
                             ("PM-145", IntensityRecursionEngine, "intensity-recursion")):
        spec = models.get(model)
        assert spec.engine == "E5" and spec.rule.kind == kind
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, cls) and engine is RULE_ENGINES["E5", kind]


def test_forecast_fields_come_together() -> None:
    base = {"fitness": "f", "immediacy": "a", "longevity": "b", "attractiveness": "m"}
    assert not AgeingAttachmentRule(**base).observe_at
    AgeingAttachmentRule(**base, observe_at="T", predict_at="t", prior_shape="x", prior_rate="y")
    for extra in ({"observe_at": "T"}, {"observe_at": "T", "predict_at": "t"},
                  {"prior_shape": "x", "prior_rate": "y"}):
        with pytest.raises(ValueError, match="together"):
            AgeingAttachmentRule(**base, **extra)


def test_explanations_follow_the_parameters() -> None:
    item = explain("PM-143", None, {})
    told = " ".join(item.thresholds)
    assert "37.3" in told and "52.65" in told and "57.64" in told and "1.072" in told
    assert "Ultimate impact" not in told  # the text of the citation model is not repeated
    assert "observation time" in " ".join(item.steps)
    paper = " ".join(explain("PM-196", None, {}).thresholds)
    assert "499.1" in paper and "prior" not in paper
    video = " ".join(explain("PM-145", None, {}).thresholds)
    assert "1.344" in video and "1.427" in video and "grow without end" in video
    calm = " ".join(explain("PM-145", None, {"C": 0.008, "c": 0.46, "theta": 5.37}).thresholds)
    assert "Below the critical point" in calm and "1.001" in calm
    assert "120 steps" in " ".join(explain("PM-145", None, {}).steps)


def test_limits_end_runs_that_would_not_end() -> None:
    assert simulate("PM-143", None, {"fitness": 40.0}, seed=1, max_steps=2000).stop_reason == "step-limit"
    assert simulate("PM-145", None, {}, seed=1).stop_reason == "step-limit"
    assert simulate("PM-145", None, {"C": 1e6}, seed=1, max_steps=100_000).stop_reason == "size-limit"
