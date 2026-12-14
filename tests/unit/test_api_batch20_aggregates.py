"""The Yule–Simon process (PM-259) through the web service: catalogue entry,
check before the run, explanation, a streamed single run to its end and a
small ensemble; what its engine refuses; how its series is thinned; and the
two models of the same package that are blocked (PM-244, PM-285)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines import e6_proportional as grown
from unde.run.config import InitSpec, StopSpec
from unde.substrates import NoGraph

SERIES = ["classes", "classes of size 1", "classes of size 2", "classes of size 3", "largest class"]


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


# request fields, units at the end, stop reason
CASES: list[tuple[dict[str, Any], int, str]] = [
    ({}, 100_001, "step-limit"),
    ({"params": {"alpha": 0.5}, "max_steps": 3000}, 3001, "step-limit"),
    ({"params": {"alpha": 0.9}, "max_time": 2500.0}, 2500, "time-limit"),
]


@pytest.mark.parametrize(("fields", "units", "why"), CASES, ids=[str(i) for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], units: int, why: str) -> None:
    detail = client.get("/api/models/PM-259")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Yule–Simon process" and spec["engine"] == "E6"
    info = spec["rule"]
    assert info["time_label"] == "Units" and info["states"] == [] and not info["needs_max_time"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == ["none"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": "PM-259", "seed": 5, "network_id": None, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert any("No time limit is needed" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == SERIES and job["time_label"] == "Units"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["result_id"] and done["stop_reason"] == why and n_frames >= 3
    scalars = done["scalars"]
    alpha = fields.get("params", {}).get("alpha", 0.1)
    assert scalars["units"] == units and 1 <= scalars["classes"] <= units
    assert abs(scalars["classes_per_unit"] - alpha) < 0.05
    assert abs(scalars["share_size_1"] - 1 / (2 - alpha)) < 0.05
    assert scalars["largest_class"] >= 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4,
                                          "max_steps": min(2000, fields.get("max_steps", 2000))})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_model_refuses(client: TestClient) -> None:
    for alpha in (0.0, 1.0, -0.2, 1.5):
        out = client.post("/api/experiments/check", json={"model": "PM-259", "network_id": None,
                                                          "params": {"alpha": alpha}}).json()
        assert not out["ok"], alpha
    with pytest.raises(ValueError, match="above 0 and below 1"):
        unde.simulate("PM-259", alpha=1.0)
    with pytest.raises(ValueError, match="not verified on static"):
        unde.simulate("PM-259", unde.graphs.ring(10))


def test_spec_is_complete_and_dispatched_and_the_other_two_models_are_blocked() -> None:
    spec = unde.models.get("PM-259")
    assert spec.engine == "E6" and spec.substrates == ("none",)
    assert isinstance(engine_for("E6", spec.rule), grown.ProportionalGrowthEngine)
    assert engine_for("E6", spec.rule) is RULE_ENGINES["E6", "proportional-growth"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert spec.source.read == "full" and not spec.source.substitute
    assert all(p.default_origin == "chosen" and p.default_reason for p in spec.params)
    told = unde.explain("PM-259", alpha=0.5)
    assert any("ρ = 1/(1 - α) = 2" in t and "0.667" in t for t in told.thresholds)
    assert any("proportion to size" in s for s in told.steps)
    for blocked, word in (("PM-244", "Witten"), ("PM-285", "Toussaint")):
        assert word in unde.models.BLOCKED[blocked] and "could not be read" in unde.models.BLOCKED[blocked]
        with pytest.raises(KeyError, match="not implemented"):
            unde.models.get(blocked)


def test_runs_repeat_with_the_seed_and_a_shorter_run_is_the_start_of_a_longer_one() -> None:
    a, b, c = (unde.simulate("PM-259", seed=s, max_steps=3000) for s in (4, 4, 5))
    assert a.scalars == b.scalars and all(np.array_equal(a.series[k], b.series[k]) for k in a.series)
    assert not np.array_equal(a.node["class_size"], c.node["class_size"])
    short = unde.simulate("PM-259", seed=4, max_steps=1000)
    assert np.array_equal(short.t, a.t[:1001]) and np.array_equal(short.t, np.arange(1, 1002))
    assert all(np.array_equal(short.series[k], a.series[k][:1001]) for k in a.series)
    assert a.series["classes"][0] == a.series["classes of size 1"][0] == a.series["largest class"][0] == 1
    assert np.all(np.diff(a.series["classes"]) >= 0) and np.all(np.diff(a.series["largest class"]) >= 0)
    many = unde.ensemble("PM-259", n=3, seed=1, max_steps=500)
    one = unde.simulate("PM-259", seed=1, realisation=2, max_steps=500)
    assert many.scalars["classes"][2] == one.scalars["classes"]
    assert many.scalars["largest_class"][2] == one.scalars["largest_class"]
    limited = unde.simulate("PM-259", seed=1, max_time=200.0)
    assert limited.stop_reason == "time-limit" and limited.scalars["units"] == 200


def test_long_series_is_thinned_and_keeps_the_first_and_the_latest_point(
        monkeypatch: pytest.MonkeyPatch) -> None:
    full = unde.simulate("PM-259", seed=3, max_steps=1000)
    monkeypatch.setattr(grown, "KEEP_ROWS", 16)
    thin = unde.simulate("PM-259", seed=3, max_steps=1000)
    assert thin.scalars == full.scalars and np.array_equal(thin.node["class_size"], full.node["class_size"])
    assert 16 <= thin.t.size <= 33 and thin.t[0] == 1 and thin.t[-1] == 1001
    assert np.all(np.diff(thin.t) > 0)
    steps = (thin.t - 1).astype(int)
    assert len(set(np.diff(steps[:-1]))) == 1  # evenly spaced, except possibly the latest point
    for name in full.series:  # every point kept is the point of the full series at that step
        assert np.array_equal(thin.series[name], full.series[name][steps])


def test_a_run_ends_at_the_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grown, "MAX_UNITS", 500)
    spec = unde.models.get("PM-259")
    engine = engine_for("E6", spec.rule)
    state = engine.initialise(engine.compile(spec, NoGraph(), {"alpha": 0.2}), InitSpec(), 1)
    assert engine.advance(state, StopSpec(max_steps=10_000)) == "size-limit"
    assert engine.scalars(state)["units"] == 500 and engine.finished(state)
