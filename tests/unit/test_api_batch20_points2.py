"""Two models through the web service: the epidemic-type aftershock model
(PM-098) and the log Gaussian Cox process (PM-293).  Catalogue entry, check
before the run, explanation, a streamed single run to its end, and a small
ensemble.  The branching random walk (PM-085) is listed as blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from unde import explain, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e5_cox import LogGaussianCoxEngine
from unde.engines.e5_marked import MarkedHawkesEngine
from unde.models.catalogue import BLOCKED
from unde.substrates.generators import erdos_renyi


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
    ("PM-098", {"max_time": 35064.0}, "time-limit", "Time"),
    ("PM-098", {"params": {"p": 1.3, "K": 0.03, "c": 0.05, "mu": 0.02, "b": 1.2}, "max_time": 5000.0},
     "time-limit", "Time"),
    ("PM-098", {"params": {"K": 0.5, "c": 0.1, "p": 1.5, "beta": 0.5}, "max_time": 1e9, "max_steps": 3000},
     "step-limit", "Time"),
    ("PM-293", {}, "absorbed", "Position"),
    ("PM-293", {"params": {"correlation": "gaussian", "beta": 0.2, "sigma2": 1.0, "grid": 33}},
     "absorbed", "Position"),
    ("PM-293", {"params": {"mu": 30.0}}, "size-limit", "Position"),
]


@pytest.mark.parametrize(("model", "fields", "why", "label"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], why: str,
                                   label: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label
    assert info["needs_max_time"] is (model == "PM-098")
    assert spec["substrates"] == ["none"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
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
    if model == "PM-098":
        assert scalars["n_events"] == scalars["n_background"] + scalars["n_aftershocks"] > 0
        assert scalars["largest_magnitude"] >= 6.0
    elif why == "absorbed":
        assert scalars["n_points"] > 0 and scalars["columns_swept"] ** 2 == scalars["cells"]
    else:
        assert scalars["n_points"] == 0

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

    r = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 100, "mean_degree": 4},
                                           "seed": 3})
    assert r.status_code == 200, r.text
    er = r.json()["id"]
    assert "time limit" in errors({"model": "PM-098"})
    assert "no network" in errors({"model": "PM-098", "network_id": er, "max_time": 1.0})
    assert "c must be greater than 0" in errors({"model": "PM-098", "params": {"c": 0}, "max_time": 1.0})
    assert "no network" in errors({"model": "PM-293", "network_id": er})
    assert "whole number" in errors({"model": "PM-293", "params": {"grid": 40.5}})
    assert "correlation must be one of" in errors({"model": "PM-293", "params": {"correlation": "cardinal-sine"}})
    assert "negative eigenvalues" in errors({"model": "PM-293", "params": {"beta": 50.0}})


def test_each_model_runs_on_its_engine() -> None:
    for model, cls, kind in (("PM-098", MarkedHawkesEngine, "marked-hawkes"),
                             ("PM-293", LogGaussianCoxEngine, "log-gaussian-cox")):
        spec = models.get(model)
        assert spec.engine == "E5" and spec.rule.kind == kind
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, cls) and engine is RULE_ENGINES[spec.engine, kind]
        with pytest.raises(ValueError, match="static substrates"):
            simulate(model, erdos_renyi(50, 3.0, seed=1), {}, max_time=1.0, seed=1)
    assert "PM-085" in BLOCKED and "could not be read" in BLOCKED["PM-085"]
    with pytest.raises(KeyError):
        models.get("PM-085")


def test_explanations_follow_the_parameters() -> None:
    shocks = explain("PM-098", None, {})
    told = " ".join(shocks.thresholds)
    assert "3.343" in told and "grows without bound" in told
    assert "time limit" in " ".join(shocks.steps)
    calm = " ".join(explain("PM-098", None, {"p": 1.2, "K": 0.02, "c": 0.1, "beta": 0.8}).thresholds)
    assert "0.2429 aftershocks" in calm and "24.3%" in calm
    wild = " ".join(explain("PM-098", None, {"K": 0.5, "c": 0.1, "p": 1.5, "beta": 0.5}).thresholds)
    assert "multiply without bound" in wild
    heavy = " ".join(explain("PM-098", None, {"beta": 2.5}).thresholds)
    assert "infinite" in heavy

    pattern = explain("PM-293", None, {})
    told = " ".join(pattern.thresholds)
    assert "148.41" in told and "7.389" in told and "standard deviation 56" in told
    assert "no time limit is needed" in " ".join(pattern.steps)
    flat = " ".join(explain("PM-293", None, {"sigma2": 0.0, "mu": 3.0}).thresholds)
    assert "20.086" in flat
