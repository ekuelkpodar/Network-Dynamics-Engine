"""The patch occupancy model (PM-160) and the host-parasite models (PM-309)
through the web service, their input checks, and the blocked consumer-resource
model (PM-251)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines import ENGINES, engine_for
from unde.engines.e4_ecology2 import MAX_BURDEN, MAX_HOSTS
from unde.engines.e4_ode import SYSTEMS
from unde.models import BLOCKED, get, implemented
from unde.spec import OdeRule
from unde.substrates import complete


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


_PATCHES = ["occupied", "occupied_share"]
_PARASITES = ["hosts", "parasites", "mean_burden"]

# model, request fields, series expected, a bad parameter set and the message it must give,
# a scalar that must be positive (the service starts a message with a capital letter, so the
# expected text leaves out the first letter of a parameter name that starts it)
CASES: list[tuple[str, dict[str, Any], list[str], dict[str, Any], str, str]] = [
    ("PM-160", {"params": {}, "max_time": 300.0}, _PATCHES,
     {"occupied_0": 500.0}, "must not exceed sites", "equilibrium_occupied"),
    ("PM-160", {"params": {"migration": 0.02, "extinction": 0.1, "occupied_0": 80.0}, "max_time": 60.0}, _PATCHES,
     {"sites": 0.0}, "ites must be greater than 0", "final_occupied"),
    ("PM-309", {"params": {}, "max_time": 15.0}, _PARASITES,
     {"clumping": 0.0}, "lumping must be greater than 0", "equilibrium_hosts"),
    ("PM-309", {"params": {"distribution": "poisson"}, "max_time": 15.0}, _PARASITES,
     {"hosts_0": 0.0}, "osts_0 must be greater than 0", "late_hosts_range"),
    ("PM-309", {"params": {"form": "quadratic", "distribution": "positive-binomial", "clumping": 6.0},
                "max_time": 30.0}, _PARASITES,
     {"clumping": 0.5}, "must be at least 1", "equilibrium_parasites"),
    ("PM-309", {"params": {"form": "crowding", "distribution": "negative-binomial", "clumping": 4.0,
                           "parasite_death": 0.2}, "max_time": 30.0}, _PARASITES,
     {"host_birth": -1.0}, "host_birth must be >= 0", "regulation_threshold"),
]


@pytest.mark.parametrize(("model", "fields", "series", "bad_params", "message", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch20_ecology2_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any],
                                                    series: list[str], bad_params: dict[str, Any],
                                                    message: str, scalar: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])
    bad = client.post("/api/experiments/check",
                      json={**body, "params": {**body["params"], **bad_params}}).json()
    assert not bad["ok"] and message in " ".join(bad["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert "time limit" in " ".join(told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]
    assert done["scalars"][scalar] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_reports_hosts_that_outgrow_the_parasite(client: TestClient) -> None:
    body = {"model": "PM-309", "seed": 1, "max_time": 60.0, "params": {"parasite_birth": 4.0}}
    checked = client.post("/api/experiments/check", json=body).json()
    text = " ".join(h["text"] for h in checked["hints"])
    assert checked["ok"] and "cannot regulate" in text and "tends to a constant above zero" in text
    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    _init, _frames, done = _play(client, started.json()["id"])
    assert done["stop_reason"] == "size-limit" and done["scalars"]["duration"] < 60.0
    low = client.post("/api/experiments/check", json={**body, "params": {"parasite_birth": 3.0}}).json()
    assert "falls towards zero" in " ".join(h["text"] for h in low["hints"])
    cycle = client.post("/api/experiments/check", json={**body, "params": {"distribution": "poisson"}}).json()
    assert "the Basic model" in " ".join(h["text"] for h in cycle["hints"])
    assert "cycle forever" in " ".join(h["text"] for h in cycle["hints"])
    gone = client.post("/api/experiments/check",
                       json={"model": "PM-160", "max_time": 10.0, "params": {"extinction": 0.2}}).json()
    assert gone["ok"] and "cannot persist" in " ".join(h["text"] for h in gone["hints"])


@pytest.mark.parametrize("model", ["PM-160", "PM-309"])
def test_ecology2_specs_are_complete(model: str) -> None:
    spec = get(model)
    assert spec in implemented() and model not in BLOCKED
    assert spec.engine == unde.load_registry().get(model).engine == "E4" and spec.substrates == ("none",)
    engine = engine_for(spec.engine, spec.rule)
    assert engine is ENGINES["E4"] and engine.needs_max_time  # the engine's own rule kind, 'ode'
    assert isinstance(spec.rule, OdeRule) and spec.rule.system in SYSTEMS
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    assert spec.source.read == "full" and spec.source.registry_source == unde.load_registry().get(model).source
    with pytest.raises(ValueError, match="max_time"):
        simulate(model)
    with pytest.raises(ValueError, match="not verified on"):
        simulate(model, complete(3), max_time=1.0)
    text = str(unde.explain(model))
    assert "How it works" in text and "On this network" in text and "time limit" in text


def test_listed_verification_tests_exist() -> None:
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for model in ("PM-160", "PM-309"):
        for entry in get(model).verification:
            path, name = entry.split("::")
            found = importlib.util.spec_from_file_location("listed", root / path)
            assert found is not None and (root / path).exists(), entry
            assert f"def {name}(" in (root / path).read_text(), entry


def test_consumer_resource_model_is_blocked() -> None:
    assert "PM-251" in BLOCKED and "could not be read" in BLOCKED["PM-251"]
    assert all(spec.id != "PM-251" for spec in implemented())
    with pytest.raises((KeyError, ValueError)):
        simulate("PM-251", max_time=1.0)


def test_macroparasite_inputs() -> None:
    for bad, message in (({"form": "cubic"}, "form"),
                         ({"distribution": "uniform"}, "distribution"),
                         ({"clumping": 0.0}, "clumping must be greater than 0"),
                         ({"distribution": "positive-binomial", "clumping": 0.5}, "at least 1"),
                         ({"pathogenicity": -0.1}, "pathogenicity must be >= 0"),
                         ({"hosts_0": 0.0}, "hosts_0 must be greater than 0"),
                         ({"parasites_0": -1.0}, "parasites_0 must be >= 0")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-309", max_time=1.0, **bad)
    for initial in ([100.0], [0.0, 5.0], [10.0, -1.0], [2 * MAX_HOSTS, 1.0], [1.0, 2 * MAX_BURDEN]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-309", initial=initial, max_time=1.0)
    given, default = simulate("PM-309", initial=[100.0, 200.0], max_time=5.0), simulate("PM-309", max_time=5.0)
    assert np.array_equal(given.series["hosts"], default.series["hosts"])
    # the Poisson distribution does not use the clumping parameter
    one = simulate("PM-309", distribution="poisson", clumping=0.0, max_time=5.0)
    other = simulate("PM-309", distribution="poisson", clumping=7.0, max_time=5.0)
    assert np.array_equal(one.series["parasites"], other.series["parasites"])
    # hosts that cannot grow, or a harmless parasite: no threshold is reported
    assert "regulation_threshold" not in simulate("PM-309", host_birth=0.5, max_time=5.0).scalars
    assert "regulation_threshold" not in simulate("PM-309", pathogenicity=0.0, max_time=2.0).scalars
    assert unde.analytic.macroparasite_equilibrium("linear", "poisson", 1.0, 3.0, 0.5, 6.0, 0.1, 10.0) is None
    with pytest.raises(ValueError, match="no equilibrium"):
        unde.analytic.macroparasite_damping("linear", "negative-binomial", 3.0, 1.0, 0.5, 4.0, 0.1, 10.0, 2.0)
    with pytest.raises(ValueError, match="only the linear and crowding forms"):
        unde.analytic.macroparasite_coefficients("quadratic", "poisson", 3.0, 1.0, 0.5, 0.1)
    with pytest.raises(ValueError, match="distribution must be one of"):
        unde.analytic.macroparasite_moment_factors("uniform", 2.0)
    # positive binomial with at most one parasite per host: E(i^2) = E(i^3) = m
    assert unde.analytic.macroparasite_moment_factors("positive-binomial", 1.0) == (0.0, 0.0)
    point = unde.analytic.macroparasite_equilibrium("quadratic", "positive-binomial", 3.0, 1.0, 2.5, 6.0, 0.1,
                                                    10.0, 1.0)
    assert point is not None and point[1] / point[0] == pytest.approx(0.8)
