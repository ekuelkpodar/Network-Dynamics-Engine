"""The rumours package of batch 20 through the web service: the two-factor
worm model (PM-100) runs; the Daley-Kendall rumour (PM-007) and the SIHR
rumour (PM-009) are blocked because their sources could not be read."""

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


_SERIES = ["susceptible", "infectious", "removed_infectious", "removed_susceptible", "infected",
           "infection_rate", "simple_epidemic"]

# request fields, a bad parameter set and the message it must give, a scalar that must be positive
CASES: list[tuple[dict[str, Any], dict[str, Any], str, str]] = [
    ({"params": {}, "max_time": 80.0}, {"infectious_0": 2e6}, "must not exceed hosts", "peak_time"),
    ({"params": {"immunisation_driver": "infectious", "hosts": 5000, "infectious_0": 10}, "max_time": 60.0},
     {"removal_rate": -0.1}, "must be >= 0", "immunised_share"),
    ({"params": {"sensitivity": 0, "removal_rate": 0, "immunisation_rate": 0}, "max_time": 40.0},
     {"hosts": 0}, "must be greater than 0", "infected_share"),
]


@pytest.mark.parametrize(("fields", "bad_params", "message", "scalar"), CASES,
                         ids=[str(i) for i in range(len(CASES))])
def test_batch20_worm_model_through_the_service(client: TestClient, fields: dict[str, Any],
                                                bad_params: dict[str, Any], message: str,
                                                scalar: str) -> None:
    detail = client.get("/api/models/PM-100")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["name"] == "Two-factor worm model"
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": "PM-100", "seed": 5, **fields}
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
    assert job["series_labels"] == _SERIES and job["time_label"] == "Time"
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


@pytest.mark.parametrize(("model", "issue"), [("PM-007", "23.A.1"), ("PM-009", "23.A.2")])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {issue}" in reason
    assert "could not be read" in reason and "Nothing was implemented" in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)


def test_worm_spec_is_complete() -> None:
    spec = get("PM-100")
    row = unde.load_registry().get("PM-100")
    assert spec in implemented() and "PM-100" not in BLOCKED
    assert spec.name == row.name and spec.engine == row.engine == "E4" and spec.substrates == ("none",)
    engine = engine_for(spec.engine, spec.rule)
    assert engine is ENGINES["E4"] and engine.needs_max_time  # the engine's own rule kind, 'ode'
    assert isinstance(spec.rule, OdeRule) and spec.rule.system in SYSTEMS
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin == "source" and p.default_reason for p in spec.params)
    assert spec.source.read == "full" and spec.source.registry_source == row.source
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-100")
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-100", complete(3), max_time=1.0)
    text = str(unde.explain("PM-100"))
    assert "How it works" in text and "On this network" in text and "time limit" in text


def test_worm_inputs_and_hints() -> None:
    for bad, message in (({"hosts": 0.0}, "hosts must be greater than 0"),
                         ({"infectious_0": -1.0}, "infectious_0 must be >= 0"),
                         ({"infectious_0": 2e6}, "must not exceed hosts"),
                         ({"sensitivity": -1.0}, "sensitivity must be >= 0"),
                         ({"immunisation_rate": -0.1}, "immunisation_rate must be >= 0"),
                         ({"immunisation_driver": "removed"}, "immunisation_driver")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-100", max_time=1.0, **bad)
    for initial in ([1.0, 2.0], [999_999.0, 2.0, 0.0, 0.0], [1_000_001.0, -1.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-100", initial=initial, max_time=1.0)
    given = simulate("PM-100", initial=[999_999.0, 1.0, 0.0, 0.0], max_time=30.0)
    default = simulate("PM-100", max_time=30.0)
    assert list(default.series) == ["susceptible", "infectious", "removed_infectious",
                                    "removed_susceptible", "infected", "infection_rate", "simple_epidemic"]
    for name in default.series:
        assert np.array_equal(given.series[name], default.series[name])
    assert default.series["infection_rate"][0] == pytest.approx(0.8 * (1 - 1e-6) ** 3)
    # a start part-way through an outbreak: the comparison curve starts from the hosts infected so far
    mid = simulate("PM-100", hosts=100.0, initial=[50.0, 20.0, 10.0, 20.0], max_time=5.0)
    assert mid.series["simple_epidemic"][0] == 30.0 and mid.series["infected"][0] == 30.0
    # nobody infectious: nothing happens
    still = simulate("PM-100", infectious_0=0.0, max_time=5.0)
    assert np.all(still.series["susceptible"] == 1e6) and still.scalars["peak_infectious"] == 0.0
    # everybody infectious and a fractional exponent: the rate is 0, not undefined
    full = simulate("PM-100", hosts=10.0, infectious_0=10.0, sensitivity=0.5, max_time=5.0)
    assert full.series["infection_rate"][0] == 0.0 and np.all(np.isfinite(full.series["infectious"]))

    def hints(**params: Any) -> str:
        spec = get("PM-100")
        return " ".join(unde.explain_rumours.hints(spec, None, spec.resolve_params(params)))

    assert "the worm spreads" in hints() and "'infectious' to obtain the figure" in hints()
    assert "no outbreak" in hints(removal_rate=0.9)
    assert "nothing happens" in hints(infectious_0=0.0)
    assert "not the equation printed" in hints(immunisation_driver="infectious")
    assert "half of them by t = 17.27" in hints(sensitivity=0.0, removal_rate=0.0, immunisation_rate=0.0)
    assert unde.explain_rumours.hints(get("PM-003"), None, {}) == []
    assert unde.explain_rumours.how(get("PM-003"), get("PM-003").rule) is None
    assert unde.explain_rumours.watch(get("PM-003"), get("PM-003").rule) is None
    with pytest.raises(ValueError, match="needs hosts"):
        unde.analytic.worm_no_removal_infected(1.0, 10.0, 0.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="removal rate"):
        unde.analytic.worm_susceptible_given_removed(1.0, 9.0, 10.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="never increase"):
        unde.analytic.worm_peak_susceptible(10.0, 10.0, 1.0, 0.1, 1.0)
