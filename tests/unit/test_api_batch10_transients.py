"""The fire-diffuse-fire model (PM-241) through the web service, its input
checks, and the two models of the package that are blocked (PM-205, PM-190)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented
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


_SERIES = ["sites_fired", "sites_open", "front_position", "concentration_ahead"]
_MATURE_EGG = {"spacing": 3.0, "diffusion": 50.0, "open_time": 9.0, "release": 1.35e-14,
               "threshold": 0.4, "basal": 0.3, "sites": 30, "initial_sites": 8, "scan_step": 0.02}

# model, request fields, series expected
CASES: list[tuple[str, dict[str, Any], list[str]]] = [
    ("PM-241", {"params": {}, "max_time": 8.0}, _SERIES),
    ("PM-241", {"params": _MATURE_EGG, "max_time": 60.0}, _SERIES),
    ("PM-241", {"params": {"release": 3.0e-14, "open_time": 0.0, "start": "steady-wave",
                           "initial_sites": 20, "sites": 30}, "max_time": 3.0}, _SERIES),
]


@pytest.mark.parametrize(("model", "fields", "series"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch10_transients_model_through_the_service(client: TestClient, model: str,
                                                      fields: dict[str, Any], series: list[str]) -> None:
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
                      json={**body, "params": {**body["params"], "threshold": 0.01}}).json()
    assert not bad["ok"] and "threshold must be above" in " ".join(bad["errors"]).lower()

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]
    assert done["scalars"]["wave_speed"] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_fire_diffuse_fire_spec_is_complete() -> None:
    spec = get("PM-241")
    assert spec.engine == "E4" and spec.substrates == ("none",)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-241")
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-241", complete(3), max_time=1.0)
    a, b = simulate("PM-241", max_time=3.0, seed=1), simulate("PM-241", max_time=3.0, seed=2)
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])  # no randomness
    text = str(unde.explain("PM-241"))
    assert "How it works" in text and "On this network" in text


def test_fire_diffuse_fire_inputs() -> None:
    for bad, message in (({"sites": 1}, "sites must be >= 2"),
                         ({"sites": 2001}, "sites must be <= 2000"),
                         ({"sites": 7.5}, "sites must be a whole number"),
                         ({"initial_sites": 0}, "initial_sites must be >= 1"),
                         ({"initial_sites": 2.5}, "initial_sites must be a whole number"),
                         ({"initial_sites": 41}, "initial_sites must be a whole number"),
                         ({"spacing": 0.0}, "spacing and diffusion must be positive"),
                         ({"open_time": -1.0}, "open_time must be >= 0"),
                         ({"threshold": 0.05}, "threshold must be above"),
                         ({"scan_step": 0.0}, "scan_step must be positive"),
                         ({"start": "steady-wave", "release": 1.0e-14}, "'steady-wave' is not possible"),
                         ({"start": "steady-wave", "release": 1.9e-14, "open_time": 0.0},
                          "would reach the threshold earlier")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-241", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="started by the parameter initial_sites"):
        simulate("PM-241", initial=[0.0] * 40, max_time=1.0)

    run = simulate("PM-241", max_time=8.0)
    assert run.series["sites_fired"][0] == 5.0 and run.series["sites_open"][0] == 5.0
    assert run.series["concentration_ahead"][0] == 0.05  # the basal level, before anything has spread
    assert run.scalars["propagated"] == 1.0 and run.scalars["final_front_position"] == pytest.approx(39 * 3.9)
    fired = run.events["firing_time"]
    assert fired.shape == (40,) and np.all(fired[:5] == 0.0) and np.all(np.diff(fired[4:]) > 0)
    assert np.array_equal(run.events["position"], 3.9 * np.arange(40))
    # the scan step does not matter: the crossing is located inside it
    for step in (0.0005, 0.02):
        other = simulate("PM-241", max_time=8.0, scan_step=step)
        assert np.allclose(other.events["firing_time"], fired, rtol=0, atol=1e-9)
    # a block of two sites does not start the default wave, three do
    assert simulate("PM-241", max_time=8.0, initial_sites=2).scalars["final_sites_fired"] == 2.0
    assert simulate("PM-241", max_time=8.0, initial_sites=3).scalars["propagated"] == 1.0
    # a run cut short: sites that have not fired have no firing time
    short = simulate("PM-241", max_time=2.0)
    assert 5 < short.scalars["final_sites_fired"] < 40
    assert np.count_nonzero(np.isnan(short.events["firing_time"])) == 40 - short.scalars["final_sites_fired"]
    # started as a steady wave, the wave keeps its pace from the first site on
    paced = simulate("PM-241", max_time=3.0, release=3.0e-14, open_time=0.0, start="steady-wave",
                     initial_sites=20, sites=30)
    gaps = np.diff(paced.events["firing_time"])
    # 20 sites stand for the infinitely many of a steady wave: what is missing is of order 1e-6
    assert np.allclose(gaps, gaps[0], rtol=1e-5) and paced.events["firing_time"][19] == 0.0


def test_fire_diffuse_fire_explanations() -> None:
    said = " ".join(unde.explain("PM-241").thresholds)
    assert "Γ = 2.95 and β = 0.0822" in said and "saltatory" in said and "19.3 µm/s" in said
    assert "the wave starts" in said
    assert "no wave can travel" in " ".join(unde.explain("PM-241", release=1.0e-14).thresholds)
    assert "cannot bring the next site" in " ".join(unde.explain("PM-241", release=2.2e-14).thresholds)
    assert "use more initial sites" in " ".join(unde.explain("PM-241", initial_sites=2).thresholds)
    egg = " ".join(unde.explain("PM-241", spacing=3.0, diffusion=50.0, open_time=9.0, release=1.35e-14,
                                threshold=0.4, basal=0.3).thresholds)
    assert "continuous" in egg and "5.21 µm/s" in egg and "Luther" in egg
    assert "no steady wave" in " ".join(unde.explain("PM-241", release=1.5e-14, open_time=0.0).thresholds)


def test_fire_diffuse_fire_closed_forms() -> None:
    assert unde.analytic.fdf_release_ratio(3.5e-14, 3.9, 0.25, 0.05) == pytest.approx(2.9502, abs=5e-5)
    assert unde.analytic.fdf_time_ratio(25.0, 0.05, 3.9) == pytest.approx(0.08218, abs=5e-6)
    # the condition at the speed found is the release ratio asked for
    for gamma, beta in ((2.5, 0.0), (3.05, 0.08), (5.0, 50.0)):
        eta = unde.analytic.fdf_wave_speed(gamma, beta)
        assert unde.analytic.fdf_wave_condition(eta, beta) == pytest.approx(gamma, rel=1e-10)
    # a slow steady solution is no wave: the next site would fire earlier
    with pytest.raises(ValueError, match="earlier"):
        unde.analytic.fdf_wave_speed(1.5, 0.0)
    with pytest.raises(ValueError, match="above 1"):
        unde.analytic.fdf_wave_speed(1.0, 0.0)
    with pytest.raises(ValueError, match="close to 1"):
        unde.analytic.fdf_wave_speed(1.001, 0.0)
    with pytest.raises(ValueError):
        unde.analytic.fdf_wave_condition(0.0, 0.0)
    with pytest.raises(ValueError):
        unde.analytic.fdf_luther_speed(5.0, 50.0, 0.0)
    with pytest.raises(ValueError):
        unde.analytic.fdf_release_ratio(1e-14, 3.0, 0.1, 0.2)
    with pytest.raises(ValueError):
        unde.analytic.fdf_time_ratio(25.0, 0.05, 0.0)


@pytest.mark.parametrize("model", ["PM-205", "PM-190"])
def test_blocked_models_of_the_package(client: TestClient, model: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    assert "REGISTRY_ISSUES 13.B" in BLOCKED[model] and "Nothing was implemented" in BLOCKED[model]
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
