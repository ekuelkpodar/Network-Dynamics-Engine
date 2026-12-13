"""The Lorenz-96 model (PM-275) and Stommel's two-box model (PM-292) through the
web service: catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble.  PM-037 is listed as blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import explain, models, simulate
from unde.api.app import create_app
from unde.engines import ENGINES, engine_for
from unde.engines.e4_boxes import MAX_SITES
from unde.models.catalogue import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


# model, request fields
CASES: list[tuple[str, dict[str, Any]]] = [
    ("PM-275", {"max_time": 5.0}),
    ("PM-275", {"params": {"sites": 12, "forcing": 3.0, "start": "steady-perturbed", "twin_offset": 0},
                "max_time": 10.0}),
    ("PM-275", {"params": {"forcing": 10.0, "twin_offset": 0.001}, "max_time": 4.0}),
    ("PM-292", {"max_time": 30.0}),
    ("PM-292", {"params": {"start": "random"}, "max_time": 40.0}),
    ("PM-292", {"params": {"transfer_ratio": 1.0, "salinity_start": 0.9, "temperature_start": 0.2},
                "max_time": 20.0}),
]


@pytest.mark.parametrize(("model", "fields"), CASES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(CASES)])
def test_boxes_package_model_through_the_service(client: TestClient, model: str,
                                                 fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"] is True
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["substrates"] == ["none"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert any("time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Time"
    n_frames = 0
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
            n_frames += 1
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-275":
        forcing = fields.get("params", {}).get("forcing", 8.0)
        # (the source's bound F/2 on the spread is for long-term averages, not for a short run)
        assert 0.0 < scalars["late_mean"] < forcing and scalars["late_sd"] >= 0.0
        twin = fields.get("params", {}).get("twin_offset", 0.0001)
        assert (scalars["final_twin_error"] > 0) is (twin != 0)
    else:
        assert scalars["salinity_dominated"] == int(scalars["final_flow"] > 0)
        assert 0.0 < scalars["final_salinity"] < 1.0 and 0.0 < scalars["final_temperature"] < 1.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"]).lower()

    # the differential equations have no end of their own
    for model in ("PM-275", "PM-292"):
        assert "time limit" in errors({"model": model})
    net = client.post("/api/networks", json={"generator": "ring", "args": {"n": 40}, "seed": 3}).json()["id"]
    for model in ("PM-275", "PM-292"):
        assert "no network" in errors({"model": model, "network_id": net, "max_time": 5.0})
    assert "sites" in errors({"model": "PM-275", "max_time": 5.0, "params": {"sites": 3}})
    assert "sites" in errors({"model": "PM-275", "max_time": 5.0, "params": {"sites": 40.5}})
    assert "sites" in errors({"model": "PM-275", "max_time": 5.0, "params": {"sites": MAX_SITES + 1}})
    assert "start" in errors({"model": "PM-275", "max_time": 5.0, "params": {"start": "calm"}})
    assert "resistance" in errors({"model": "PM-292", "max_time": 5.0, "params": {"resistance": 0}})
    assert "transfer_ratio" in errors({"model": "PM-292", "max_time": 5.0, "params": {"transfer_ratio": 0}})
    assert ">= 0" in errors({"model": "PM-292", "max_time": 5.0, "params": {"density_ratio": -1}})


def test_specs_are_complete_and_dispatched() -> None:
    for model, system in (("PM-275", "lorenz96"), ("PM-292", "stommel")):
        spec = models.get(model)
        assert spec.engine == "E4" and spec.rule.kind == "ode" and spec.rule.system == system
        assert engine_for(spec.engine, spec.rule) is ENGINES["E4"]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason
    assert "PM-037" in BLOCKED and "PM-037" not in {s.id for s in models.catalogue.SPECS}
    assert "could not be" in BLOCKED["PM-037"]


def test_runs_are_reproducible_and_starts_are_checked() -> None:
    one = simulate("PM-275", None, {}, seed=7, max_time=3.0)
    two = simulate("PM-275", None, {}, seed=7, max_time=3.0)
    other = simulate("PM-275", None, {}, seed=8, max_time=3.0)
    assert all((one.series[k] == two.series[k]).all() for k in one.series)
    assert (one.series["mean"] != other.series["mean"]).any()
    assert set(one.events) == {"x", "twin_x"} and one.events["x"].shape == (40,)
    assert set(simulate("PM-275", None, {"twin_offset": 0}, max_time=1.0).events) == {"x"}
    # the start of Fig. 1 is the same in every realisation
    calm = [simulate("PM-275", None, {"start": "steady-perturbed"}, seed=s, max_time=1.0) for s in (1, 2)]
    assert (calm[0].series["sd"] == calm[1].series["sd"]).all()
    assert calm[0].series["mean"][0] == pytest.approx(8.0 + 0.008 / 40)
    with pytest.raises(ValueError, match="one number per site"):
        simulate("PM-275", None, {}, initial=np.zeros(39), max_time=1.0)
    with pytest.raises(ValueError, match="two numbers"):
        simulate("PM-292", None, {}, initial=np.zeros(3), max_time=1.0)
    # the two-box model: the given start is used, a random start differs between realisations
    fixed = [simulate("PM-292", None, {"salinity_start": 0.3}, seed=s, max_time=1.0) for s in (1, 2)]
    assert fixed[0].series["salinity"][0] == 0.3 and fixed[0].series["temperature"][0] == 0.0
    assert (fixed[0].series["flow"] == fixed[1].series["flow"]).all()
    drawn = [simulate("PM-292", None, {"start": "random"}, seed=s, max_time=1.0) for s in (1, 2)]
    assert drawn[0].series["salinity"][0] != drawn[1].series["salinity"][0]
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-292", None, {})


def test_explanations_follow_the_parameters() -> None:
    chaotic = " ".join(explain("PM-275", None, {}).thresholds)
    assert "0.894" in chaotic and "2.3" in chaotic and "chaotic" in chaotic
    regular = " ".join(explain("PM-275", None, {"forcing": 3.0}).thresholds)
    assert "8 crests" in regular and "westward" in regular
    calm = " ".join(explain("PM-275", None, {"forcing": 0.5}).thresholds)
    assert "die out" in calm
    assert "40 sites" in " ".join(explain("PM-275", None, {"sites": 36}).thresholds)
    three = " ".join(explain("PM-292", None, {}).thresholds)
    assert "3 steady states" in three and "saddle" in three and "0.334" in three
    one = " ".join(explain("PM-292", None, {"transfer_ratio": 1.0}).thresholds)
    assert "1 steady state:" in one and "1.79" in one and "not below 1" in one
