"""The second-order traffic flow model of Aw and Rascle (PM-280) through the
web service: catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble; and that the two road models
whose sources could not be read (PM-152, PM-153) are reported as blocked."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_roadflow import MAX_CELLS, RoadRiemannEngine
from unde.models import BLOCKED

MODEL = "PM-280"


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


# request fields, the source's case, stop reason
CASES: list[tuple[dict[str, Any], int, str]] = [
    ({}, 1, "absorbed"),
    ({"params": {"rho_left": 0.6, "v_left": 0.2, "rho_right": 0.3, "v_right": 0.5, "cells": 100}}, 2, "absorbed"),
    ({"params": {"v_right": 1.2, "gamma": 2.0, "cells": 100}}, 3, "absorbed"),
    ({"params": {"rho_right": 0.0, "cells": 100}}, 4, "absorbed"),
    ({"params": {"rho_left": 0.0, "cells": 100}, "max_steps": 20}, 5, "step-limit"),
]


@pytest.mark.parametrize(("fields", "case", "why"), CASES, ids=[f"case-{c[1]}" for c in CASES])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], case: int, why: str) -> None:
    detail = client.get(f"/api/models/{MODEL}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert spec["name"] == "Aw-Rascle-Zhang traffic" and info["time_label"] == "Time"
    assert info["states"] == [] and info["init_modes"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == ["none"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] and p["default_origin"] == "chosen"
               for p in spec["params"])

    body = {"model": MODEL, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    assert any(f"Case {case}" in t for t in told.json()["thresholds"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Time" and job["frame_kind"] == "series"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == "series"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    cells = fields.get("params", {}).get("cells", 400)
    assert scalars["case"] == case and scalars["cells"] == cells
    assert abs(scalars["cars_unaccounted"]) < 1e-13
    assert scalars["largest_density"] <= scalars["density_bound"] * (1 + 1e-12)
    assert scalars["largest_velocity"] <= scalars["velocity_bound"] * (1 + 1e-12)
    if case == 1:
        assert abs(scalars["shock_speed"] + 0.2) < 1e-12 and abs(scalars["middle_density"] - 0.7) < 1e-12
        assert 0.0 < scalars["density_error"] < 0.002 and abs(scalars["time"] - 0.4 / 0.9) < 1e-12
    if why == "step-limit":
        assert scalars["density_error"] < 0.005 and scalars["time"] > 0.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 3})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_model_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    net = client.post("/api/networks", json={"generator": "random_regular", "args": {"n": 20, "k": 3}, "seed": 1})
    assert "no network" in errors({"model": MODEL, "network_id": net.json()["id"]})
    assert "even whole number" in errors({"model": MODEL, "params": {"cells": 101}})
    assert "even whole number" in errors({"model": MODEL, "params": {"cells": 10.5}})
    assert "above 0" in errors({"model": MODEL, "params": {"gamma": 0.0}})
    assert "empty on both sides" in errors({"model": MODEL, "params": {"rho_left": 0.0, "rho_right": 0.0}})
    assert errors({"model": MODEL, "params": {"v_left": -0.1}})
    assert errors({"model": MODEL, "params": {"cells": MAX_CELLS + 2}})


def test_rule_is_dispatched_to_its_engine() -> None:
    spec = unde.models.get(MODEL)
    assert unde.models.get("Aw-Rascle-Zhang traffic") is spec
    assert isinstance(engine_for("E4", spec.rule), RoadRiemannEngine)
    assert engine_for("E4", spec.rule) is RULE_ENGINES["E4", "road-riemann"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    # the earlier models of the same engine keep theirs
    assert engine_for("E4", unde.models.get("PM-279").rule) is not engine_for("E4", spec.rule)


def test_models_without_a_readable_source_are_blocked() -> None:
    for model in ("PM-152", "PM-153"):
        assert "source not accessible" in BLOCKED[model]
        with pytest.raises(KeyError, match="not implemented"):
            unde.models.get(model)


def test_explanation_names_the_case_and_the_end_of_a_run() -> None:
    told = unde.explain(MODEL)
    assert told.steps and told.watch
    assert any("Case 1" in t and "-0.2" in t and "0.7" in t for t in told.thresholds)
    assert any("Eq. 4.4" in t and "0.9" in t for t in told.thresholds)
    # a model that ends by itself says so and says that no time limit is needed
    assert any("cells / 2 steps" in s and "no time limit" in s for s in told.steps)
    fan = unde.explain(MODEL, params={"rho_right": 0.0})
    assert any("Case 4" in t and "drawback" in t for t in fan.thresholds)
    thin = unde.explain(MODEL, params={"rho_left": 0.01, "v_left": 0.9})
    assert any("nearly empty" in t for t in thin.thresholds)
    still = unde.explain(MODEL, params={"v_right": 0.5})
    assert any("same velocity" in t for t in still.thresholds)
    assert unde.explain(MODEL, params={"rho_left": 0.0, "rho_right": 0.0}).steps


def test_runs_are_deterministic_and_can_be_continued() -> None:
    a = unde.simulate(MODEL, seed=1, params={"cells": 200})
    b = unde.simulate(MODEL, seed=2, params={"cells": 200})
    assert np.array_equal(a.node["density"], b.node["density"]) and a.scalars == b.scalars
    assert a.stop_reason == "absorbed" and len(a.t) == 101
    short = unde.simulate(MODEL, params={"cells": 200}, max_steps=10)
    assert short.stop_reason == "step-limit" and len(short.t) == 11
    assert short.scalars["time"] == pytest.approx(10 * 0.8 / (200 * 0.9))
    timed = unde.simulate(MODEL, params={"cells": 200}, max_time=0.1)
    assert timed.stop_reason == "time-limit" and timed.scalars["time"] >= 0.1
    # an empty side has no velocity: the value given for it is not used
    c = unde.simulate(MODEL, params={"rho_right": 0.0, "v_right": 0.0, "cells": 100})
    d = unde.simulate(MODEL, params={"rho_right": 0.0, "v_right": 7.0, "cells": 100})
    assert np.array_equal(c.node["density"], d.node["density"])
    assert math.isnan(c.scalars["contact_speed"])
    # cells that no car has reached yet are empty and have no velocity
    early = unde.simulate(MODEL, params={"rho_right": 0.0, "cells": 100}, max_steps=10)
    assert np.isnan(early.node["velocity"][70:]).all() and not np.isnan(early.node["velocity"][:50]).any()
    ens = unde.ensemble(MODEL, n=3, seed=1, params={"cells": 100})
    assert np.all(ens.scalars["density_error"] == ens.scalars["density_error"][0])
