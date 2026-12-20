"""Batch B09 models through the web service: catalogue entry, check before
the run, explanation, a streamed single run to its end, and a small
ensemble."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str, args: dict[str, Any]) -> str:
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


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


# model, network generator and args, request fields, stop reason
CASES: list[tuple[str, str, dict[str, Any], dict[str, Any], str]] = [
    ("PM-327", "none", {}, {"max_steps": 400}, ""),
    ("PM-327", "none", {}, {"variant": "linear", "max_steps": 400}, ""),
    ("PM-327", "none", {}, {"variant": "most-minus-next", "max_steps": 400}, ""),
    ("PM-328", "none", {}, {"max_steps": 300}, "step-limit"),
    ("PM-328", "none", {}, {"variant": "correlated-input", "max_steps": 300}, "step-limit"),
    ("PM-328", "none", {}, {"variant": "spread-rates", "max_steps": 300}, "step-limit"),
    ("PM-328", "none", {}, {"variant": "frozen-synapses", "max_steps": 300}, "step-limit"),
    ("PM-330", "none", {}, {"max_steps": 200}, "step-limit"),
    ("PM-330", "none", {}, {"variant": "well-mixed", "max_steps": 200}, "step-limit"),
    ("PM-330", "none", {}, {"variant": "growing-colony", "max_steps": 200}, "step-limit"),
    ("PM-346", "none", {}, {"max_steps": 300}, "step-limit"),
    ("PM-346", "none", {}, {"variant": "frequency-map", "max_steps": 300}, "step-limit"),
    ("PM-346", "none", {}, {"variant": "constant-gain", "max_steps": 300}, "step-limit"),
    ("PM-346", "none", {}, {"variant": "winner-only", "max_steps": 300}, "step-limit"),
    ("PM-346", "none", {}, {"variant": "longer-range", "max_steps": 300}, "step-limit"),
    ("PM-433", "none", {}, {"max_steps": 400, "params": {"neurons": 60}}, "step-limit"),
    ("PM-433", "none", {}, {"variant": "static-synapses", "max_steps": 400,
                            "params": {"neurons": 60, "alpha": 0.9}}, "step-limit"),
    ("PM-434", "none", {}, {"max_steps": 20}, "step-limit"),
    ("PM-434", "none", {}, {"variant": "no-feedback", "max_steps": 20}, "step-limit"),
    ("PM-434", "none", {}, {"variant": "lateral-weights", "max_steps": 20}, "step-limit"),
    ("PM-459", "none", {}, {"max_steps": 60}, "step-limit"),
    ("PM-459", "none", {}, {"variant": "fz-clone", "max_steps": 60}, "step-limit"),
    ("PM-459", "none", {}, {"variant": "vang-clone", "max_steps": 60}, "step-limit"),
    ("PM-459", "none", {}, {"variant": "dsh-clone", "max_steps": 60}, "step-limit"),
    ("PM-459", "none", {}, {"variant": "pk-clone", "max_steps": 60}, "step-limit"),
    ("PM-459", "none", {}, {"variant": "overexpress-pk", "max_steps": 60}, "step-limit"),
    ("PM-484", "none", {}, {"max_steps": 150}, "step-limit"),
    ("PM-484", "none", {}, {"variant": "two-clones", "max_steps": 150}, "step-limit"),
    ("PM-545", "none", {}, {"max_steps": 200}, ""),
    ("PM-545", "none", {}, {"variant": "undriven", "max_steps": 200,
                            "params": {"star_on": 0.1, "back": 1.0}}, ""),
    ("PM-545", "none", {}, {"variant": "no-rejection", "max_steps": 200}, ""),
    ("PM-546", "none", {}, {"max_steps": 100}, "step-limit"),
    ("PM-546", "none", {}, {"variant": "square-sheet", "max_steps": 100,
                            "params": {"cells": 12}}, "step-limit"),
    ("PM-546", "none", {}, {"variant": "no-carrier", "max_steps": 100}, "step-limit"),
]
# the time axis of each model's engine
TIME: dict[str, str] = {"PM-327": "Time (dt/tau steps)", "PM-328": "Time (s)", "PM-330": "Time",
                        "PM-346": "Training step", "PM-433": "Drive interval",
                        "PM-434": "Training input", "PM-459": "Time", "PM-484": "Day",
                        "PM-545": "Time", "PM-546": "Time"}
# each model's rule kind
KINDS: dict[str, str] = {"PM-327": "leaky-accumulator", "PM-328": "stdp",
                         "PM-330": "quorum-sensing", "PM-346": "self-organizing-map",
                         "PM-433": "dynamical-synapses", "PM-434": "predictive-coding",
                         "PM-459": "planar-polarity", "PM-484": "idiotypic-network",
                         "PM-545": "kinetic-proofreading", "PM-546": "auxin-transport"}


@pytest.mark.parametrize(("model", "gen", "args", "fields", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, gen: str, args: dict[str, Any],
                                   fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == TIME[model]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == (["none"] if gen == "none" else ["static"])
    assert spec["verification"] and all(v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if gen != "none":
        body["network_id"] = _network(client, gen, args)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and n_frames > 0
    assert done["stop_reason"] and done["scalars"] and done["result_id"]
    if why:
        assert done["stop_reason"] == why

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_rules_are_dispatched_to_their_engines() -> None:
    for model, kind in KINDS.items():
        spec = unde.models.get(model)
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[spec.engine, kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
