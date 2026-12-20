"""Batch B10 models through the web service: catalogue entry, check before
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
    ("PM-343", "none", {}, {"max_steps": 60}, ""),
    ("PM-343", "none", {}, {"variant": "regenerating", "max_steps": 60}, ""),
    ("PM-343", "none", {}, {"variant": "fixed-forest", "max_steps": 60}, ""),
    ("PM-364", "none", {}, {"max_steps": 60}, ""),
    ("PM-364", "none", {}, {"variant": "demolition", "max_steps": 60}, ""),
    ("PM-364", "none", {}, {"variant": "crush-down-only", "max_steps": 60}, ""),
    ("PM-368", "none", {}, {"max_steps": 40}, ""),
    ("PM-368", "none", {}, {"variant": "conservative", "max_steps": 40}, ""),
    ("PM-374", "none", {}, {"max_steps": 40}, ""),
    ("PM-374", "none", {}, {"variant": "synchronous", "max_steps": 40}, ""),
    ("PM-374", "none", {}, {"variant": "no_alive_masking", "max_steps": 40}, ""),
    ("PM-374", "none", {}, {"variant": "damaged", "max_steps": 40}, ""),
    ("PM-378", "none", {}, {"max_steps": 60}, ""),
    ("PM-378", "none", {}, {"variant": "held_fixed", "max_steps": 60}, ""),
    ("PM-378", "none", {}, {"variant": "logarithmic", "max_steps": 60}, ""),
    ("PM-399", "none", {}, {"max_steps": 60}, ""),
    ("PM-399", "none", {}, {"variant": "heavy_tailed", "max_steps": 60}, ""),
    ("PM-399", "none", {}, {"variant": "no_commuting", "max_steps": 60}, ""),
    ("PM-406", "none", {}, {"max_steps": 60}, ""),
    ("PM-406", "none", {}, {"variant": "fluctuations", "max_steps": 60}, ""),
    ("PM-406", "none", {}, {"variant": "piece-sharing", "max_steps": 60}, ""),
    ("PM-422", "none", {}, {"max_steps": 60}, ""),
    ("PM-422", "none", {}, {"variant": "nominal_wages", "max_steps": 60}, ""),
    ("PM-426", "none", {}, {"max_steps": 60}, ""),
    ("PM-426", "none", {}, {"variant": "unbroken", "max_steps": 60}, ""),
    ("PM-452", "none", {}, {"max_steps": 30}, ""),
    ("PM-452", "none", {}, {"variant": "basic_model", "max_steps": 30}, ""),
    ("PM-452", "none", {}, {"variant": "static_multiplier", "max_steps": 30}, ""),
    ("PM-471", "none", {}, {"max_steps": 8}, ""),
    ("PM-471", "none", {}, {"variant": "local_braking", "max_steps": 8}, ""),
    ("PM-471", "none", {}, {"variant": "constant_variance", "max_steps": 8}, ""),
    ("PM-478", "none", {}, {"max_steps": 20}, ""),
    ("PM-478", "none", {}, {"variant": "monopolistic", "max_steps": 20}, ""),
    ("PM-478", "none", {}, {"variant": "no_marketmakers", "max_steps": 20}, ""),
    ("PM-525", "none", {}, {"max_steps": 40}, ""),
    ("PM-525", "none", {}, {"variant": "black-only", "max_steps": 40}, ""),
    ("PM-525", "none", {}, {"variant": "white-only", "max_steps": 40}, ""),
    ("PM-525", "none", {}, {"variant": "cooling", "max_steps": 40}, ""),
    ("PM-525", "none", {}, {"variant": "white-only-cooling", "max_steps": 40}, ""),
    ("PM-525", "none", {}, {"variant": "quartic", "max_steps": 40}, ""),
    ("PM-552", "none", {}, {"max_steps": 10}, ""),
    ("PM-552", "none", {}, {"variant": "reference_input", "max_steps": 10}, ""),
    ("PM-552", "none", {}, {"variant": "no_program_traders", "max_steps": 10}, ""),
    ("PM-569", "none", {}, {"max_steps": 10}, ""),
    ("PM-569", "none", {}, {"variant": "reversal", "max_steps": 10}, ""),
    ("PM-569", "none", {}, {"variant": "front_loaded", "max_steps": 10}, ""),
]
# the time axis of each model's engine
TIME: dict[str, str] = {
    "PM-343": "Year",
    "PM-364": "Time (s)",
    "PM-368": "Time",
    "PM-374": "Step",
    "PM-378": "Year",
    "PM-399": "Day",
    "PM-406": "Time",
    "PM-422": "Time",
    "PM-426": "Year",
    "PM-452": "Quarters",
    "PM-471": "Seconds",
    "PM-478": "Years",
    "PM-525": "Solar luminosity",
    "PM-552": "Years",
    "PM-569": "Days",
}
# each model's rule kind
KINDS: dict[str, str] = {
    "PM-343": "budworm",
    "PM-364": "progressive-collapse",
    "PM-368": "shell-turbulence",
    "PM-374": "neural-cellular-automaton",
    "PM-378": "seismicity",
    "PM-399": "recurrent-mobility",
    "PM-406": "bittorrent",
    "PM-422": "core-periphery",
    "PM-426": "ponzi",
    "PM-452": "credit-cycles",
    "PM-471": "traffic-gkt",
    "PM-478": "otc-search",
    "PM-525": "daisyworld",
    "PM-552": "hedging-feedback",
    "PM-569": "latent-book",
}


@pytest.mark.parametrize(
    ("model", "gen", "args", "fields", "why"),
    CASES,
    ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)],
)
def test_model_through_the_service(
    client: TestClient, model: str, gen: str, args: dict[str, Any], fields: dict[str, Any], why: str
) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == TIME[model]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert ("none" if gen == "none" else "static") in spec["substrates"]
    assert spec["verification"] and all(
        v["file"].startswith("tests/verification/") for v in spec["verification"]
    )
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    if gen != "none":
        body["network_id"] = _network(client, gen, args)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    told = client.post(
        "/api/explain",
        json={k: v for k, v in body.items() if k in ("model", "network_id", "params", "variant")},
    )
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
