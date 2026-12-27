"""Batch B11 models through the web service: catalogue entry, check before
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
    ("PM-577", "none", {}, {"max_steps": 20}, ""),
    ("PM-577", "none", {}, {"variant": "exponential_benefits", "max_steps": 20}, ""),
    ("PM-577", "none", {}, {"variant": "uniform_density", "max_steps": 20}, ""),
    ("PM-547", "none", {}, {"max_steps": 10}, ""),
    ("PM-547", "none", {}, {"variant": "randomised", "max_steps": 10}, ""),
    ("PM-509", "none", {}, {"max_steps": 40}, ""),
    ("PM-509", "none", {}, {"variant": "grid_puzzle", "max_steps": 40}, ""),
    ("PM-509", "none", {}, {"variant": "star_puzzle", "max_steps": 40}, ""),
    ("PM-509", "none", {}, {"variant": "power_law_people", "max_steps": 40}, ""),
    ("PM-549", "none", {}, {"max_steps": 10}, ""),
    ("PM-549", "none", {}, {"variant": "poisson_degrees", "max_steps": 10}, ""),
    ("PM-393", "none", {}, {"max_steps": 10}, ""),
    ("PM-548", "none", {}, {"max_steps": 10}, ""),
    ("PM-394", "none", {}, {"max_steps": 3}, ""),
    ("PM-394", "none", {}, {"variant": "small_world", "max_steps": 3}, ""),
    ("PM-394", "none", {}, {"variant": "scale_free", "max_steps": 3}, ""),
    ("PM-435", "none", {}, {"max_steps": 5}, ""),
    ("PM-375", "none", {}, {"max_steps": 20}, ""),
    ("PM-375", "none", {}, {"variant": "square_lattice", "max_steps": 20}, ""),
    ("PM-375", "none", {}, {"variant": "dimers", "max_steps": 20}, ""),
    ("PM-375", "none", {}, {"variant": "square_dimers", "max_steps": 20}, ""),
    ("PM-540", "none", {}, {"max_steps": 5}, ""),
    ("PM-540", "none", {}, {"variant": "star", "max_steps": 5}, ""),
    ("PM-561", "none", {}, {"max_steps": 40}, ""),
    ("PM-561", "none", {}, {"variant": "single_start", "max_steps": 40}, ""),
    ("PM-342", "none", {}, {"max_steps": 40}, ""),
    ("PM-342", "none", {}, {"variant": "chain", "max_steps": 40}, ""),
    ("PM-342", "none", {}, {"variant": "mainshock", "max_steps": 40}, ""),
    ("PM-351", "none", {}, {"max_steps": 40}, ""),
    ("PM-351", "none", {}, {"variant": "uniform_redistribution", "max_steps": 40}, ""),
    ("PM-568", "none", {}, {"max_steps": 5}, ""),
    ("PM-568", "none", {}, {"variant": "healing_held_throughout", "max_steps": 5}, ""),
]
# the time axis of each model's engine
TIME: dict[str, str] = {
    "PM-577": "Origins done",
    "PM-547": "Share of links kept",
    "PM-509": "Step",
    "PM-549": "Fraction of nodes with a PMU",
    "PM-393": "Fraction of edges removed",
    "PM-548": "Mean degree",
    "PM-394": "Failures",
    "PM-435": "Largest Schmidt coefficient",
    "PM-375": "Time",
    "PM-540": "Voters",
    "PM-561": "Time",
    "PM-342": "Years",
    "PM-351": "Time",
    "PM-568": "Time",
}
# each model's rule kind
KINDS: dict[str, str] = {
    "PM-577": "radiation",
    "PM-547": "clique-percolation",
    "PM-509": "jigsaw",
    "PM-549": "observability",
    "PM-393": "shortest-path-percolation",
    "PM-548": "color-avoiding",
    "PM-394": "self-healing",
    "PM-435": "entanglement-percolation",
    "PM-375": "random-sequential-adsorption",
    "PM-540": "liquid-democracy",
    "PM-561": "distributed-mst",
    "PM-342": "coulomb-stress",
    "PM-351": "elastoplastic",
    "PM-568": "colliding-cascades",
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
