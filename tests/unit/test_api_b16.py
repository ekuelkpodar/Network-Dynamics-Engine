"""Batch B16 models through the web service: catalogue entry, check before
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
    ("PM-376", "complete", {"n": 20}, {"params": {"bits": 10, "epistasis": 3},
                                       "max_time": 200}, "absorbed"),
    ("PM-475", "none", {}, {"params": {"actors": 30}, "max_time": 30}, ""),
    ("PM-524", "none", {}, {"params": {"load": 2}}, "absorbed"),
    ("PM-514", "none", {}, {"params": {"particles": 800, "cells": 128}, "max_time": 5}, ""),
    ("PM-344", "none", {}, {"params": {"users": 20}, "max_time": 15}, ""),
    ("PM-344", "none", {}, {"params": {"users": 20}, "variant": "popularity",
                            "max_time": 15}, ""),
    ("PM-335", "none", {}, {"variant": "adders", "max_time": 300}, ""),
    ("PM-335", "none", {}, {"max_time": 100}, ""),
]
TIME: dict[str, str] = {"PM-376": "Rounds", "PM-475": "Iterations", "PM-524": "Periods",
                        "PM-514": "Time", "PM-344": "Iterations", "PM-335": "Steps"}
KINDS: dict[str, str] = {"PM-376": "network-exploration", "PM-475": "issue-polarization",
                         "PM-524": "garbage-can", "PM-514": "run-and-tumble",
                         "PM-344": "recommender-loop", "PM-335": "technology-evolution"}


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
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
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


def test_blocked_b16_sources_are_recorded() -> None:
    from unde.models.catalogue import BLOCKED

    for model in ("PM-333", "PM-410", "PM-432", "PM-445", "PM-465", "PM-487", "PM-512"):
        assert "REGISTRY_ISSUES 41.A" in BLOCKED[model]
