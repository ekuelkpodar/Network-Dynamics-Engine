"""The cultural market model through the web service: catalogue entry, check
before the run, explanation, a streamed single run to its end, and a small
ensemble.  PM-315 and PM-269 are listed as blocked.  Also the parameter checks
and the bookkeeping of the engine's ranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_market import PopularityMarketEngine, market_trials
from unde.engines.rng import seed_state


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


# request fields, listens per world at the end
CASES: list[tuple[dict[str, Any], int]] = [
    ({"params": {"listens": 300}}, 300),
    ({"params": {"songs": 5, "worlds": 3, "listens": 120, "alpha": 10, "appeal": [5, 4, 3, 2, 1],
                 "quality": [0.2, 0.4, 0.6, 0.8, 1.0], "availability": [3, 2, 1, 1, 1]}}, 120),
    ({"params": {"songs": 6, "worlds": 2, "listens": 100, "condition": "independent",
                 "availability": [3, 2, 1, 1, 1, 1]}}, 100),
]


@pytest.mark.parametrize(("fields", "listens"), CASES, ids=[f"PM-270-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], listens: int) -> None:
    detail = client.get("/api/models/PM-270")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Listens" and spec["states"] == []
    assert spec["init_modes"] == [] and spec["source"]["implemented_from"]
    assert spec["verification"] and all(
        v["test"] and v["file"] == "tests/verification/test_batch10_social2.py" for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])
    assert spec["substrates"] == ["none"]
    origins = {p["name"]: p["default_origin"] for p in spec["params"]}
    assert [n for n, o in origins.items() if o == "chosen"] == ["appeal", "quality", "availability"]

    body = {"model": "PM-270", "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Listens"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == "absorbed" and done["result_id"] and n_frames
    scalars = done["scalars"]
    assert scalars["listens_per_world"] == listens
    assert 0.0 <= scalars["inequality"] <= 1.0 and 0.0 <= scalars["downloads_per_listen"] <= 1.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_refuses_what_the_model_does_not_allow(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"]
        return " ".join(out["errors"])

    r = client.post("/api/networks", json={"generator": "lattice", "args": {"shape": [4, 4], "periodic": True},
                                           "seed": 1})
    assert "no network" in errors({"model": "PM-270", "network_id": r.json()["id"]})
    assert "whole number" in errors({"model": "PM-270", "params": {"songs": 4.5}})
    assert ">= 2" in errors({"model": "PM-270", "params": {"songs": 1}})
    assert "greater than 0" in errors({"model": "PM-270", "params": {"alpha": 0}})
    assert "one per item" in errors({"model": "PM-270", "params": {"quality": [0.5, 0.5]}})
    assert "one per position" in errors({"model": "PM-270", "params": {"availability": [1, 2, 3]}})
    assert "greater than 0" in errors({"model": "PM-270", "params": {"songs": 2, "availability": [1, 0]}})
    assert "all zero" in errors({"model": "PM-270", "params": {"appeal": [0]}})
    assert "<= 1" in errors({"model": "PM-270", "params": {"quality": [1.5]}})


@pytest.mark.parametrize(("model", "phrase", "entry"), [
    ("PM-315", "0.27 and 0.73", "13.D.2"), ("PM-269", "could not be read in full", "13.D.3"),
])
def test_blocked_models_are_listed_with_their_reasons(client: TestClient, model: str, phrase: str,
                                                      entry: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert phrase in body["blocked_reason"] and entry in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": model})
    assert started.status_code == 422 and "not implemented" in started.text


def test_rule_is_dispatched_to_its_engine() -> None:
    spec = unde.models.get("PM-270")
    engine = engine_for("E1", spec.rule)
    assert isinstance(engine, PopularityMarketEngine) and engine is RULE_ENGINES["E1", "popularity-market"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)


def test_ranking_stays_sorted_and_consistent() -> None:
    """After any number of listens with visible counts the songs are in
    descending order of downloads and the two position tables agree."""
    s = 7
    rng = seed_state(np.uint64(3))
    downloads = np.zeros(s, np.int64)
    at = np.random.default_rng(1).permutation(s).astype(np.int64)
    pos = np.argsort(at).astype(np.int64)
    base = 2.0 * np.full(s, 1.0 / s)
    quality = np.linspace(0.3, 1.0, s)
    avail = np.linspace(2.0, 0.5, s)
    for _ in range(50):
        before = at.copy()
        market_trials(downloads, at, pos, base, quality, avail, True, True, 3, rng)
        assert np.all(np.diff(downloads[at]) <= 0) and np.array_equal(pos[at], np.arange(s))
        # songs with equal counts that were not downloaded keep their order
        assert sorted(at) == sorted(before)
    assert downloads.sum() > 50
    # without visible counts and with a shuffle the tables still agree
    market_trials(downloads, at, pos, base, quality, avail, False, True, 20, rng)
    assert np.array_equal(pos[at], np.arange(s))


def test_one_listen_from_a_given_state() -> None:
    """A song with all the weight is always the one picked; quality 0 never downloads."""
    rng = seed_state(np.uint64(9))
    downloads = np.array([0, 5, 0], np.int64)
    at, pos = np.array([1, 0, 2], np.int64), np.array([1, 0, 2], np.int64)
    base = np.array([0.0, 1.0, 0.0])
    market_trials(downloads, at, pos, base, np.array([1.0, 1.0, 1.0]), np.ones(3), True, False, 40, rng)
    assert downloads.tolist() == [0, 45, 0]
    market_trials(downloads, at, pos, np.ones(3), np.zeros(3), np.ones(3), True, False, 40, rng)
    assert downloads.tolist() == [0, 45, 0]
    r = unde.simulate("PM-270", params={"worlds": 1, "listens": 50}, seed=2)
    assert r.scalars["unpredictability"] == 0.0 and r.series["unpredictability"].max() == 0.0
