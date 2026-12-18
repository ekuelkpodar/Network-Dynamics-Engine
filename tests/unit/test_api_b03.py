"""Batch B03 models through the web service: catalogue entry, check before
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
    ("PM-371", "none", {}, {"max_steps": 200}, "step-limit"),
    ("PM-371", "none", {}, {"variant": "four-state", "max_steps": 200}, "step-limit"),
    ("PM-372", "erdos_renyi", {"n": 40, "mean_degree": 4}, {"params": {"cap": 100}}, "absorbed"),
    ("PM-372", "erdos_renyi", {"n": 40, "mean_degree": 4}, {"variant": "bag", "params": {"cap": 100}}, "absorbed"),
    ("PM-391", "barabasi_albert", {"n": 200, "m": 2}, {}, "absorbed"),
    ("PM-391", "barabasi_albert", {"n": 200, "m": 2}, {"variant": "random"}, "absorbed"),
    ("PM-405", "none", {}, {}, "absorbed"),
    ("PM-405", "none", {}, {"variant": "colleges-propose", "params": {"n": 30, "m": 5, "q": 4}}, "absorbed"),
    ("PM-427", "erdos_renyi", {"n": 60, "mean_degree": 6}, {"max_steps": 30}, "step-limit"),
    ("PM-427", "erdos_renyi", {"n": 60, "mean_degree": 6}, {"variant": "omniscient-multicast", "max_steps": 30},
     "step-limit"),
    ("PM-429", "none", {}, {}, "absorbed"),
    ("PM-429", "none", {}, {"params": {"z": 5}, "max_steps": 20}, "step-limit"),
    ("PM-456", "none", {}, {"max_steps": 10}, "step-limit"),
    ("PM-456", "none", {}, {"variant": "location", "max_steps": 10}, "step-limit"),
    ("PM-492", "none", {}, {"params": {"N": 300}, "max_steps": 10}, "step-limit"),
    ("PM-492", "none", {}, {"variant": "growing", "params": {"N": 300}, "max_steps": 10}, "step-limit"),
    ("PM-493", "barabasi_albert", {"n": 40, "m": 3}, {"max_steps": 30}, "step-limit"),
    ("PM-493", "barabasi_albert", {"n": 40, "m": 3}, {"variant": "lcp", "max_steps": 30}, "step-limit"),
    ("PM-496", "erdos_renyi", {"n": 30, "mean_degree": 6}, {}, "absorbed"),
    ("PM-496", "erdos_renyi", {"n": 30, "mean_degree": 6}, {"variant": "two-dimensional"}, "absorbed"),
    ("PM-527", "barabasi_albert", {"n": 30, "m": 2}, {}, "absorbed"),
    ("PM-527", "barabasi_albert", {"n": 30, "m": 2}, {"variant": "random-ids", "params": {"fail": 100}}, "absorbed"),
    ("PM-528", "none", {}, {}, "absorbed"),
    ("PM-528", "none", {}, {"variant": "lelann", "params": {"n": 30, "m": 30}}, "absorbed"),
    ("PM-530", "barabasi_albert", {"n": 20, "m": 2}, {"max_steps": 30}, "step-limit"),
    ("PM-530", "barabasi_albert", {"n": 6, "m": 2}, {"variant": "mutual-exclusion"}, "absorbed"),
    ("PM-530", "barabasi_albert", {"n": 20, "m": 2}, {"variant": "logical", "max_steps": 10}, "step-limit"),
    ("PM-529", "barabasi_albert", {"n": 12, "m": 2}, {"params": {"sends": 3}, "max_steps": 2000}, "absorbed"),
    ("PM-529", "barabasi_albert", {"n": 12, "m": 2}, {"variant": "non-fifo", "max_steps": 30}, "step-limit"),
    ("PM-531", "erdos_renyi", {"n": 80, "mean_degree": 5}, {}, "absorbed"),
    ("PM-531", "erdos_renyi", {"n": 40, "mean_degree": 5}, {"variant": "D"}, "absorbed"),
    ("PM-555", "barabasi_albert", {"n": 60, "m": 2}, {}, "absorbed"),
    ("PM-555", "barabasi_albert", {"n": 60, "m": 2}, {"variant": "partial-random-start"}, "absorbed"),
    ("PM-557", "none", {}, {}, "absorbed"),
    ("PM-557", "none", {}, {"variant": "no-purification"}, "absorbed"),
    ("PM-428", "none", {}, {"max_steps": 300}, "step-limit"),
    ("PM-428", "none", {}, {"variant": "honest", "max_steps": 300}, "step-limit"),
]
# the time axis of each model's engine
TIME: dict[str, str] = {"PM-371": "Move", "PM-372": "Action", "PM-391": "Step", "PM-405": "Stage", "PM-427": "Round", "PM-429": "Parallel time", "PM-456": "Broadcast", "PM-492": "Cycle", "PM-493": "Step", "PM-496": "Round", "PM-527": "Tick", "PM-528": "Step", "PM-530": "Time", "PM-529": "Time", "PM-531": "Phase", "PM-555": "Iteration", "PM-557": "Level", "PM-428": "Block"}
# each model's rule kind
KINDS: dict[str, str] = {"PM-371": "token-ring", "PM-372": "diffusing-computation", "PM-391": "search-walk", "PM-405": "deferred-acceptance", "PM-427": "directed-diffusion", "PM-429": "approximate-majority", "PM-456": "broadcast-storm", "PM-492": "peer-sampling", "PM-493": "resilient-consensus", "PM-496": "colour-refinement", "PM-527": "spanning-tree", "PM-528": "chang-roberts", "PM-530": "lamport-clocks", "PM-529": "snapshot", "PM-531": "luby-mis", "PM-555": "link-reversal", "PM-557": "quantum-repeater", "PM-428": "selfish-mining"}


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
        assert engine_for("E1", spec.rule) is RULE_ENGINES["E1", kind]
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)
