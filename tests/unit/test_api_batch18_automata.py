"""Elementary cellular automata (PM-180) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble; and the two models of the package that are blocked
(PM-232, PM-182)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_automaton import SERIES, NeighbourhoodTableEngine
from unde.models import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str = "ring", **args: Any) -> str:
    args = args or {"n": 101}
    body: dict[str, Any] = {"generator": generator, "args": args}
    if generator not in ("ring", "path", "lattice"):
        body["seed"] = 3
    r = client.post("/api/networks", json=body)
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


# request fields, generator of the line, expected stop reason, expected number of time steps
CASES: list[tuple[dict[str, Any], str, str, int]] = [
    ({"initial": {"mode": "nodes", "nodes": [50]}, "max_steps": 32}, "ring", "step-limit", 32),
    ({"params": {"rule_number": 110, "density": 0.3}, "max_steps": 60}, "path", "step-limit", 60),
    ({"params": {"rule_number": 204}, "max_steps": 60}, "ring", "absorbed", 1),
    ({"params": {"rule_number": 254}, "initial": {"mode": "nodes", "nodes": [0]}}, "path", "absorbed", 101),
]


@pytest.mark.parametrize(("fields", "line", "reason", "steps"), CASES,
                         ids=[f"PM-180-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], line: str, reason: str,
                                   steps: int) -> None:
    detail = client.get("/api/models/PM-180")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["name"] == "Elementary cellular automata"
    info = spec["rule"]
    assert info["time_label"] == "Time step" and info["states"] == ["0", "1"]
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert info["init_modes"] == ["random", "nodes"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "sections"
    assert not spec["source"]["substitute"]
    assert spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] and p["default_origin"] == "source"
               for p in spec["params"])

    body = {"model": "PM-180", "seed": 5, "network_id": _network(client, line), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == list(SERIES) and job["time_label"] == "Time step"
    assert job["frame_kind"] == "states" and job["states"] == ["0", "1"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == "states"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == reason
    scalars = done["scalars"]
    params = fields.get("params", {})
    assert scalars["n_nodes"] == 101 and scalars["time_steps"] == steps
    assert scalars["rule_number"] == params.get("rule_number", 90)
    assert scalars["fixed"] == int(reason == "absorbed")
    if "initial" in fields and "params" not in fields:
        # rule 90 from one site: 2^(number of binary digits 1 of 32) = 2 sites after 32 steps
        assert scalars["initial_ones"] == 1 and scalars["final_ones"] == 2
    if params.get("rule_number") == 204:
        assert scalars["final_ones"] == scalars["initial_ones"]
    if params.get("rule_number") == 254:
        # one site at the end of an open chain: the block of ones grows by one site per step
        assert scalars["final_ones"] == 101 and scalars["final_density"] == 1.0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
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

    ring = _network(client)
    grid = _network(client, "lattice", shape=[6, 6], periodic=True)
    other = _network(client, "random_regular", n=40, k=4)
    assert "line of sites" in errors({"model": "PM-180", "network_id": grid})
    assert "line of sites" in errors({"model": "PM-180", "network_id": other})
    assert "rule_number" in errors({"model": "PM-180", "network_id": ring, "params": {"rule_number": 256}})
    assert "whole number" in errors({"model": "PM-180", "network_id": ring, "params": {"rule_number": 1.5}})
    assert "density" in errors({"model": "PM-180", "network_id": ring, "params": {"density": 2}})
    line = _network(client, "lattice", shape=[40], periodic=False)
    assert client.post("/api/experiments/check", json={"model": "PM-180", "network_id": line}).json()["ok"]


def test_rule_is_dispatched_to_its_engine_and_blocked_models_say_why() -> None:
    spec = unde.models.get("PM-180")
    engine = engine_for("E1", spec.rule)
    assert isinstance(engine, NeighbourhoodTableEngine) and engine is RULE_ENGINES["E1", "neighbourhood-table"]
    assert engine.series_names(None) == SERIES  # type: ignore[arg-type]
    assert spec.verification and unde.explain(spec.id)
    for name in spec.analytic:
        assert callable(getattr(unde.analytic, name))
    # the other rules of engine E1 keep their own implementations
    assert engine_for("E1", unde.models.get("PM-003").rule) is not engine
    for blocked, word in (("PM-232", "Domany"), ("PM-182", "Manna")):
        assert word in BLOCKED[blocked] and "REGISTRY_ISSUES 21.B" in BLOCKED[blocked]
        with pytest.raises(KeyError, match="not implemented"):
            unde.models.get(blocked)


def test_explanation_names_the_rule_and_the_hints() -> None:
    ring = unde.graphs.ring(200)
    told = unde.explain("PM-180", ring)
    assert any("step limit" in s and "No time limit is needed" in s for s in told.steps)
    assert any("01011010" in t for t in told.thresholds) and any("additive" in t for t in told.thresholds)
    assert any("legal" in t for t in told.thresholds)
    other = unde.explain("PM-180", ring, params={"rule_number": 182, "density": 0.5})
    assert any("0.625" in t for t in other.thresholds) and any("3/4" in t for t in other.thresholds)
    assert not any("additive" in t for t in other.thresholds)
    odd = unde.explain("PM-180", ring, params={"rule_number": 1})
    assert any("illegal" in t and "flash" in t for t in odd.thresholds)
    doubt = unde.explain("PM-180", ring, params={"rule_number": 126})
    assert any("0.50" in t and "21.B.1" in t for t in doubt.thresholds)
    assert unde.explain("PM-003", ring).steps != told.steps


def test_runs_are_reproducible() -> None:
    ring = unde.graphs.ring(300)
    a = unde.simulate("PM-180", ring, params={"rule_number": 30}, seed=4, max_steps=200)
    b = unde.simulate("PM-180", ring, params={"rule_number": 30}, seed=4, max_steps=200)
    assert np.array_equal(a.node["final_state"], b.node["final_state"]) and a.scalars == b.scalars
    assert set(a.series) == set(SERIES) and a.t[-1] == 200.0
    assert a.events["history"].shape == (201, 300)
    c = unde.simulate("PM-180", ring, params={"rule_number": 30}, seed=5, max_steps=200)
    assert not np.array_equal(a.node["final_state"], c.node["final_state"])
