"""The collaborative edit-conflict model (PM-315) through the web service:
catalogue entry, check before the run, explanation, a streamed single run and
a small ensemble.  Also its parameter checks, its dispatch and its hints."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.engines import ENGINES, engine_for
from unde.models import BLOCKED

CHOSEN = ["share_low", "share_high", "position_low", "position_mainstream", "position_high"]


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


# request fields, stop reason of the single run
CASES: list[tuple[dict[str, Any], str]] = [
    # regime III of the source: consensus within a few hundred steps
    ({"params": {"eps_A": 0.15, "mu_A": 0.7}, "initial": {"mode": "random", "count": 60}, "max_steps": 3000},
     "absorbed"),
    # regime I: no consensus
    ({"params": {"mu_A": 0.2}, "initial": {"mode": "random", "count": 60}, "max_steps": 40}, "step-limit"),
    # agent replacement: no end state
    ({"params": {"eps_A": 0.45, "mu_A": 0.1, "p_new": 0.05, "share_low": 0.3, "share_high": 0.1},
      "initial": {"mode": "random", "count": 50}, "max_steps": 60}, "step-limit"),
]


@pytest.mark.parametrize(("fields", "ends"), CASES, ids=[f"PM-315-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], ends: str) -> None:
    detail = client.get("/api/models/PM-315")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["state"] != "blocked" and "PM-315" not in BLOCKED
    spec = body["spec"]
    assert spec["rule"]["time_label"] == "Step" and spec["states"] == []
    assert spec["init_modes"] == ["random"] and spec["source"]["implemented_from"]
    assert spec["verification"] and all(
        v["test"] and v["file"] == "tests/verification/test_batch11_editwar.py" for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])
    assert spec["substrates"] == ["none"]
    origins = {p["name"]: p["default_origin"] for p in spec["params"]}
    assert [n for n, o in origins.items() if o == "chosen"] == CHOSEN
    assert all("chosen, not from the source" in p["default_reason"] for p in spec["params"] if p["name"] in CHOSEN)

    request = {"model": "PM-315", "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=request).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in request.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=request)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Step"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "series"
    assert done["stop_reason"] == ends and done["result_id"] and n_frames
    scalars = done["scalars"]
    assert scalars["n_agents"] == fields["initial"]["count"]
    assert 0.0 <= scalars["medium"] <= 1.0 and scalars["cumulative_conflict"] > 0.0
    if ends == "absorbed":
        assert scalars["consensus"] == 1 and scalars["relaxation_time"] == scalars["steps"]
    if fields["params"].get("p_new"):
        assert scalars["agents_replaced"] > 0
    else:
        assert scalars["agents_replaced"] == 0

    many = client.post("/api/runs", json={**request, "kind": "ensemble", "n": 4})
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
    assert errors({"model": "PM-315", "network_id": r.json()["id"]})
    assert "<= 1" in errors({"model": "PM-315", "params": {"eps_A": 1.5}})
    assert "<= 0.5" in errors({"model": "PM-315", "params": {"mu_T": 0.7}})
    assert "together" in errors({"model": "PM-315", "params": {"share_low": 0.6, "share_high": 0.6}})
    assert "ascending" in errors({"model": "PM-315", "params": {"position_low": 0.8}})
    assert "must be positive" in errors({"model": "PM-315", "params": {"eps_T": 0}})


def test_rule_is_dispatched_to_its_engine_and_explained() -> None:
    spec = unde.models.get("PM-315")
    assert engine_for("E12", spec.rule) is ENGINES["E12"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)
    for params, phrase in (({}, "below the source's boundary of regime III"),
                           ({"eps_A": 0.15, "mu_A": 0.7}, "at or above the source's boundary of regime III"),
                           ({"eps_A": 0.7}, "at or above the source's limit of oscillation"),
                           ({"p_new": 0.01}, "no end state")):
        told = unde.explain(spec.id, params=params)
        assert any(phrase in text for text in told.thresholds), (params, told.thresholds)


def test_explicit_opinions_and_refused_starts() -> None:
    r = unde.simulate("PM-315", initial=[0.1, 0.9, 0.5, 0.5], seed=1, max_steps=5)
    assert r.node["initial_opinion"].tolist() == [0.1, 0.9, 0.5, 0.5] and r.scalars["n_agents"] == 4
    with pytest.raises(ValueError, match="between 0 and 1"):
        unde.simulate("PM-315", initial=[0.5, 1.5])
    with pytest.raises(ValueError, match="at least two"):
        unde.simulate("PM-315", initial=1)
    # the same seed gives the same run; another seed another medium
    a, b, c = (unde.simulate("PM-315", initial=50, seed=s, max_steps=20) for s in (3, 3, 4))
    assert np.array_equal(a.series["opinion of the medium"], b.series["opinion of the medium"])
    assert a.scalars["initial_medium"] != c.scalars["initial_medium"]
