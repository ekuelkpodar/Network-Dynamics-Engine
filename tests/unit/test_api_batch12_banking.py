"""Allen-Gale interbank contagion (PM-254) and the leverage cycle (PM-252)
through the web service: catalogue entry, check before the run, explanation,
a streamed single run to its end, and a small ensemble.  PM-225 is blocked."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import ensemble, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.models.catalogue import BLOCKED
from unde.substrates import complete, ring


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str:
    if which == "ring4":   # the source's Fig. 2, arrows from the bank that owes to the holder
        r = client.post("/api/networks/upload", json={"text": "1 0\n2 1\n3 2\n0 3", "directed": True,
                                                      "weighted": False})
    elif which == "chain":  # not balanced: node 2 holds a deposit and has issued none
        r = client.post("/api/networks/upload", json={"text": "0 1\n1 2", "directed": True,
                                                      "weighted": False})
    elif which == "complete4":
        r = client.post("/api/networks", json={"generator": "complete", "args": {"n": 4}, "seed": 1})
    else:
        r = client.post("/api/networks", json={"generator": "watts_strogatz", "seed": 3,
                                               "args": {"n": 60, "k": 4, "p": 0.1}})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network, request fields, time label, substrates
CASES: list[tuple[str, str, dict[str, Any], str, list[str]]] = [
    ("PM-254", "ring4", {"initial": {"mode": "nodes", "nodes": [0]}}, "Round", ["static"]),
    ("PM-254", "complete4", {"params": {"deposit": 0.125}, "initial": {"mode": "nodes", "nodes": [0]}},
     "Round", ["static"]),
    ("PM-254", "small-world", {"params": {"deposit": 0.1, "shock": 0.2},
                               "initial": {"mode": "random", "count": 2}}, "Round", ["static"]),
    ("PM-252", "", {"max_steps": 400}, "Time step", ["none"]),
    ("PM-252", "", {"params": {"eta": 0.0, "alpha": 0.2, "sigma0": 0.0004}, "max_steps": 300},
     "Time step", ["none"]),
    ("PM-252", "", {"params": {"alpha": 0.5, "theta": 3.0}, "max_steps": 300}, "Time step", ["none"]),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "substrates"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_banking_package_model_through_the_service(client: TestClient, model: str, network: str,
                                                   fields: dict[str, Any], label: str,
                                                   substrates: list[str]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["rule"]["needs_max_time"] is False
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == substrates
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"]
               and p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if network:
        body["network_id"] = _network(client, network)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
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
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-254":
        assert done["stop_reason"] == "absorbed"
        if network == "ring4":
            assert scalars["n_bankrupt"] == 4 and scalars["n_rounds"] == 4 and scalars["contagion"] == 1
            assert scalars["lowest_deposit_value"] == pytest.approx(0.625)
        elif network == "complete4":
            assert scalars["n_bankrupt"] == 1 and scalars["n_insolvent"] == 3
        else:
            assert scalars["n_nodes"] == 60 and 2 <= scalars["n_bankrupt"] <= 60
    else:
        assert n_frames > 0 and done["stop_reason"] == "step-limit"
        assert scalars["steps"] == fields["max_steps"] and scalars["bankrupt"] == 0
        if "sigma0" in fields.get("params", {}):
            assert scalars["highest_leverage"] <= 0.2 / 0.02

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    net = _network(client, "small-world")
    for body in ({"model": "PM-254", "network_id": _network(client, "chain")},
                 {"model": "PM-254", "network_id": net, "params": {"short_asset": 0.7}},
                 {"model": "PM-254", "network_id": net, "params": {"long_return": 1.2, "scrap_value": 1.0,
                                                                  "short_asset": 0.4}},
                 {"model": "PM-254", "network_id": net, "params": {"shock": 0.6}},
                 {"model": "PM-254", "network_id": net, "params": {"long_return": 1.0}},
                 {"model": "PM-252", "network_id": net},
                 {"model": "PM-252", "params": {"alpha": 0.0}},
                 {"model": "PM-252", "params": {"delta": 0.0}},
                 {"model": "PM-252", "params": {"w_B": 1.0}},
                 {"model": "PM-252", "params": {"variance0": 0.0}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_a_run_that_ends_badly_still_comes_back_through_the_service(client: TestClient) -> None:
    """A bankrupt bank and an exploding price end the run with numbers the service can send."""
    for alpha, flag in ((10.0, "bankrupt"), (300.0, "unstable")):
        started = client.post("/api/runs", json={"model": "PM-252", "seed": 1,
                                                 "params": {"alpha": alpha, "eta": 0.0}})
        assert started.status_code == 200, started.text
        with client.websocket_connect(f"/api/runs/{started.json()['id']}/stream") as ws:
            ws.receive_json()
            ws.send_json({"cmd": "speed", "delay": 0})
            while True:
                done = ws.receive_json()
                if done["type"] == "done":
                    break
        assert done["stop_reason"] == "absorbed" and done["scalars"][flag] == 1, done


def test_blocked_model_is_listed_with_its_reason(client: TestClient) -> None:
    assert "PM-225" in BLOCKED and "15.E.5" in BLOCKED["PM-225"]
    detail = client.get("/api/models/PM-225")
    assert detail.status_code == 200 and detail.json()["state"] == "blocked"


def test_specs_are_complete_and_dispatched() -> None:
    for model, kind in (("PM-254", "deposit-run"), ("PM-252", "leverage-cycle")):
        spec = models.get(model)
        assert spec.rule.kind == kind
        assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[(spec.engine, kind)]
        assert unde.load_registry().get(model).engine == spec.engine
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason


def test_runs_repeat_with_the_seed() -> None:
    a, b, c = (simulate("PM-252", seed=s, max_steps=300) for s in (4, 4, 5))
    assert a.scalars == b.scalars and a.scalars != c.scalars
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])
    # without noise the seed plays no part
    d, e = (simulate("PM-252", seed=s, max_steps=300, eta=0.0) for s in (4, 5))
    assert d.scalars == e.scalars
    g = ring(12)
    x, y = (simulate("PM-254", g, seed=7, initial=2, deposit=0.2) for _ in range(2))
    assert x.scalars == y.scalars and np.array_equal(x.node["final_state"], y.node["final_state"])


def test_deposit_run_on_larger_networks_and_in_ensembles() -> None:
    """On a ring of any length the run goes all the way round (the source's
    Sec. 8.2: 'The same argument works with any number of regions'), one bank
    per round in each direction on an undirected ring; on a complete network
    of the same size it stops at the first bank."""
    res = simulate("PM-254", ring(30), initial=[0], deposit=0.25)
    assert res.scalars["n_bankrupt"] == 30 and res.scalars["n_rounds"] == 16
    assert res.node["deposit_value"] == pytest.approx(np.full(30, 0.625))
    full = simulate("PM-254", complete(30), initial=[0], deposit=0.25 / 29)
    assert full.scalars["n_bankrupt"] == 1
    ens = ensemble("PM-254", ring(30), n=6, initial=1, seed=3)
    assert np.all(ens.scalars["n_bankrupt"] == 30)
