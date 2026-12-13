"""The metapopulation reaction-diffusion process (PM-159) and lateral
inhibition by Delta-Notch signalling (PM-311) through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble.  PM-215 is listed as blocked."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_metapop import MOST_PARTICLES
from unde.models.catalogue import BLOCKED
from unde.substrates import barabasi_albert, path, ring


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str:
    args: dict[str, Any] = {"barabasi_albert": {"n": 80, "m": 2}, "ring": {"n": 24},
                            "watts_strogatz": {"n": 60, "k": 4, "p": 0.1}}[which]
    r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


# model, network generator, request fields
CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("PM-159", "barabasi_albert", {"max_steps": 60}),
    ("PM-159", "barabasi_albert", {"params": {"a_moves": "no", "density": 4.0}, "max_steps": 60}),
    ("PM-159", "watts_strogatz", {"params": {"reaction": "type-II", "density": 20.0, "beta": 0.75},
                                  "max_steps": 40}),
    ("PM-311", "ring", {"max_time": 30.0}),
    ("PM-311", "barabasi_albert", {"params": {"b": 400.0, "v": 2.0}, "max_time": 20.0}),
    ("PM-311", "ring", {"params": {"contacts": 2, "b": 5.0}, "max_time": 10.0}),
]


@pytest.mark.parametrize(("model", "network", "fields"), CASES,
                         ids=[f"{m}-{i}" for i, (m, _, _) in enumerate(CASES)])
def test_spatial_package_model_through_the_service(client: TestClient, model: str, network: str,
                                                   fields: dict[str, Any]) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] and spec["source"]["implemented_from"]
    assert spec["rule"]["needs_max_time"] == (model == "PM-311")

    body = {"model": model, "seed": 5, "network_id": _network(client, network), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "each of these models says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]
    if model == "PM-311":
        assert any("time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == spec["rule"]["time_label"]
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_models_do_not_allow(client: TestClient) -> None:
    net = _network(client, "barabasi_albert")
    # the differential equations have no end of their own
    bad = client.post("/api/experiments/check", json={"model": "PM-311", "network_id": net}).json()
    assert not bad["ok"] and "time limit" in bad["errors"][0]
    for body in ({"model": "PM-159"},  # no network
                 {"model": "PM-159", "network_id": net, "params": {"mu": 1.5}},
                 {"model": "PM-159", "network_id": net, "params": {"density": 0.0}},
                 {"model": "PM-159", "network_id": net, "params": {"reaction": "type-III"}},
                 {"model": "PM-311", "max_time": 10.0},  # no network
                 {"model": "PM-311", "network_id": net, "max_time": 10.0, "params": {"k": 0.5}},
                 {"model": "PM-311", "network_id": net, "max_time": 10.0, "params": {"contacts": 1.5}},
                 {"model": "PM-311", "network_id": net, "max_time": 10.0, "params": {"a": 0.0}},
                 {"model": "PM-311", "network_id": net, "max_time": 10.0,
                  "params": {"start_low": 1.0, "start_high": 0.5}}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body
    # what depends on the network is refused when the run is asked for: more particles than
    # can be followed, and a hub with more neighbours than two contacts
    for body in ({"model": "PM-159", "network_id": net, "params": {"density": 1e9}},
                 {"model": "PM-311", "network_id": net, "max_time": 10.0, "params": {"contacts": 2}}):
        refused = client.post("/api/runs", json=body)
        assert refused.status_code in (400, 422), refused.text


def test_specs_are_complete_and_dispatched() -> None:
    spec = models.get("PM-159")
    assert spec.rule.kind == "reaction-diffusion"
    assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[("E4", "reaction-diffusion")]
    cells = models.get("PM-311")
    assert cells.rule.kind == "ode" and cells.rule.system == "lateral-inhibition"
    for s in (spec, cells):
        assert s.verification and all(hasattr(unde.analytic, name) for name in s.analytic)
        for p in s.params:
            assert p.default_origin in ("source", "chosen") and p.default_reason
    assert "PM-215" in BLOCKED and "PM-215" not in {s.id for s in models.catalogue.SPECS}


def test_runs_are_reproducible_and_bounded() -> None:
    g = barabasi_albert(200, 2, seed=1)
    one = simulate("PM-159", g, seed=7, max_steps=50)
    two = simulate("PM-159", g, seed=7, max_steps=50)
    assert one.stop_reason == "step-limit"
    assert all((one.series[k] == two.series[k]).all() for k in one.series)
    other = simulate("PM-159", g, seed=8, max_steps=50)
    assert any((one.series[k] != other.series[k]).any() for k in one.series)
    # no B particle at the start: nothing can happen
    none = simulate("PM-159", g, seed=7, active_share=0.0)
    assert none.stop_reason == "absorbed" and none.scalars["steps"] == 0 and none.scalars["extinct"] == 1
    # the number of particles is limited before any memory is asked for
    with pytest.raises(ValueError, match="at most"):
        simulate("PM-159", g, density=2 * MOST_PARTICLES / 200)

    cells = simulate("PM-311", ring(10), seed=3, max_time=5.0)
    again = simulate("PM-311", ring(10), seed=3, max_time=5.0)
    assert cells.stop_reason == "time-limit"
    assert (cells.node["notch"] == again.node["notch"]).all()
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-311", ring(10), initial=[0.5] * 10, max_time=5.0)
    with pytest.raises(ValueError, match="contacts"):
        simulate("PM-311", path(5), contacts=1, max_time=5.0)
