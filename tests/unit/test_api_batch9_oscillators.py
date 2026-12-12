"""The tipping-element network (PM-206), the quadratic integrate-and-fire
population (PM-185) and swarmalators (PM-184) through the web service and the
Python interface: catalogue entry, check before the run, explanation, a
streamed single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
from unde import ensemble, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_ode import SYSTEMS
from unde.engines.e4_tipping import TippingCascadeEngine, reachable_from
from unde.engines.e12_agent import MODELS
from unde.substrates import complete, generators
from unde.substrates.static import StaticGraph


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


def _network(client: TestClient, which: str) -> str | None:
    if which == "none":
        return None
    args = {"n": 40, "mean_degree": 4.0}
    generator = "directed_random" if which == "directed" else "erdos_renyi"
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


_TIP = ["not tipped", "tipped", "control parameter"]
_QIF = ["r", "v"]
_SWARM = ["S", "phase coherence", "radius", "mean speed"]
_SMALL = {"neurons": 300, "time_step": 1e-3, "synaptic_time": 1e-2}

# model, network, request fields, series expected, stop reason expected, frame kind
CASES: list[tuple[str, str, dict[str, Any], list[str], str, str]] = [
    ("PM-206", "directed", {"params": {}}, _TIP, "absorbed", "states"),
    ("PM-206", "undirected", {"params": {"coupling": 0.12}, "initial": {"mode": "nodes", "nodes": [2]}},
     _TIP, "absorbed", "states"),
    ("PM-185", "none", {"params": _SMALL, "max_time": 20.0}, _QIF, "time-limit", "series"),
    ("PM-185", "none", {"params": {**_SMALL, "stimulus": "sine"}, "max_time": 30.0}, _QIF, "time-limit",
     "series"),
    ("PM-185", "none", {"params": {}, "variant": "rate-equations", "max_time": 60.0}, _QIF, "time-limit",
     "series"),
    ("PM-184", "none", {"params": {}, "initial": {"mode": "random", "count": 40}, "max_steps": 150},
     _SWARM, "step-limit", "series"),
    ("PM-184", "none", {"params": {"J": 0.5, "K": 1.0, "attraction": "linear", "time_step": 0.05},
                        "initial": {"mode": "random", "count": 30}, "max_steps": 100},
     _SWARM, "step-limit", "series"),
]


@pytest.mark.parametrize(("model", "network", "fields", "series", "stop", "frame"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch9_oscillator_model_through_the_service(
        client: TestClient, model: str, network: str, fields: dict[str, Any], series: list[str],
        stop: str, frame: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == ("Step" if model == "PM-184" else "Time")
    assert spec["rule"]["needs_max_time"] == (model == "PM-185")
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["source"]["read"] == "full"
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])
    assert spec["substrates"] == (["static"] if model == "PM-206" else ["none"])

    body = {"model": model, "seed": 5, **fields}
    net = _network(client, network)
    if net is not None:
        body["network_id"] = net
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert any(h["level"] == "info" for h in checked["hints"]), checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == series and job["time_label"] == spec["rule"]["time_label"]
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == frame
    assert n_frames > 0 and done["stop_reason"] == stop and done["scalars"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_checks_refuse_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    assert "time limit" in errors({"model": "PM-185"})
    assert "whole number" in errors({"model": "PM-185", "max_time": 5.0, "params": {"neurons": 10.5}})
    assert "at least one time_step" in errors({"model": "PM-185", "max_time": 5.0,
                                               "params": {"time_step": 0.01}})
    assert "<= 1" in errors({"model": "PM-184", "params": {"J": 1.5}})
    assert "network" in errors({"model": "PM-206"})


def test_specs_are_complete() -> None:
    for model in ("PM-206", "PM-185", "PM-184"):
        spec = unde.models.get(model)
        assert spec.verification and spec.source.read == "full" and not spec.source.substitute
        assert all(hasattr(unde.analytic, name) for name in spec.analytic)
        for p in spec.params:
            assert p.default is not None and p.default_reason
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-185", complete(3), max_time=1.0)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-184", complete(3), max_steps=2)
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-206")


def test_dispatch() -> None:
    tipping = unde.models.get("PM-206")
    engine = engine_for(tipping.engine, tipping.rule)
    assert isinstance(engine, TippingCascadeEngine) and engine is RULE_ENGINES["E4", "tipping-cascade"]
    assert {"qif-network", "qif-rate"} <= set(SYSTEMS) and "swarmalators" in MODELS
    qif = unde.models.get("PM-185")
    assert qif.rule_for("rate-equations").system == "qif-rate"  # type: ignore[union-attr]


def test_tipping_run_details() -> None:
    g = generators.directed_random(30, 3.0, seed=4)
    run = simulate("PM-206", g, coupling=0.3, initial=[5])
    assert run.scalars["start_node"] == 5 and run.stop_reason == "absorbed"
    # the control parameter climbs in steps of 0.01 and the start node tips first
    control = run.series["control parameter"]
    steps = np.diff(control)
    assert np.all((np.abs(steps) < 1e-12) | (np.abs(steps - 0.01) < 1e-12))
    tipped_at = run.node["tipped_at"]
    assert np.nanmin(tipped_at) == tipped_at[5]
    assert np.isnan(tipped_at).sum() == 30 - run.scalars["n_tipped"]
    assert run.series["tipped"][-1] == run.scalars["n_tipped"]
    # only nodes that can be reached from the start node can tip
    reach = reachable_from(g.indptr, g.indices, 5)
    assert np.array_equal(run.node["reachable"].astype(bool), reach)
    assert not np.any(run.node["final_state"].astype(bool) & ~reach)
    # the same start gives the same run; a random start is drawn from the seed
    again = simulate("PM-206", g, coupling=0.3, initial=[5])
    assert np.array_equal(run.node["x"], again.node["x"])
    starts = ensemble("PM-206", g, coupling=0.3, n=6, seed=1).scalars["start_node"]
    assert len(set(starts.tolist())) > 1
    with pytest.raises(ValueError, match="one node"):
        simulate("PM-206", g, initial=[1, 2])
    with pytest.raises(ValueError, match="one node"):
        simulate("PM-206", g, initial=3)
    weighted = StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, 2.0], directed=True)
    with pytest.raises(ValueError, match="weights"):
        simulate("PM-206", weighted)
    # an undirected link acts both ways: a pair tips together at strong coupling
    pair = simulate("PM-206", complete(2), coupling=0.5, initial=[0])
    assert pair.node["final_state"].tolist() == [1, 1] and pair.scalars["cascade_size"] == 1.0


def test_qif_run_details() -> None:
    small = {"neurons": 200, "time_step": 1e-3, "synaptic_time": 1e-2}
    a = simulate("PM-185", params=small, max_time=20.0)
    b = simulate("PM-185", params=small, max_time=20.0, seed=9)
    assert np.array_equal(a.series["r"], b.series["r"])  # nothing is random
    assert a.series["r"][0] == 0.0 and a.series["v"][0] == -2.0
    assert set(a.events) == {"input", "spikes", "rate", "potential"}
    assert a.events["spikes"].sum() > 0 and a.events["input"].size == 200
    # the cells with the largest inputs fire most
    assert a.events["spikes"][-1] == a.events["spikes"].max()
    assert np.all(np.diff(a.events["input"]) > 0)
    # explicit starts: one potential per cell, or (r, v) for the rate equations
    start = simulate("PM-185", params=small, max_time=1.0, initial=np.linspace(-3.0, -1.0, 200))
    assert start.series["v"][0] == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="one membrane potential per neuron"):
        simulate("PM-185", params=small, max_time=1.0, initial=[0.5, 0.5])
    rate = simulate("PM-185", variant="rate-equations", max_time=5.0, initial=[0.4, -1.0])
    assert (rate.series["r"][0], rate.series["v"][0]) == (0.4, -1.0)
    with pytest.raises(ValueError, match="firing rate"):
        simulate("PM-185", variant="rate-equations", max_time=5.0, initial=[-0.4, -1.0])
    # the sine starts at stimulus_start and leaves the run before it untouched
    none = simulate("PM-185", variant="rate-equations", max_time=40.0, stimulus="none")
    sine = simulate("PM-185", variant="rate-equations", max_time=40.0, stimulus="sine")
    before = none.t <= 10.0
    assert np.allclose(sine.series["r"][before], none.series["r"][before], atol=1e-12)
    assert not np.allclose(sine.series["r"][~before], none.series["r"][~before], atol=1e-3)


def test_swarmalator_run_details() -> None:
    a = simulate("PM-184", initial=25, seed=3, max_steps=50)
    b = simulate("PM-184", initial=25, seed=3, max_steps=50)
    c = simulate("PM-184", initial=25, seed=4, max_steps=50)
    assert np.array_equal(a.node["x"], b.node["x"]) and not np.array_equal(a.node["x"], c.node["x"])
    assert a.scalars["n_units"] == 25 and a.scalars["time"] == pytest.approx(5.0)
    # the start: positions in the square [-1, 1]^2, phases over the whole cycle
    start = simulate("PM-184", initial=2000, seed=1, max_steps=1, time_step=1e-9)
    for key in ("x", "y"):
        assert -1.0 <= start.node[key].min() < -0.99 and 0.99 < start.node[key].max() <= 1.0
    assert start.node["phase"].min() < -3.1 and start.node["phase"].max() > 3.1
    with pytest.raises(ValueError, match="three equal parts"):
        simulate("PM-184", initial=[0.0, 1.0, 0.0, 0.0], max_steps=1)
    with pytest.raises(ValueError, match="at least two"):
        simulate("PM-184", initial=1, max_steps=1)
    out = ensemble("PM-184", n=3, initial=20, seed=2, max_steps=30)
    assert out.scalars["S"].shape == (3,)
