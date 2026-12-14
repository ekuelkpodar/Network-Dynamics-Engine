"""The random community (PM-161) through the web service, its input checks,
and the two blocked rows of the package (PM-202, PM-203)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines import ENGINES, e4_foodwebs, engine_for
from unde.engines.e4_foodwebs import (
    MAX_SPECIES,
    draw_strengths,
    interaction_pattern,
    leading_eigenvalue,
)
from unde.engines.e4_ode import SYSTEMS
from unde.models import BLOCKED, get, implemented
from unde.spec import OdeRule
from unde.substrates import StaticGraph, complete, directed_random, path, ring, star


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str:
    args: dict[str, Any] = {"directed_random": {"n": 40, "mean_degree": 6.0}, "ring": {"n": 7},
                            "complete": {"n": 12}}[which]
    r = client.post("/api/networks", json={"generator": which, "args": args, "seed": 3})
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


_SERIES = ["length", "log_length"]

# network generator, request fields, a bad parameter set and the message it must give, a scalar
# that must be positive
CASES: list[tuple[str, dict[str, Any], dict[str, Any], str, str]] = [
    ("directed_random", {"params": {"strength": 0.2}, "max_time": 30.0},
     {"strength": -1.0}, "strength must be >= 0", "complexity"),
    ("ring", {"params": {"distribution": "two-point"}, "max_time": 20.0},
     {"distribution": "cauchy"}, "must be one of", "n_interactions"),
    ("complete", {"params": {"strength": 0.1, "distribution": "uniform"}, "max_time": 25.0},
     {"connectance": 0.5}, "unknown parameter", "connectance"),
]


@pytest.mark.parametrize(("network", "fields", "bad_params", "message", "scalar"), CASES,
                         ids=[c[0] for c in CASES])
def test_batch18_foodwebs_model_through_the_service(client: TestClient, network: str, fields: dict[str, Any],
                                                    bad_params: dict[str, Any], message: str,
                                                    scalar: str) -> None:
    model = "PM-161"
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["name"] == "Random community stability (May)"
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, "network_id": _network(client, network), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])
    bad = client.post("/api/experiments/check",
                      json={**body, "params": {**body["params"], **bad_params}}).json()
    assert not bad["ok"] and message in " ".join(bad["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    assert "time limit" in " ".join(told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] == _SERIES and job["time_label"] == "Time"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] == "time-limit" and done["scalars"]
    assert done["scalars"][scalar] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_ends_an_unstable_run_and_refuses_what_cannot_run(client: TestClient) -> None:
    body: dict[str, Any] = {"model": "PM-161", "seed": 1, "max_time": 400.0}
    missing = client.post("/api/experiments/check", json=body).json()
    assert not missing["ok"]
    # strong interactions on a complete network: unstable, the run ends early and says why
    burst = {**body, "network_id": _network(client, "complete"), "params": {"strength": 1.0}}
    checked = client.post("/api/experiments/check", json=burst).json()
    assert checked["ok"] and "unstable" in " ".join(h["text"] for h in checked["hints"])
    started = client.post("/api/runs", json=burst)
    assert started.status_code == 200, started.text
    _init, _frames, done = _play(client, started.json()["id"])
    assert done["stop_reason"] == "size-limit" and done["scalars"]["duration"] < 400.0
    assert done["scalars"]["stable"] == 0.0 and done["scalars"]["leading_eigenvalue"] > 0
    # a network with link weights is refused before the run
    weighted = client.post("/api/networks/upload", json={"text": "0 1 0.5\n1 2 2.0\n", "directed": True,
                                                         "weighted": True, "name": "w"})
    assert weighted.status_code == 200, weighted.text
    refused = client.post("/api/experiments/check", json={**body, "network_id": weighted.json()["id"]}).json()
    assert not refused["ok"] and "weights" in " ".join(refused["errors"])


@pytest.mark.parametrize("model", ["PM-202", "PM-203"])
def test_blocked_rows_say_why(client: TestClient, model: str) -> None:
    assert model in BLOCKED and "could not be read" in BLOCKED[model]
    assert "REGISTRY_ISSUES 21.E" in BLOCKED[model]
    assert all(spec.id != model for spec in implemented())
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200 and detail.json()["state"] == "blocked"
    with pytest.raises((KeyError, ValueError)):
        simulate(model, max_time=1.0)


def test_random_community_spec_is_complete() -> None:
    model = "PM-161"
    spec = get(model)
    assert spec in implemented() and model not in BLOCKED
    assert spec.engine == unde.load_registry().get(model).engine == "E4" and spec.substrates == ("static",)
    engine = engine_for(spec.engine, spec.rule)
    assert engine is ENGINES["E4"] and engine.needs_max_time  # the engine's own rule kind, 'ode'
    assert isinstance(spec.rule, OdeRule) and spec.rule.system in SYSTEMS
    assert engine.allows_directed(spec.rule)
    # the systems that were there before are still for undirected networks only
    assert not engine.allows_directed(get("PM-201").rule)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    assert spec.source.read == "full" and spec.source.registry_source == unde.load_registry().get(model).source
    with pytest.raises(ValueError, match="max_time"):
        simulate(model, star(5))
    with pytest.raises(ValueError, match="not verified on none"):
        simulate(model, max_time=1.0)
    text = str(unde.explain(model, directed_random(30, 4.0, seed=1)))
    assert "How it works" in text and "On this network" in text and "time limit" in text
    assert "connectance C" in text and "Lotka" in text
    assert "undirected" in str(unde.explain(model, ring(6)))


def test_random_community_inputs() -> None:
    for bad, message in (({"strength": -0.1}, "strength must be >= 0"),
                         ({"distribution": "cauchy"}, "distribution must be one of")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-161", ring(5), max_time=1.0, **bad)
    with pytest.raises(ValueError, match="at most"):
        simulate("PM-161", path(MAX_SPECIES + 1), max_time=1.0)
    with pytest.raises(ValueError, match="weights are not used"):
        simulate("PM-161", StaticGraph.from_edges(2, [0], [1], [0.5]), max_time=1.0)
    for initial in ([0.1, 0.2], [0.0, 0.0, 0.0, 0.0], [1.0, float("nan"), 0.0, 0.0], [1e12, 0.0, 0.0, 0.0]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-161", ring(4), initial=initial, max_time=1.0)

    # a link k -> j is the element [j, k]; an undirected link counts both ways
    one_way = StaticGraph.from_edges(3, [0, 0], [1, 2], directed=True)
    assert interaction_pattern(one_way).toarray().tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0]]
    assert interaction_pattern(path(3)).toarray().tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    run = simulate("PM-161", one_way, initial=[1.0, 0.0, 0.0], max_time=3.0, seed=2, strength=0.7)
    assert list(run.events["affected"]) == [1, 2] and list(run.events["source"]) == [0, 0]
    assert list(run.node["affected_by"]) == [0, 1, 1] and list(run.node["affects"]) == [2, 0, 0]
    # species 0 decays alone; it drives the other two: x_j(t) = b_j0 t exp(-t)
    assert run.node["disturbance"][0] == pytest.approx(math.exp(-3.0))
    assert run.node["disturbance"][1:] == pytest.approx(run.events["strength"] * 3.0 * math.exp(-3.0))
    assert run.scalars["leading_eigenvalue"] == pytest.approx(-1.0) and run.scalars["stable"] == 1.0
    both = simulate("PM-161", path(3), max_time=1.0, seed=2)
    assert both.scalars["n_interactions"] == 4 and both.scalars["connectance"] == pytest.approx(4 / 6)
    assert np.unique(both.events["strength"]).size == 4  # two separate strengths per link

    again, other = simulate("PM-161", ring(6), max_time=5.0, seed=3), simulate("PM-161", ring(6), max_time=5.0, seed=4)
    first = simulate("PM-161", ring(6), max_time=5.0, seed=3)
    assert np.array_equal(first.node["disturbance"], again.node["disturbance"])
    assert not np.array_equal(first.node["disturbance"], other.node["disturbance"])
    assert list(first.series) == ["length", "log_length"]
    assert first.series["log_length"] == pytest.approx(np.log(first.series["length"]))

    # above 400 species the eigenvalues are left out of the summary
    big = simulate("PM-161", directed_random(450, 5.0, seed=1), max_time=2.0, strength=0.1)
    assert "leading_eigenvalue" not in big.scalars and "late_growth_rate" in big.scalars
    assert leading_eigenvalue(np.array([[-1.0, 2.0], [0.5, -1.0]])) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="one of"):
        draw_strengths(np.random.default_rng(1), 3, 1.0, "cauchy")

    for call, message in ((lambda: unde.analytic.may_critical_strength(0), "at least 1"),
                          (lambda: unde.analytic.may_critical_strength(10, 0.0), "connectance"),
                          (lambda: unde.analytic.may_complexity(-1.0, 10), "negative"),
                          (lambda: unde.analytic.may_equivalent_strength(-1.0, 0.5, 0.5), "negative"),
                          (lambda: unde.analytic.may_equivalent_strength(1.0, 0.5, 1.5), "connectance")):
        with pytest.raises(ValueError, match=message):
            call()


def test_work_of_a_run_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """However long the time limit, a run integrates a bounded number of pieces."""
    monkeypatch.setattr(e4_foodwebs, "MAX_PIECES", 30)
    alone = StaticGraph.from_edges(3, [], [], directed=True)
    # every recorded interval of 50 time units is cut into 10 pieces (the rate bound is 1)
    run = simulate("PM-161", alone, initial=[1.0, 2.0, 3.0], max_time=10000.0)
    assert run.stop_reason == "size-limit" and run.scalars["duration"] == pytest.approx(150.0)
    assert run.series["log_length"][-1] == pytest.approx(math.log(math.sqrt(14.0)) - 150.0)
    # with the real ceiling an ordinary run is far from it (one piece per recorded interval here)
    monkeypatch.undo()
    assert e4_foodwebs.MAX_PIECES >= 100 * 200
    short = simulate("PM-161", complete(4), max_time=10.0, seed=1, strength=0.2)
    assert short.stop_reason == "time-limit"
