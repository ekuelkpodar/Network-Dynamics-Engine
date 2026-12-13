"""The mutualistic community (PM-201), the SIWR epidemic (PM-267) and the
language competition (PM-175) through the web service, and their input checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines import ENGINES, engine_for
from unde.engines.e4_ecology import MAX_SPECIES, two_groups
from unde.engines.e4_ode import SYSTEMS
from unde.models import BLOCKED, get, implemented
from unde.spec import OdeRule
from unde.substrates import StaticGraph, complete, lattice, path, ring, star


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, which: str) -> str:
    args: dict[str, Any] = {"star": {"n": 9}, "lattice": {"shape": [4, 6], "periodic": True},
                            "path": {"n": 12}, "ring": {"n": 7}}[which]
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


_LANGUAGES = ["share_x", "share_y"]
_SIWR = ["susceptible", "infected", "water", "recovered"]
_SPECIES = ["plant_abundance", "animal_abundance", "plants_present", "animals_present"]

# model, network generator (or none), request fields, series expected, a bad parameter set and
# the message it must give, a scalar that must be positive
CASES: list[tuple[str, str, dict[str, Any], list[str], dict[str, Any], str, str]] = [
    ("PM-175", "", {"params": {}, "max_time": 60.0}, _LANGUAGES,
     {"status": 1.5}, "must be <= 1", "tipping_point"),
    ("PM-175", "", {"params": {"status": 0.6, "exponent": 0.8, "share_0": 0.1}, "max_time": 60.0}, _LANGUAGES,
     {"exponent": 0.0}, "must be greater than 0", "final_share_x"),
    ("PM-267", "", {"params": {}, "max_time": 56.0}, _SIWR,
     {"infected_0": 0.7, "recovered_0": 0.6}, "must not exceed 1", "final_size_predicted"),
    ("PM-267", "", {"params": {"birth_rate": 0.02, "water_0": 0.5, "infected_0": 0.0}, "max_time": 300.0}, _SIWR,
     {"recovery_rate": 0.0, "birth_rate": 0.0}, "must be greater than 0", "peak_infected"),
    ("PM-201", "star", {"params": {}, "max_time": 200.0}, _SPECIES,
     {"mutualism_spread": 0.5}, "must not exceed mutualism_plants", "species_present"),
    ("PM-201", "lattice", {"params": {"growth_spread": 0.0, "competition_spread": 0.0, "mutualism_spread": 0.0,
                                      "rho_plants": 0.05, "rho_animals": 0.05, "handling_plants": 0.0},
                           "max_time": 100.0}, _SPECIES,
     {"n_plants": 2.5}, "must be a whole number", "n_animals"),
    ("PM-201", "path", {"params": {"growth_animals": -0.1}, "max_time": 100.0}, _SPECIES,
     {"competition_spread": 0.3}, "must be smaller than competition_plants", "final_plant_abundance"),
]


@pytest.mark.parametrize(("model", "network", "fields", "series", "bad_params", "message", "scalar"), CASES,
                         ids=[f"{m}-{i}" for i, (m, *_rest) in enumerate(CASES)])
def test_batch16_ecology_model_through_the_service(client: TestClient, model: str, network: str,
                                                   fields: dict[str, Any], series: list[str],
                                                   bad_params: dict[str, Any], message: str,
                                                   scalar: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if network:
        body["network_id"] = _network(client, network)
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
    assert job["series_labels"] == series and job["time_label"] == "Time"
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


def test_service_refuses_a_network_that_is_not_two_sided(client: TestClient) -> None:
    body = {"model": "PM-201", "seed": 1, "max_time": 10.0}
    missing = client.post("/api/experiments/check", json=body).json()
    assert not missing["ok"]
    odd = {**body, "network_id": _network(client, "ring")}  # a ring of 7: no two groups
    refused = client.post("/api/experiments/check", json=odd).json()
    assert not refused["ok"] and "two-sided" in refused["errors"][0]
    assert client.post("/api/runs", json=odd).status_code != 200
    # the first two nodes of a path are linked: they cannot both be plants
    split = {**body, "network_id": _network(client, "path"), "params": {"n_plants": 2}}
    assert "same group" in client.post("/api/experiments/check", json=split).json()["errors"][0]
    # no handling time and strong mutualism: the run ends early and says why
    burst = {**body, "network_id": _network(client, "star"), "max_time": 100.0,
             "params": {"mutualism_plants": 3.0, "mutualism_animals": 3.0, "handling_plants": 0.0,
                        "handling_animals": 0.0}}
    checked = client.post("/api/experiments/check", json=burst).json()
    assert checked["ok"] and "size-limit" in " ".join(h["text"] for h in checked["hints"])
    started = client.post("/api/runs", json=burst)
    assert started.status_code == 200, started.text
    _init, _frames, done = _play(client, started.json()["id"])
    assert done["stop_reason"] == "size-limit" and done["scalars"]["duration"] < 100.0


@pytest.mark.parametrize(("model", "substrate"), [("PM-201", "static"), ("PM-267", "none"), ("PM-175", "none")])
def test_ecology_specs_are_complete(model: str, substrate: str) -> None:
    spec = get(model)
    assert spec in implemented() and model not in BLOCKED
    assert spec.engine == unde.load_registry().get(model).engine == "E4" and spec.substrates == (substrate,)
    engine = engine_for(spec.engine, spec.rule)
    assert engine is ENGINES["E4"] and engine.needs_max_time  # the engine's own rule kind, 'ode'
    assert isinstance(spec.rule, OdeRule) and spec.rule.system in SYSTEMS
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    assert spec.source.read == "full" and spec.source.registry_source == unde.load_registry().get(model).source
    graph = star(5) if substrate == "static" else None
    with pytest.raises(ValueError, match="max_time"):
        simulate(model, graph)
    if substrate == "none":
        with pytest.raises(ValueError, match="not verified on"):
            simulate(model, complete(3), max_time=1.0)
    text = str(unde.explain(model, graph) if graph is not None else unde.explain(model))
    assert "How it works" in text and "On this network" in text and "time limit" in text


def test_language_competition_inputs() -> None:
    for bad, message in (({"status": -0.1}, "status must be >= 0"),
                         ({"exponent": 0.0}, "exponent must be greater than 0"),
                         ({"rate": -1.0}, "rate must be >= 0"),
                         ({"share_0": 1.2}, "share_0 must be <= 1")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-175", max_time=1.0, **bad)
    for initial in ([0.2, 0.8], [1.5]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-175", initial=initial, max_time=1.0)
    given, default = simulate("PM-175", initial=[0.8], max_time=20.0), simulate("PM-175", max_time=20.0)
    assert np.array_equal(given.series["share_x"], default.series["share_x"])
    assert default.series["share_x"][0] == 0.8 and default.scalars["start_share_x"] == 0.8
    assert default.scalars["tipping_point"] == pytest.approx(unde.analytic.language_tipping_point(0.33, 1.31))
    # no status at all, or no switching: nothing to tip, nothing moves
    assert "tipping_point" not in simulate("PM-175", status=1.0, max_time=5.0).scalars
    assert np.all(simulate("PM-175", rate=0.0, max_time=5.0).series["share_x"] == 0.8)
    with pytest.raises(ValueError, match="a = 1"):
        unde.analytic.language_tipping_point(0.4, 1.0)
    with pytest.raises(ValueError, match="strictly between"):
        unde.analytic.language_tipping_point(1.0, 1.3)


def test_siwr_inputs() -> None:
    for bad, message in (({"person_rate": -1.0}, "person_rate must be >= 0"),
                         ({"decay_rate": -0.1}, "decay_rate must be >= 0"),
                         ({"infected_0": 1.5}, "infected_0 must be <= 1"),
                         ({"infected_0": 0.6, "recovered_0": 0.6}, "must not exceed 1"),
                         ({"recovery_rate": 0.0}, "must be greater than 0")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-267", max_time=1.0, **bad)
    for initial in ([0.9, 0.1], [0.9, 0.2, 0.0, 0.0], [1.1, -0.1, 0.0, 0.0]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-267", initial=initial, max_time=1.0)
    given = simulate("PM-267", initial=[0.99, 0.01, 0.0, 0.0], max_time=30.0)
    default = simulate("PM-267", max_time=30.0)
    for name in default.series:
        assert np.array_equal(given.series[name], default.series[name])
    assert list(default.series) == ["susceptible", "infected", "water", "recovered"]
    # a decay rate of 0: the water keeps its level and the prediction is left out
    still = simulate("PM-267", decay_rate=0.0, water_0=0.2, max_time=30.0)
    assert np.all(still.series["water"] == 0.2) and "final_size_predicted" not in still.scalars
    assert "final_size_predicted" not in simulate("PM-267", birth_rate=0.01, max_time=5.0).scalars
    assert unde.analytic.siwr_final_size(0.8) == 0.0
    with pytest.raises(ValueError, match="susceptible share"):
        unde.analytic.siwr_final_size(2.0, susceptible_0=0.0)


def test_mutualistic_network_inputs_and_groups() -> None:
    for bad, message in (({"n_plants": 1.5}, "n_plants must be a whole number"),
                         ({"n_plants": 8}, "n_plants must be smaller than the number of nodes"),
                         ({"rho_plants": 1.2}, "rho_plants must be <= 1"),
                         ({"mutualism_animals": -0.1}, "mutualism_animals must be >= 0"),
                         ({"mutualism_spread": 0.3}, "mutualism_spread must not exceed"),
                         ({"competition_spread": 1.0}, "competition_spread must be smaller"),
                         ({"rho_animals": 0.0}, "competition_spread must be smaller"),
                         ({"handling_plants": -1.0}, "handling_plants must be >= 0")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-201", star(8), max_time=1.0, **bad)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-201", max_time=1.0)
    with pytest.raises(ValueError, match="at most"):
        simulate("PM-201", path(MAX_SPECIES + 1), max_time=1.0)
    with pytest.raises(ValueError, match="no links"):
        simulate("PM-201", StaticGraph.from_edges(3, [], []), max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-201", star(4), initial=[0.1, 0.2], max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-201", star(4), initial=[0.1, 0.2, -0.3, 0.1], max_time=1.0)
    with pytest.raises(ValueError, match="initial values"):
        simulate("PM-201", star(4), initial=[0.1, 0.2, 2e9, 0.1], max_time=1.0)
    with pytest.raises(ValueError, match="must not be negative"):
        simulate("PM-201", StaticGraph.from_edges(2, [0], [1], [-1.0]), max_time=1.0)

    # the two groups found from the links
    assert list(two_groups(path(5), 0)) == [True, False, True, False, True]
    assert list(two_groups(star(4), 0)) == [True, False, False, False]
    assert two_groups(lattice([4, 4]), 0).sum() == 8 and two_groups(ring(6), 0).sum() == 3
    # two parts and a node without links: the lowest node of each part is a plant
    parts = StaticGraph.from_edges(6, [0, 3, 4], [1, 4, 5])
    assert list(two_groups(parts, 0)) == [True, False, True, True, False, True]
    for graph in (ring(5), complete(3)):
        with pytest.raises(ValueError, match="two-sided"):
            two_groups(graph, 0)
    with pytest.raises(ValueError, match="two-sided"):
        two_groups(path(4), 2)

    run = simulate("PM-201", star(6), max_time=50.0, seed=3)
    assert list(run.series) == ["plant_abundance", "animal_abundance", "plants_present", "animals_present"]
    assert list(run.node["animal"]) == [0, 1, 1, 1, 1, 1] and list(run.node["partners"]) == [5, 1, 1, 1, 1, 1]
    assert np.all((run.node["growth_rate"] >= 0.85) & (run.node["growth_rate"] <= 1.1))
    assert run.series["plant_abundance"][0] < 1.0 and run.series["animal_abundance"][0] < 5.0  # uniform (0, 1)
    again, other = simulate("PM-201", star(6), max_time=50.0, seed=3), simulate("PM-201", star(6), max_time=50.0, seed=4)
    assert np.array_equal(run.node["abundance"], again.node["abundance"])
    assert not np.array_equal(run.node["abundance"], other.node["abundance"])
    # animals that cannot live without plants (negative growth rate) die out when their plant is absent
    gone = simulate("PM-201", star(4), initial=[0.0, 0.5, 0.5, 0.5], max_time=400.0, growth_animals=-0.2,
                    growth_spread=0.0)
    assert gone.scalars["species_present"] == 0
    kept = simulate("PM-201", star(4), initial=[0.5, 0.5, 0.5, 0.5], max_time=400.0, growth_animals=-0.05,
                    growth_spread=0.0)
    assert kept.scalars["species_present"] == 4
