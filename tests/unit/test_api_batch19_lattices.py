"""The two morphogens that react in cells and diffuse between them (PM-032)
through the web service, their input checks, and the two models of the same
work package that are blocked (PM-060, PM-186)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde import simulate
from unde.api.app import create_app
from unde.engines.e4_ode import SYSTEMS
from unde.models import BLOCKED, get, implemented
from unde.substrates import ring
from unde.substrates.static import StaticGraph

MODEL = "PM-032"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.fixture(scope="module")
def cells(client: TestClient) -> str:
    made = client.post("/api/networks", json={"generator": "ring", "args": {"n": 12}})
    assert made.status_code == 200, made.text
    return str(made.json()["id"])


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


_SERIES = ["mean_X", "mean_Y", "spread_X", "spread_Y", "empty_cells", "max_rate", "gamma"]

# request fields, a bad parameter set and the message it must give, a scalar that must be positive
CASES: list[tuple[dict[str, Any], dict[str, Any], str, str]] = [
    ({"params": {}, "max_time": 120.0}, {"mu": -1.0}, "mu must be >= 0", "final_empty_cells"),
    ({"params": {"gamma_rate": 0.0, "gamma": 0.1}, "max_time": 60.0},
     {"gamma_rate": 0.01, "gamma_peak": -0.5}, "gamma_peak must not be below gamma_start",
     "final_spread_Y"),
    ({"params": {"reactions": "example-2", "mu": 0.25, "nu": 0.0625, "beta": 12.4}, "max_time": 40.0},
     {"beta": 16.5}, "only for beta below 16", "largest_spread_Y"),
    ({"params": {"reactions": "linear", "a": -2.2, "d": 1.3}, "max_time": 20.0},
     {"reactions": "cubic"}, "reactions must be one of", "final_mean_Y"),
]


@pytest.mark.parametrize(("fields", "bad_params", "message", "scalar"), CASES,
                         ids=[f"PM-032-{i}" for i in range(len(CASES))])
def test_batch19_lattices_model_through_the_service(client: TestClient, cells: str, fields: dict[str, Any],
                                                    bad_params: dict[str, Any], message: str,
                                                    scalar: str) -> None:
    detail = client.get(f"/api/models/{MODEL}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": MODEL, "seed": 5, "network_id": cells, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say whether the uniform state is stable"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])
    bad = client.post("/api/experiments/check",
                      json={**body, "params": {**body["params"], **bad_params}}).json()
    assert not bad["ok"] and message in " ".join(bad["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                             if k in ("model", "params", "network_id")})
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


def test_lattices_spec_is_complete() -> None:
    spec = get(MODEL)
    assert spec in implemented() and spec.name == "Turing reaction–diffusion (two morphogens)"
    assert spec.engine == unde.load_registry().get(MODEL).engine == "E4" and spec.substrates == ("static",)
    assert spec.rule.kind == "ode" and SYSTEMS["morphogens"].substrate == "static"
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin == "source" and p.default_reason
               for p in spec.params if p.name != "disturbance")
    assert spec.param("disturbance").default_origin == "chosen"
    assert spec.source.registry_source == unde.load_registry().get(MODEL).source and spec.source.read == "full"
    with pytest.raises(ValueError, match="max_time"):
        simulate(MODEL, ring(6))
    text = str(unde.explain(MODEL, ring(20)))
    assert "How it works" in text and "On this network" in text and "time limit" in text
    assert "case (d)" in text and "6.11 cells" in text  # at the top of the default ramp


@pytest.mark.parametrize("model", ["PM-060", "PM-186"])
def test_lattices_blocked_models(model: str) -> None:
    assert model in BLOCKED and "no substitute approved" in BLOCKED[model]
    assert all(spec.id != model for spec in implemented())
    with pytest.raises(KeyError):
        get(model)


def test_morphogens_inputs_and_outputs() -> None:
    six = ring(6)
    for bad, message in (({"mu": -0.1}, "mu must be >= 0"), ({"nu": -0.1}, "nu must be >= 0"),
                         ({"gamma": -1.5}, "gamma must be >= -1"),
                         ({"gamma_peak": -0.5}, "gamma_peak must not be below gamma_start"),
                         ({"gamma": 0.2}, "gamma_peak must not be below gamma$"),
                         ({"gamma_rate": -1.0}, "gamma_rate must be >= 0"),
                         ({"reactions": "example-2", "beta": 16.0}, "only for beta below 16"),
                         ({"h": -1.0}, "h must be >= 0"), ({"disturbance": -0.1}, "disturbance must be >= 0"),
                         ({"reactions": "example-3"}, "reactions")):
        with pytest.raises(ValueError, match=message):
            simulate(MODEL, six, max_time=1.0, **bad)
    with pytest.raises(ValueError, match="6 concentrations of X, then the 6 of Y"):
        simulate(MODEL, six, initial=[1.0] * 6, max_time=1.0)
    with pytest.raises(ValueError, match="must not be negative"):
        simulate(MODEL, six, initial=[1.0] * 11 + [-0.1], max_time=1.0)
    with pytest.raises(ValueError, match="undirected"):
        simulate(MODEL, StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), max_time=1.0)
    with pytest.raises(ValueError, match="at least two cells"):
        simulate(MODEL, StaticGraph.from_edges(1, [], []), max_time=1.0)

    a, again, other = (simulate(MODEL, six, max_time=20.0, seed=s) for s in (1, 1, 2))
    assert list(a.series) == _SERIES and a.stop_reason == "time-limit"
    for name in a.series:
        assert np.array_equal(a.series[name], again.series[name])
    assert not np.array_equal(a.node["X"], other.node["X"])  # another start
    assert set(a.node) == {"X", "Y"} and a.node["X"].shape == (6,)
    assert a.series["mean_X"][-1] == pytest.approx(a.node["X"].mean())
    assert a.series["spread_Y"][-1] == pytest.approx(np.ptp(a.node["Y"]))
    assert a.scalars["largest_spread_Y"] == a.series["spread_Y"].max()
    # the start: the uniform state for the first gamma, displaced by at most the disturbance
    h, k = unde.analytic.turing_homogeneous_state("example-1", gamma=-0.25)
    first = simulate(MODEL, six, max_time=1e-9, seed=4, disturbance=0.03)
    assert np.abs(first.node["X"] - h).max() <= 0.03 and np.abs(first.node["Y"] - k).max() <= 0.03
    assert first.series["spread_X"][0] > 0
    # no disturbance: the uniform state stays uniform and follows gamma (Y = 1 whatever gamma is)
    flat = simulate(MODEL, six, max_time=100.0, disturbance=0.0)
    assert flat.series["spread_Y"].max() < 1e-9 and flat.node["Y"] == pytest.approx(np.ones(6), abs=1e-6)
    assert flat.node["X"] == pytest.approx(np.ones(6), abs=1e-6) and flat.series["gamma"][-1] == 0.0
    # a constant gamma, and given values used as they are
    held = simulate(MODEL, six, max_time=5.0, gamma_rate=0.0, gamma=0.03, initial=[1.2] * 6 + [0.8] * 6)
    assert np.all(held.series["gamma"] == 0.03)
    assert held.series["mean_X"][0] == pytest.approx(1.2) and held.series["mean_Y"][0] == pytest.approx(0.8)
    # an edge weight multiplies the diffusion constants: two cells joined with weight 2 and
    # mu = 0.25 are two cells joined with weight 1 and mu = 0.5
    start = [1.3, 0.9, 1.1, 0.8]
    plain = simulate(MODEL, StaticGraph.from_edges(2, [0], [1]), max_time=3.0, initial=start,
                     gamma_rate=0.0, gamma=-0.2)
    heavy = simulate(MODEL, StaticGraph.from_edges(2, [0], [1], weights=[2.0]), max_time=3.0,
                     initial=start, gamma_rate=0.0, gamma=-0.2, mu=0.25, nu=0.125)
    assert heavy.node["X"] == pytest.approx(plain.node["X"], abs=1e-10)
    assert heavy.node["Y"] == pytest.approx(plain.node["Y"], abs=1e-10)


def test_morphogens_concentrations_never_go_below_zero() -> None:
    """The first example with a large gamma empties cells of Y; the linear
    system of the source's Sec. 4 empties one cell and then grows without bound."""
    run = simulate(MODEL, ring(20), max_time=300.0, seed=2, gamma_rate=0.0, gamma=0.3)
    assert run.scalars["final_empty_cells"] > 0 and run.node["Y"].min() == 0.0
    assert run.node["X"].min() > 0 and np.all(run.series["mean_Y"] > 0)
    two, xi = StaticGraph.from_edges(2, [0], [1]), 0.02
    blown = simulate(MODEL, two, max_time=60.0, initial=[1 + 3 * xi, 1 - 3 * xi, 1 + xi, 1 - xi],
                     reactions="linear", a=5.0, b=-6.0, c=6.0, d=-7.0, mu=0.5, nu=4.5)
    assert blown.stop_reason == "size-limit" and 0 < blown.scalars["duration"] < 60.0
    assert blown.t[-1] == blown.scalars["duration"] and blown.t.size < 201
    assert blown.node["X"][1] == 0.0 and blown.node["X"][0] >= 1e9
    assert np.all(np.isfinite(blown.node["X"])) and np.all(np.isfinite(blown.node["Y"]))


def test_morphogens_work_ceiling_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    from unde.engines import e4_lattices

    usual = simulate(MODEL, ring(10), max_time=100.0, seed=1)
    assert usual.stop_reason == "time-limit" and usual.scalars["cell_updates"] % 10 == 0
    assert 10 * 200 < usual.scalars["cell_updates"] < e4_lattices.MAX_WORK
    monkeypatch.setattr(e4_lattices, "MAX_WORK", usual.scalars["cell_updates"] // 2)
    cut = simulate(MODEL, ring(10), max_time=100.0, seed=1)
    assert cut.stop_reason == "size-limit" and 0 < cut.scalars["duration"] < 100.0
    assert cut.scalars["cell_updates"] >= e4_lattices.MAX_WORK
    assert cut.t[-1] == cut.scalars["duration"] and cut.t.size < 201


def test_morphogens_closed_forms() -> None:
    a = unde.analytic
    # gamma: constant without a rate; otherwise up to the peak, down to the final value
    assert a.turing_gamma(7.0, 0.1, -0.25, 0.0625, 0.0) == 0.1
    ramp = [a.turing_gamma(t, 0.0, -0.25, 0.0625, 2.0**-7) for t in (0.0, 16.0, 40.0, 44.0, 48.0, 500.0)]
    assert ramp == [-0.25, -0.125, 0.0625, 0.03125, 0.0, 0.0]
    slow = [a.turing_gamma(t, 0.003, -0.010, 0.003, 1e-5) for t in (0.0, 1000.0, 1300.0, 5000.0)]
    assert slow == pytest.approx([-0.010, 0.0, 0.003, 0.003])  # the source's 'slow cooking'
    with pytest.raises(ValueError, match="reactions must be one of"):
        a.turing_reaction_rates("cubic", 1.0, 1.0)
    with pytest.raises(ValueError, match="reactions must be one of"):
        a.turing_homogeneous_state("cubic")
    with pytest.raises(ValueError, match="at or below -57/55"):
        a.turing_homogeneous_state("example-1", gamma=-1.1)
    with pytest.raises(ValueError, match="b c < 0"):
        a.turing_chemical_wave(1.0, 1.0, 1.0, 1.0, 1.0, 0.5)
    with pytest.raises(ValueError, match="unequal diffusion constants"):
        a.turing_chemical_wave(-2.0, -1.5625, 2.0, 1.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="not both zero"):
        a.turing_case(-2.0, -1.5625, 2.0, 1.5, 0.0, 0.0)
    # the uniform state balances the reactions of both examples for any gamma or beta
    for gamma in (-0.5, -0.25, 0.0, 0.0625, 0.5):
        h, k = a.turing_homogeneous_state("example-1", gamma=gamma)
        assert a.turing_reaction_rates("example-1", h, k, gamma=gamma) == pytest.approx((0.0, 0.0), abs=1e-13)
        # the marginal rates are the derivatives of the rates
        rates, eps = a.turing_marginal_rates("example-1", gamma=gamma), 1e-6
        fx = [(p - m) / (2 * eps) for p, m in zip(
            a.turing_reaction_rates("example-1", h + eps, k, gamma=gamma),
            a.turing_reaction_rates("example-1", h - eps, k, gamma=gamma), strict=True)]
        fy = [(p - m) / (2 * eps) for p, m in zip(
            a.turing_reaction_rates("example-1", h, k + eps, gamma=gamma),
            a.turing_reaction_rates("example-1", h, k - eps, gamma=gamma), strict=True)]
        assert rates == pytest.approx((fx[0], fy[0], fx[1], fy[1]), abs=1e-8)
    assert a.turing_marginal_rates("linear", a=1.0, b=2.0, c=3.0, d=4.0) == (1.0, 2.0, 3.0, 4.0)
    assert a.turing_homogeneous_state("linear", h=2.0, k=3.0) == (2.0, 3.0)
    # with equal diffusion constants the uniform mode is the fastest: no waves
    assert a.turing_case(-2.0, -1.5625, 2.0, 1.5, 0.5, 0.5)[0] == "b"
    # the second morphogen the faster one: the roles are interchanged
    assert a.turing_case(1.5, 2.0, -1.5625, -2.0, 0.25, 0.5) == pytest.approx(
        a.turing_case(-2.0, -1.5625, 2.0, 1.5, 0.5, 0.25))
