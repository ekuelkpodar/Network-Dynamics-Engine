"""The public goods game on networks (PM-115) through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble; and the two models of the package that are
blocked (PM-055, PM-302)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_groupgame import GroupGameEngine
from unde.models.catalogue import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str = "barabasi_albert") -> str:
    args = {"n": 60, "m": 2} if generator == "barabasi_albert" else {"n": 60, "k": 4}
    r = client.post("/api/networks", json={"generator": generator, "args": args, "seed": 3})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _upload(client: TestClient, text: str, directed: bool = False, weighted: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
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


# request fields, network generator, stop reason
CASES: list[tuple[dict[str, Any], str, str]] = [
    ({"initial": {"mode": "random", "count": 30}, "max_steps": 5}, "barabasi_albert", "step-limit"),
    ({"params": {"r": 4.5, "contribution": "per-game", "normalisation": "population"},
      "initial": {"mode": "random", "count": 30}, "max_steps": 25}, "barabasi_albert", "step-limit"),
    ({"params": {"r": 0.5}, "initial": {"mode": "nodes", "nodes": [0, 7, 9]}}, "random_regular", "absorbed"),
    ({"params": {"r": 60.0, "contribution": "per-game"}, "initial": {"mode": "random", "count": 30}},
     "random_regular", "absorbed"),
]


@pytest.mark.parametrize(("fields", "generator", "why"), CASES, ids=[f"PM-115-{i}" for i in range(len(CASES))])
def test_model_through_the_service(client: TestClient, fields: dict[str, Any], generator: str, why: str) -> None:
    detail = client.get("/api/models/PM-115")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == "Generations" and info["single_start"] is False
    assert info["needs_max_time"] is False
    assert info["states"] == ["defector", "cooperator"]
    assert spec["substrates"] == ["static"]
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body: dict[str, Any] = {"model": "PM-115", "seed": 5, "network_id": _network(client, generator), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Generations"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"] == "states"
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    start = fields["initial"]
    assert scalars["n_nodes"] == 60
    assert scalars["final_cooperator"] + scalars["final_defector"] == 60
    assert scalars["initial_cooperators"] == (len(start["nodes"]) if start["mode"] == "nodes" else start["count"])
    assert scalars["cooperator_fraction"] == scalars["final_cooperator"] / 60
    assert 0.0 <= scalars["average_cooperator_fraction"] <= 1.0
    assert scalars["renormalised_factor"] == pytest.approx(params.get("r", 1.7) / (scalars["mean_degree"] + 1))
    if why == "step-limit":
        assert scalars["generations"] == fields["max_steps"]
    elif params["r"] < 1.0:
        # every unit paid returns less than one unit in all: cooperators only lose
        assert scalars["all_defect"] == 1 and scalars["total_payoff"] == 0.0
    else:
        # r far above every group size: cooperators earn more than any defector next to them
        assert scalars["all_cooperate"] == 1
        assert scalars["total_payoff"] == pytest.approx((params["r"] - 1.0) * (60 + 2 * 120))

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

    net = _network(client)
    assert "network" in errors({"model": "PM-115"})
    directed = _upload(client, "0 1\n1 2\n2 0\n0 2", directed=True)
    assert "undirected" in errors({"model": "PM-115", "network_id": directed})
    assert "one of" in errors({"model": "PM-115", "network_id": net, "params": {"contribution": "none"}})
    assert "one of" in errors({"model": "PM-115", "network_id": net, "params": {"normalisation": "global"}})
    assert errors({"model": "PM-115", "network_id": net, "params": {"c": 0.0}})
    assert errors({"model": "PM-115", "network_id": net, "params": {"r": -1.0}})
    # link weights are accepted and ignored
    weighted = _upload(client, "0 1 2.0\n1 2 0.5\n2 3 1.5\n3 0 1.0", weighted=True)
    assert client.post("/api/experiments/check", json={"model": "PM-115", "network_id": weighted}).json()["ok"]


def test_rule_is_dispatched_and_blocked_models_are_listed() -> None:
    spec = unde.models.get("PM-115")
    assert isinstance(engine_for("E1", spec.rule), GroupGameEngine)
    assert engine_for("E1", spec.rule) is RULE_ENGINES["E1", "group-game-imitation"]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert unde.explain(spec.id)
    for blocked in ("PM-055", "PM-302"):
        assert blocked in BLOCKED and "REGISTRY_ISSUES 19.B" in BLOCKED[blocked]
        with pytest.raises(KeyError):
            unde.models.get(blocked)


def test_explanation_names_the_rule_and_the_exact_hints() -> None:
    g = unde.graphs.random_regular(60, 4, seed=3)
    told = unde.explain("PM-115", g)
    assert told.steps and told.watch and told.thresholds
    assert any("0.34" in t for t in told.thresholds)  # η = 1.7 / 5
    assert any("same degree" in t for t in told.thresholds)
    assert any("step limit" in s and "No time limit" in s for s in told.steps)
    star = unde.explain("PM-115", unde.graphs.star(10))
    assert any("2.5" in t for t in star.thresholds)  # 2 / (1 - 2 / 10)
    assert star.thresholds != told.thresholds


def test_runs_are_reproducible_and_ensembles_equal_single_runs() -> None:
    g = unde.graphs.barabasi_albert(80, 2, seed=1)
    kwargs: dict[str, Any] = {"seed": 4, "max_steps": 30, "params": {"r": 2.5},
                              "initial": {"mode": "random", "count": 40}}
    a = unde.simulate("PM-115", g, **kwargs)
    b = unde.simulate("PM-115", g, **kwargs)
    assert np.array_equal(a.node["final_state"], b.node["final_state"])
    assert np.array_equal(a.node["payoff"], b.node["payoff"])
    assert a.scalars == b.scalars
    assert a.scalars["final_cooperator"] == int(a.node["final_state"].sum())
    assert a.scalars["total_payoff"] == pytest.approx(float(a.node["payoff"].sum()))
    # the recorded series is the count of each strategy, generation by generation
    assert np.all(a.series["cooperator"] + a.series["defector"] == 80)
    assert a.series["cooperator"][0] == 40 and a.series["cooperator"][-1] == a.scalars["final_cooperator"]
