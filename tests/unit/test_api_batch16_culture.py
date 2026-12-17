"""Three models through the web service: Axelrod's culture model (PM-050),
absolute-threshold contagion (PM-021) and Schelling's segregation model
(PM-113).  Catalogue entry, check before the run, explanation, a streamed
single run to its end, and a small ensemble."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e1_culture import FeatureCopyEngine
from unde.engines.e12_relocation import RelocationEngine
from unde.run.config import InitSpec


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _network(client: TestClient, generator: str = "lattice", **args: Any) -> str:
    args = args or {"shape": [6, 6], "periodic": False}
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


# model, request fields, time label, stop reason
CASES: list[tuple[str, dict[str, Any], str, str]] = [
    ("PM-050", {}, "Events per site", "absorbed"),
    ("PM-050", {"params": {"features": 3, "traits": 2}}, "Events per site", "absorbed"),
    ("PM-050", {"params": {"features": 5, "traits": 15}, "max_steps": 3}, "Events per site", "step-limit"),
    ("PM-021", {}, "Round", "absorbed"),
    ("PM-021", {"params": {"a": 1, "seeding": "node"}, "initial": {"mode": "nodes", "nodes": [0]}},
     "Round", "absorbed"),
    ("PM-021", {"params": {"a": 3}, "initial": {"mode": "random", "count": 2}}, "Round", "absorbed"),
    ("PM-113", {}, "Round", "absorbed"),
    ("PM-113", {"params": {"rows": 8, "columns": 9, "vacant": 0.25, "second_share": 0.3,
                           "min_like": [1, 1, 1, 1, 2, 2, 2, 2], "order": "centre"}}, "Round", "absorbed"),
    ("PM-113", {"params": {"order": "random"}, "max_steps": 1}, "Round", "step-limit"),
]


@pytest.mark.parametrize(("model", "fields", "label", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, fields: dict[str, Any], label: str,
                                   why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert info["time_label"] == label and info["single_start"] is False
    assert info["needs_max_time"] is False
    assert info["states"] == (["inactive", "active"] if model == "PM-021" else [])
    assert spec["substrates"] == (["none"] if model == "PM-113" else ["static"])
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["source"]["read"] == ("sections" if model == "PM-113" else "full")
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if model != "PM-113":
        body["network_id"] = _network(client)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert job["frame_kind"] == ("states" if model == "PM-021" else "series")
    assert n_frames > 0 and done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    params = fields.get("params", {})
    if model == "PM-050":
        assert job["series_labels"]
        assert scalars["n_sites"] == 36 and scalars["initial_regions"] <= 36
        assert 1 <= scalars["zones"] <= scalars["regions"] <= 36
        if why == "absorbed":
            assert scalars["stable"] == 1 and scalars["links_that_can_change"] == 0
            assert scalars["last_change_event"] <= scalars["events"]
            assert scalars["zones"] == scalars["regions"]  # stable: every zone is one region
        else:
            assert scalars["events"] == 3 * 36
    elif model == "PM-021":
        assert 1 <= scalars["cascade_size"] <= 36
        if params.get("a") == 1:
            assert scalars["cascade_size"] == 36  # a simple contagion reaches the whole grid
        if params.get("a") == 3:
            # on a grid with four neighbours two neighbouring seeds cannot be enough for three
            assert scalars["cascade_size"] < 36
    else:
        rows, cols = params.get("rows", 13), params.get("columns", 16)
        people = round((1 - params.get("vacant", 0.3)) * rows * cols)
        assert job["series_labels"]
        assert scalars["squares"] == rows * cols
        assert scalars["n_first"] + scalars["n_second"] == people
        assert scalars["n_second"] == round(params.get("second_share", 0.5) * people)
        assert scalars["individuals_that_moved"] <= scalars["moves"]
        if why == "absorbed":
            assert scalars["discontent"] == 0
            assert scalars["like_share"] > scalars["initial_like_share"]
        else:
            assert scalars["rounds_with_moves"] == 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"])

    net = _network(client)
    # the culture model and the contagion need a network; the board model takes none
    assert "network" in errors({"model": "PM-050"})
    assert "network" in errors({"model": "PM-021"})
    assert errors({"model": "PM-113", "network_id": net})
    # whole numbers of features and traits; no link weights
    assert errors({"model": "PM-050", "network_id": net, "params": {"features": 2.5}})
    assert errors({"model": "PM-050", "network_id": net, "params": {"traits": 0}})
    weighted = _upload(client, "0 1 2.0\n1 2 1.0\n2 0 0.5", weighted=True)
    heavy = client.post("/api/runs", json={"model": "PM-050", "network_id": weighted})
    assert heavy.status_code == 422 and "weights" in heavy.text
    # the threshold is a whole number of neighbours
    part = client.post("/api/runs", json={"model": "PM-021", "network_id": net, "params": {"a": 1.5}})
    assert part.status_code == 422 and "whole" in part.text
    assert errors({"model": "PM-021", "network_id": net, "params": {"a": 0}})
    assert "one of" in errors({"model": "PM-021", "network_id": net, "params": {"seeding": "all"}})
    # the board: a table of eight wishes that can be met, a board of bounded size, a known order
    assert "eight" in errors({"model": "PM-113", "params": {"min_like": [1, 1, 2]}})
    assert "eight" in errors({"model": "PM-113", "params": {"min_like": [2, 1, 2, 2, 3, 3, 4, 4]}})
    assert "limited" in errors({"model": "PM-113", "params": {"rows": 1000, "columns": 1000}})
    assert "one of" in errors({"model": "PM-113", "params": {"order": "spiral"}})
    assert errors({"model": "PM-113", "params": {"vacant": 1.0}})


def test_rules_are_dispatched_to_their_engines() -> None:
    culture, contagion, board = (unde.models.get(m) for m in ("PM-050", "PM-021", "PM-113"))
    assert isinstance(engine_for("E1", culture.rule), FeatureCopyEngine)
    assert engine_for("E1", culture.rule) is RULE_ENGINES["E1", "feature-copy"]
    assert isinstance(engine_for("E12", board.rule), RelocationEngine)
    # the contagion is a setting of the existing activation rule and runs on the main E2 engine
    assert contagion.rule.kind == "activation" and engine_for("E2", contagion.rule) is ENGINES["E2"]
    assert contagion.rule.threshold_counts and not unde.models.get("PM-020").rule.threshold_counts
    for spec in (culture, contagion, board):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert unde.explain(spec.id)


def test_explanations_name_the_rule_and_the_exact_hints() -> None:
    told = unde.explain("PM-050", unde.graphs.lattice([10, 10], periodic=False))
    assert told.steps and told.watch
    assert any("0.4095" in str(t) for t in told.thresholds)  # 1 - 0.9^5
    assert any("3.2" in str(t) for t in told.thresholds)  # the cell of Table 2
    ring = unde.explain("PM-021", unde.graphs.ring(30))
    assert any("cannot travel" in str(t) for t in ring.thresholds)  # a = 2 on a ring of degree 2
    star = unde.explain("PM-021", unde.graphs.star(30))
    assert any("29 of the 30 nodes" in str(t) for t in star.thresholds)
    assert any("number counts" in s for s in ring.steps)
    board = unde.explain("PM-113")
    assert any("208 squares" in str(t) for t in board.thresholds)
    assert any("nearest vacant square" in s for s in board.steps)
    # the earlier threshold model keeps its own text
    assert not any("number counts" in s for s in unde.explain("PM-020").steps)


def test_runs_are_reproducible_and_keep_their_totals() -> None:
    g = unde.graphs.lattice([8, 8], periodic=False)
    a = unde.simulate("PM-050", g, seed=4)
    b = unde.simulate("PM-050", g, seed=4)
    assert a.scalars == b.scalars and np.array_equal(a.node["region"], b.node["region"])
    assert a.scalars["regions"] == len(set(a.node["region"].tolist()))
    start = [float(v) for v in np.random.default_rng(0).integers(0, 3, 64 * 5)]
    c = unde.simulate("PM-050", g, seed=4, traits=3, initial=InitSpec(mode="values", values=start), max_steps=1)
    assert c.scalars["events"] == 64
    with pytest.raises(ValueError, match="initial values"):
        unde.simulate("PM-050", g, seed=4, traits=3, initial=InitSpec(mode="values", values=[9.0] * 320))
    d = unde.simulate("PM-113", seed=4)
    e = unde.simulate("PM-113", seed=4)
    assert d.scalars == e.scalars and np.array_equal(d.node["final_board"], e.node["final_board"])
    assert sorted(d.node["final_board"].tolist()) == sorted(d.node["initial_board"].tolist())
    with pytest.raises(ValueError, match="initial values"):
        unde.simulate("PM-113", seed=4, initial=InitSpec(mode="values", values=[3.0] * 208))
    # a board without vacant squares: nobody can move
    full = unde.simulate("PM-113", seed=1, vacant=0.0)
    assert full.scalars["moves"] == 0 and full.stop_reason == "absorbed"
    f = unde.simulate("PM-021", g, seed=4)
    h = unde.simulate("PM-021", g, seed=4)
    assert f.scalars == h.scalars
    # on the grid with four neighbours a node and its neighbours (five nodes) cannot pass a = 2 on
    lone = unde.simulate("PM-021", g, a=3, initial=[27], seed=1)
    assert lone.scalars["cascade_size"] == 5
