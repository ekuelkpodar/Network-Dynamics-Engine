"""Three models of networks in economics through the web service: the
connections model of network formation (PM-271), the job-contact network
(PM-317) and the rate-control fluid model (PM-200, both of its algorithms).
Catalogue entry, check before the run, explanation, a streamed single run,
and a small ensemble; then what the models refuse."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from unde import analytic, simulate
from unde.api.app import create_app
from unde.substrates import complete, erdos_renyi, ring
from unde.substrates.static import StaticGraph


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _upload(client: TestClient, text: str, directed: bool = False, weighted: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _ring(client: TestClient, n: int) -> str:
    return _upload(client, "\n".join(f"{i} {(i + 1) % n}" for i in range(n)))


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


# model, nodes of the ring it runs on, request fields, time label, source read, time limit needed
CASES: list[tuple[str, int, dict[str, Any], str, str, bool]] = [
    ("PM-271", 6, {"params": {"cost": 0.5}}, "Step", "sections", False),
    ("PM-271", 6, {"params": {"cost": 0.05, "order": "random"}}, "Step", "sections", False),
    ("PM-317", 8, {}, "Period", "sections", False),
    ("PM-317", 8, {"params": {"start": "chosen-employed"}, "initial": {"mode": "nodes", "nodes": [0, 3]},
                   "max_steps": 400}, "Period", "sections", False),
    ("PM-200", 8, {"max_time": 600000.0}, "Time", "full", True),
    ("PM-200", 8, {"variant": "dual", "max_time": 3000.0}, "Time", "full", True),
]


@pytest.mark.parametrize(("model", "nodes", "fields", "label", "read", "needs_time"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_batch15_markets_model_through_the_service(client: TestClient, model: str, nodes: int,
                                                   fields: dict[str, Any], label: str, read: str,
                                                   needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    info = spec["variants"][fields["variant"]] if "variant" in fields else spec["rule"]
    assert info["time_label"] == label and info["needs_max_time"] is needs_time
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == read
    assert not spec["source"]["substitute"] and spec["substrates"] == ["static"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"]
               and p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, "network_id": _ring(client, nodes), **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    if needs_time:
        no_limit = client.post("/api/experiments/check",
                               json={k: v for k, v in body.items() if k != "max_time"}).json()
        assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params", "variant")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]
    if needs_time:
        assert any("needs a time limit" in step for step in told.json()["steps"])

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-271":
        assert done["stop_reason"] == "absorbed" and scalars["pairwise_stable"] == 1
        if fields["params"]["cost"] == 0.05:   # below delta - delta^2: only the complete network is stable
            assert scalars["is_complete"] == 1 and scalars["links"] == 15 and scalars["links_cut"] == 0
        else:                                  # the circle of six loses one link and is then stable
            assert scalars["links"] == 5 and scalars["links_cut"] == 1 and scalars["links_added"] == 0
            assert scalars["total_value"] == pytest.approx(18.65938)
    if model == "PM-317":
        periods = fields.get("max_steps", 100)
        assert done["stop_reason"] == "step-limit" and scalars["periods"] == periods
        assert scalars["initially_employed"] == (2 if "initial" in fields else 8)
        assert 0 <= scalars["mean_unemployment_rate"] <= 1 and 0 <= scalars["final_employed"] <= 8
    if model == "PM-200":
        assert done["stop_reason"] == "time-limit" and n_frames == 200
        assert scalars["n_routes"] == 4 and scalars["n_resources"] == 4
        assert scalars["objective_never_fell"] == 1 and scalars["objective_gain"] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_batch15_market_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"]).lower()

    triangle = _upload(client, "0 1\n1 2\n2 0")
    weighted = _upload(client, "0 1 0.5\n1 2 2.0", weighted=True)
    arrows = _upload(client, "0 1\n1 2", directed=True)
    eight = _ring(client, 8)
    # rate control: every link joins a route to a resource
    assert "route" in errors({"model": "PM-200", "network_id": triangle, "max_time": 10})
    assert "undirected" in errors({"model": "PM-200", "network_id": arrows, "max_time": 10})
    assert "route" in errors({"model": "PM-200", "network_id": eight, "max_time": 10, "params": {"resources": 3}})
    assert "time limit" in errors({"model": "PM-200", "network_id": eight})
    # job contacts and link formation: plain undirected networks
    for model in ("PM-317", "PM-271"):
        assert "weight" in errors({"model": model, "network_id": weighted})
        assert "undirected" in errors({"model": model, "network_id": arrows})
    assert "arrival" in errors({"model": "PM-317", "network_id": eight, "params": {"arrival": 1.5}})
    assert "delta" in errors({"model": "PM-271", "network_id": eight, "params": {"delta": 1.0}})


def test_batch15_market_models_refuse_bad_input_and_repeat_by_seed() -> None:
    g = erdos_renyi(40, 3.0, seed=2)
    a, b = simulate("PM-317", g, seed=7, max_steps=300), simulate("PM-317", g, seed=7, max_steps=300)
    assert np.array_equal(a.series["unemployed"], b.series["unemployed"])
    assert not np.array_equal(a.series["unemployed"], simulate("PM-317", g, seed=8, max_steps=300).series["unemployed"])
    a, b = (simulate("PM-271", g, seed=7, order="random", cost=0.5, max_steps=3000) for _ in range(2))
    assert np.array_equal(a.series["links"], b.series["links"])
    # all unemployed, nobody hears of a job: nothing ever happens; certain news, no breakups: all hired at once
    r = simulate("PM-317", g, arrival=0.0, start="all-unemployed", max_steps=5)
    assert r.scalars["final_employed"] == 0
    r = simulate("PM-317", g, arrival=1.0, breakup=0.0, start="all-unemployed", max_steps=1)
    assert r.scalars["final_employed"] == 40
    # the step limit ends a formation run that has not come to rest, and the run says so
    r = simulate("PM-271", complete(12), cost=0.5, max_steps=3)
    assert r.stop_reason == "step-limit" and r.scalars["pairwise_stable"] == 0

    with pytest.raises(ValueError, match="weight"):
        simulate("PM-317", StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, 2.0]))
    with pytest.raises(ValueError, match="weight"):
        simulate("PM-271", StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, 2.0]))
    with pytest.raises(ValueError, match="at most 500"):
        simulate("PM-271", ring(501))
    with pytest.raises(ValueError, match="delta"):
        simulate("PM-271", ring(6), delta=0.0)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-200", ring(8))
    with pytest.raises(ValueError, match="route"):
        simulate("PM-200", ring(7), max_time=10.0)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-200", ring(8), max_time=10.0, gain=0.0)
    with pytest.raises(ValueError, match="one positive number per route"):
        simulate("PM-200", ring(8), max_time=10.0, initial=[1.0, 1.0])
    # the two algorithms rest at the points the equations give
    primal = simulate("PM-200", ring(8), max_time=600000.0)
    incidence, resources, routes = analytic.rate_control_incidence(ring(8))
    assert list(resources) == [0, 2, 4, 6] and list(routes) == [1, 3, 5, 7]
    rest = analytic.rate_control_equilibrium(incidence, 0.0002, kind="threshold", threshold=128, slot=50)
    assert primal.node["rate"][routes] == pytest.approx(rest[0], rel=1e-6)
    assert primal.scalars["objective_never_fell"] == 1
