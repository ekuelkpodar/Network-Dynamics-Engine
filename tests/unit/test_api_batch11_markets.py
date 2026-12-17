"""Three market models through the web service: overlapping-portfolio
contagion (PM-136), product-space diffusion (PM-226) and the log-periodic
power law (PM-192).  Catalogue entry, check before the run, explanation, a
streamed single run to its end, and a small ensemble; then what the models
refuse."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from unde import analytic, simulate
from unde.api.app import create_app
from unde.engines.e2_portfolio import holdings
from unde.substrates import bank_asset_random, erdos_renyi
from unde.substrates.static import StaticGraph


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _upload(client: TestClient, text: str, directed: bool = False, weighted: bool = False) -> str:
    r = client.post("/api/networks/upload", json={"text": text, "directed": directed, "weighted": weighted})
    assert r.status_code == 200, r.text
    return str(r.json()["id"])


def _banks(client: TestClient) -> str:
    r = client.post("/api/networks", json={"generator": "bank_asset_random", "seed": 3,
                                           "args": {"banks": 300, "assets": 300, "mean_bank_degree": 4}})
    assert r.status_code == 200, r.text
    assert r.json()["n_nodes"] == 600
    return str(r.json()["id"])


def _products(client: TestClient) -> str:
    """Forty products on a ring with proximities 0.9 and 0.3 in turn, and a few chords."""
    rng = np.random.default_rng(1)
    lines = [f"{i} {(i + 1) % 40} {0.3 if i % 10 == 9 else 0.9}" for i in range(40)]
    lines += [f"{i} {i + 20} {rng.uniform(0.1, 0.5):.3f}" for i in range(0, 20, 4)]
    return _upload(client, "\n".join(lines), weighted=True)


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


# model, network, request fields, time label, substrates, whether a time limit is needed
CASES: list[tuple[str, str, dict[str, Any], str, list[str], bool]] = [
    ("PM-136", "banks", {}, "Round", ["static"], False),
    ("PM-136", "banks", {"params": {"shock_side": "bank", "market_impact": 1.0, "leverage": 15},
                         "initial": {"mode": "random", "count": 2}}, "Round", ["static"], False),
    ("PM-226", "products", {"initial": {"mode": "nodes", "nodes": [3]}}, "Round", ["static"], False),
    ("PM-226", "products", {"params": {"proximity_threshold": 0.2}, "max_steps": 100}, "Round", ["static"],
     False),
    ("PM-192", "", {"max_time": 2.2}, "Time", ["none"], True),
    ("PM-192", "", {"params": {"oscillation_amplitude": 0.0, "omega": 0.0}, "max_time": 1.5,
                    "initial": {"mode": "values", "values": [100.0]}}, "Time", ["none"], True),
]


@pytest.mark.parametrize(("model", "network", "fields", "label", "substrates", "needs_time"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_batch11_markets_model_through_the_service(client: TestClient, model: str, network: str,
                                                   fields: dict[str, Any], label: str,
                                                   substrates: list[str], needs_time: bool) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == label and spec["rule"]["needs_max_time"] is needs_time
    assert spec["source"]["implemented_from"] and spec["source"]["read"] == "full"
    assert not spec["source"]["substitute"] and spec["substrates"] == substrates
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"]
               and p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    if network:
        body["network_id"] = _banks(client) if network == "banks" else _products(client)
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    if needs_time:
        no_limit = client.post("/api/experiments/check",
                               json={k: v for k, v in body.items() if k != "max_time"}).json()
        assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])

    told = client.post("/api/explain", json={k: v for k, v in body.items()
                                            if k in ("model", "network_id", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert n_frames > 0 and done["stop_reason"] and done["scalars"] and done["result_id"]
    scalars = done["scalars"]
    if model == "PM-136":
        assert done["stop_reason"] == "absorbed"
        assert scalars["n_banks"] == 300 and scalars["n_assets"] == 300
        assert 0 <= scalars["n_failed"] <= 300 and 0 < scalars["lowest_price"] <= 1
        assert scalars["global_cascade"] == (scalars["n_failed"] > 15)
    if model == "PM-226":
        if "max_steps" in fields:   # every product is within reach at 0.2
            assert done["stop_reason"] == "absorbed" and scalars["cascade_size"] == 40
        else:                       # products 0 to 9 are joined by 0.9; 9-10 and 39-0 are 0.3
            assert done["stop_reason"] == "absorbed" and scalars["cascade_size"] == 10
    if model == "PM-192":
        assert done["stop_reason"] == "time-limit" and n_frames == 200
        if "params" in fields:
            assert scalars["peaks_recorded"] == 0 and scalars["lowest_rate"] > 0
        else:
            assert scalars["scaling_ratio"] == pytest.approx(math.exp(2 * math.pi / 7.4))
            assert scalars["end_date"] == pytest.approx(87.7)

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_the_service_reports_what_the_market_models_cannot_run(client: TestClient) -> None:
    def errors(body: dict[str, Any]) -> str:
        out = client.post("/api/experiments/check", json=body).json()
        assert not out["ok"], out
        return " ".join(out["errors"]).lower()

    plain = _upload(client, "0 1\n1 2\n2 0")
    banks = _banks(client)
    # portfolios: a directed bank-to-asset network
    assert "directed" in errors({"model": "PM-136", "network_id": plain})
    chain = _upload(client, "0 1\n1 2", directed=True)
    assert "not both" in errors({"model": "PM-136", "network_id": chain})
    assert "leverage" in errors({"model": "PM-136", "network_id": banks, "params": {"leverage": 0}})
    assert "banks" in errors({"model": "PM-136", "network_id": banks, "params": {"banks": 600}})
    # product space: proximities are the link weights
    assert "weight" in errors({"model": "PM-226", "network_id": plain})
    # log-periodic: no network, an exponent in range, an end before the critical time
    assert "exponent" in errors({"model": "PM-192", "max_time": 1, "params": {"exponent": 1.2}})
    assert "critical_time" in errors({"model": "PM-192", "max_time": 1, "params": {"start_time": 90}})
    assert "critical time" in errors({"model": "PM-192", "max_time": 2.5})
    listed = {g["name"] for g in client.get("/api/generators").json()}
    assert "bank_asset_random" in listed


def test_two_sided_network_and_holdings() -> None:
    g = bank_asset_random(50, 80, 4.0, seed=1)
    assert g.n_nodes == 130 and g.directed and g.weights is None
    src = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    assert src.max() < 50 and g.indices.min() >= 50
    assert g.n_edges / 50 == pytest.approx(4.0, abs=1.0)
    same = bank_asset_random(50, 80, 4.0, seed=1)
    assert np.array_equal(g.indices, same.indices)
    q, is_bank = holdings(g)
    assert is_bank.sum() == 50 and q.shape == (130, 130)   # banks with nothing held stay banks
    assert q.sum(axis=1)[np.diff(g.indptr) > 0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="at least one bank"):
        bank_asset_random(0, 5, 1.0)
    with pytest.raises(ValueError, match="mean_bank_degree"):
        bank_asset_random(5, 5, 6.0)

    # an uploaded network: banks are the nodes that hold something, unless told otherwise
    up = StaticGraph.from_edges(5, [0, 0, 1], [3, 4, 4], directed=True)
    _, is_bank = holdings(up)
    assert np.array_equal(is_bank, [True, True, False, False, False])
    _, is_bank = holdings(up, banks=3)
    assert np.array_equal(is_bank, [True, True, True, False, False])
    with pytest.raises(ValueError, match="banks must lie"):
        holdings(up, banks=5)
    with pytest.raises(ValueError, match="every arrow"):
        holdings(up, banks=1)
    with pytest.raises(ValueError, match="directed"):
        holdings(erdos_renyi(20, 3.0, seed=1))
    with pytest.raises(ValueError, match="positive"):
        holdings(StaticGraph.from_edges(3, [0, 0], [1, 2], [1.0, -1.0], directed=True))
    with pytest.raises(ValueError, match="no bank"):
        holdings(StaticGraph.from_edges(3, [], [], directed=True))
    with pytest.raises(ValueError, match="more initial nodes"):
        simulate("PM-136", up, initial=4)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-136", up, banks=1.5)


def test_market_models_refuse_bad_input_and_repeat_by_seed() -> None:
    g = bank_asset_random(400, 400, 4.0, seed=2)
    a, b = simulate("PM-136", g, seed=7), simulate("PM-136", g, seed=7)
    assert np.array_equal(a.node["final_state"], b.node["final_state"])
    shares = {simulate("PM-136", bank_asset_random(400, 400, 1.2, seed=2), seed=s).scalars["n_failed"] for s in range(12)}
    assert len(shares) > 1   # which asset is hit matters
    # a shock to a named asset; a bank named when the shock is to banks
    hit = int(np.flatnonzero(np.bincount(g.indices, minlength=g.n_nodes) > 0)[0])
    r = simulate("PM-136", g, initial=[hit])
    assert r.node["price"][hit] <= 0.65 + 1e-12
    # named nodes may be of either kind: a named bank fails, a named asset loses value
    r = simulate("PM-136", g, initial=[0, hit])
    assert r.node["failed_at"][0] == 0 and r.node["price"][hit] <= 0.65 + 1e-12

    with pytest.raises(ValueError, match="weight"):
        simulate("PM-226", erdos_renyi(30, 3.0, seed=1))
    with pytest.raises(ValueError, match="exponent"):
        simulate("PM-192", max_time=1.0, exponent=0.0)
    with pytest.raises(ValueError, match="critical_time"):
        simulate("PM-192", max_time=1.0, critical_time=80.0)
    with pytest.raises(ValueError, match="critical time"):
        simulate("PM-192", max_time=2.24)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-192")
    with pytest.raises(ValueError, match="one number"):
        simulate("PM-192", max_time=1.0, initial=[1.0, 2.0])


def test_market_formulas() -> None:
    # Eq. 18 of the portfolio paper: leverage 20, impact 1.0536, 4 assets per bank:
    # l* = largest l below 1.0536 / ln(20 / 16) = 4.72, so 4
    assert analytic.portfolio_largest_fatal_overlap(4, 20.0, 1.0536) == 4
    assert analytic.portfolio_contagion_onset(4.0) == 0.5
    assert analytic.portfolio_branching_number(1, 1.0, 20.0, 1.0536) == 0.0
    with pytest.raises(ValueError):
        analytic.portfolio_largest_fatal_overlap(0, 20.0, 1.0)
    with pytest.raises(ValueError):
        analytic.portfolio_contagion_onset(0.0)
    with pytest.raises(ValueError):
        analytic.portfolio_branching_number(3, 0.0, 20.0, 1.0)
    with pytest.raises(ValueError, match="table"):
        analytic.product_proximity(np.ones(3))
    with pytest.raises(ValueError, match="square"):
        analytic.product_density(np.ones((2, 3)), [1, 0])
    with pytest.raises(ValueError, match="before the critical time"):
        analytic.log_periodic_level(2.0, 1.0, -1.0, 0.1, 1.0, 0.5, 6.0, 0.0)
    with pytest.raises(ValueError, match="before the critical time"):
        analytic.log_periodic_rate(2.0, -1.0, 0.1, 1.0, 0.5, 6.0, 0.0)
    with pytest.raises(ValueError, match="omega"):
        analytic.log_periodic_scaling_ratio(0.0)
    with pytest.raises(ValueError, match="crash_size"):
        analytic.log_periodic_hazard_constants(-1.0, 0.1, 0.5, 6.0, 0.0, 1.0)
