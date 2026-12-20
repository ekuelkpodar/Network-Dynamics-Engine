"""The web service, exercised through its HTTP and WebSocket interface."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import unde
from unde.api import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def _arr(obj: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(obj["b64"]), dtype="<" + np.dtype(obj["dtype"]).str[1:])


def _network(client: TestClient, **args: Any) -> dict[str, Any]:
    body = {"generator": "erdos_renyi", "args": {"n": 1000, "mean_degree": 8, **args}, "seed": 3}
    r = client.post("/api/networks", json=body)
    assert r.status_code == 200, r.text
    return r.json()  # type: ignore[no-any-return]


def test_catalogue_lists_all_models_with_states(client: TestClient) -> None:
    meta = client.get("/api/meta").json()
    assert meta["n_models"] == 579 and len(meta["engines"]) == 13
    rows = client.get("/api/models").json()
    assert len(rows) == 579
    by_state: dict[str, int] = {}
    for r in rows:
        by_state[r["state"]] = by_state.get(r["state"], 0) + 1
    assert by_state == meta["state_counts"]
    # Rows PM-001 to PM-323 are all implemented or blocked; the 256 rows added on
    # 2026-12-17 (PM-324 to PM-579) start out not started; batches B01-B11 blocked most of the rest.
    assert by_state["blocked"] == 187
    assert by_state.get("not started", 0) == sum(1 for r in rows if int(r["id"][3:]) > 323
                                                 and r["state"] == "not started")
    assert all(r["state"] != "not started" for r in rows if int(r["id"][3:]) <= 323)
    assert len(client.get("/api/glossary").json()) == 155


def test_model_detail(client: TestClient) -> None:
    sir = client.get("/api/models/PM-003").json()
    assert sir["spec"]["source"]["substitute"] is True
    assert {p["name"] for p in sir["spec"]["params"]} == {"beta", "gamma"}
    beta = next(p for p in sir["spec"]["params"] if p["name"] == "beta")
    assert beta["default"] is None and beta["default_origin"] == "none"
    assert all(v["outcome"] in {"passed", "failed", "skipped", "not run"}
               for v in sir["spec"]["verification"])
    voter = client.get("/api/models/PM-045").json()
    assert voter["spec"] is None and voter["state"] == "blocked" and voter["blocked_reason"]
    listed = client.get("/api/models").json()
    # A row added in the 2026-12-17 expansion and not built yet: no spec, and a reason.
    waiting = [m for m in listed if m["state"] == "not started"]
    if waiting:
        row = client.get(f"/api/models/{waiting[0]['id']}").json()
        assert row["spec"] is None and row["state"] == "not started" and row["state_note"]
    assert client.get("/api/models/PM-999").status_code == 404


def test_network_build_stats_layout(client: TestClient) -> None:
    net = _network(client)
    assert net["n_nodes"] == 1000 and net["n_edges"] == 4000 and net["reproducible"]
    assert abs(sum(net["degree_distribution"]["p"]) - 1) < 1e-9
    again = _network(client)
    assert again["fingerprint"] == net["fingerprint"] and again["id"] != net["id"]
    lay = client.get(f"/api/networks/{net['id']}/layout").json()
    x, y, edges = _arr(lay["x"]), _arr(lay["y"]), _arr(lay["edges"])
    assert x.size == y.size == 1000 and edges.size == 2 * 4000
    assert np.abs(x).max() <= 1 + 1e-6 and np.isfinite(x).all() and edges.max() < 1000
    assert {g["name"] for g in client.get("/api/generators").json()} == set(unde.graphs.GENERATORS)


def test_network_errors_are_reported(client: TestClient) -> None:
    r = client.post("/api/networks", json={"generator": "erdos_renyi", "args": {"n": 10}})
    assert r.status_code == 422 and "mean_degree" in r.json()["detail"]
    r = client.post("/api/networks", json={"generator": "nope", "args": {}})
    assert r.status_code == 422
    r = client.post("/api/networks", json={"generator": "complete", "args": {"n": 10**6}})
    assert r.status_code == 422
    assert client.get("/api/networks/missing").status_code == 404


def test_upload_edge_list(client: TestClient) -> None:
    text = "# comment\nalice bob\nbob carol\ncarol alice\ncarol dave\n"
    r = client.post("/api/networks/upload", json={"text": text, "name": "friends"})
    assert r.status_code == 200
    net = r.json()
    assert net["n_nodes"] == 4 and net["n_edges"] == 4 and not net["reproducible"]
    r = client.post("/api/networks/upload", json={"text": "justone\n"})
    assert r.status_code == 422 and "line 1" in r.json()["detail"]


def test_experiment_check(client: TestClient) -> None:
    net = _network(client)
    base = {"network_id": net["id"], "model": "SIR"}
    r = client.post("/api/experiments/check", json=base).json()
    assert not r["ok"] and "beta" in r["errors"][0]
    r = client.post("/api/experiments/check", json={**base, "params": {"beta": 0.5}}).json()
    assert r["ok"] and any("above the epidemic threshold" in h["text"] for h in r["hints"])
    r = client.post("/api/experiments/check", json={**base, "params": {"beta": 0.01}}).json()
    assert any("below the epidemic threshold" in h["text"] for h in r["hints"])
    r = client.post("/api/experiments/check",
                    json={"network_id": net["id"], "model": "Graph Laplacian diffusion"}).json()
    assert not r["ok"] and "time limit" in r["errors"][0]


def test_sandpile_check_needs_an_open_two_dimensional_lattice() -> None:
    from unde.api import checks
    from unde.substrates import erdos_renyi, lattice

    params = unde.models.get("PM-086").resolve_params({})
    for graph in (lattice([8, 8], periodic=True), erdos_renyi(64, 4.0, seed=1), lattice([4, 4, 4], periodic=False)):
        r = checks.check("PM-086", graph, params, None, None, None)
        assert not r["ok"], r
        assert len(r["errors"]) == 1 and "turn off 'Wrap around edges'" in r["errors"][0]
        assert r["errors"][0][0].isupper() and r["errors"][0].endswith(".")
    r = checks.check("PM-086", lattice([8, 8], periodic=False), params, None, None, None)
    assert r["ok"] and not r["errors"], r


def _play(client: TestClient, run_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    frames = []
    with client.websocket_connect(f"/api/runs/{run_id}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                return init, frames, msg
            frames.append(msg)


def test_live_single_run_matches_python_api(client: TestClient) -> None:
    net = _network(client)
    body = {"network_id": net["id"], "model": "SIR", "params": {"beta": 0.5},
            "initial": {"mode": "random", "count": 3}, "seed": 17}
    job = client.post("/api/runs", json=body).json()
    assert job["kind"] == "single" and job["states"] == ["S", "I", "R"] and not job["finished"]
    init, frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["history"][0] == [997.0, 3.0, 0.0]
    state = _arr(init["node"]).copy()
    assert np.bincount(state, minlength=3).tolist() == [997, 3, 0]
    for f in frames:
        state[_arr(f["nodes"])] = _arr(f["codes"])
        assert np.bincount(state, minlength=3).tolist() == f["counts"]
    g = unde.graphs.erdos_renyi(1000, 8, seed=3)
    ref = unde.simulate("SIR", g, beta=0.5, initial=3, seed=17)
    assert done["stop_reason"] == ref.stop_reason == "absorbed"
    assert done["scalars"]["cascade_size"] == ref.scalars["cascade_size"]
    assert np.array_equal(state, ref.node["final_state"])
    # the exported script reproduces the run
    code = client.get(f"/api/runs/{job['id']}/export", params={"format": "python"}).text
    scope: dict[str, Any] = {}
    exec(compile(code.replace("print(result)", ""), "export", "exec"), scope)
    assert scope["result"].scalars["cascade_size"] == ref.scalars["cascade_size"]
    assert client.get(f"/api/runs/{job['id']}").json()["finished"]


def test_live_run_pause_step_stop(client: TestClient) -> None:
    net = _network(client)
    body = {"network_id": net["id"], "model": "SIS", "params": {"beta": 0.5}, "seed": 1,
            "initial": {"mode": "random", "count": 20}}
    job = client.post("/api/runs", json=body).json()
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        assert ws.receive_json()["type"] == "init"
        ws.send_json({"cmd": "pause"})
        ws.send_json({"cmd": "stop"})
        while (msg := ws.receive_json())["type"] != "done":
            pass
        assert msg["stopped"] and not msg["finished"]


def test_live_ensemble(client: TestClient) -> None:
    net = _network(client)
    body = {"network_id": net["id"], "model": "Independent Cascade", "params": {"p": 0.2},
            "seed": 5, "kind": "ensemble", "n": 60}
    job = client.post("/api/runs", json=body).json()
    init, batches, done = _play(client, job["id"])
    assert init["kind"] == "ensemble"
    sizes = [v for b in batches for v in b["scalars"]["cascade_size"]]
    g = unde.graphs.erdos_renyi(1000, 8, seed=3)
    ref = unde.ensemble("Independent Cascade", g, p=0.2, n=60, seed=5)
    assert sizes == ref.scalars["cascade_size"].tolist()
    assert done["summary"]["cascade_size"]["mean"] == pytest.approx(ref.summary()["cascade_size"]["mean"])
    assert client.get(f"/api/runs/{job['id']}/scalars").json()["scalars"]["cascade_size"] == sizes


def test_bad_runs_are_rejected(client: TestClient) -> None:
    net = _network(client)
    for body in (
        {"network_id": net["id"], "model": "SIR"},
        {"network_id": net["id"], "model": "Voter", "params": {}},
        {"network_id": net["id"], "model": "SIR", "params": {"beta": -1}},
        {"network_id": net["id"], "model": "SIR", "params": {"beta": 1}, "n": 10**9, "kind": "ensemble"},
    ):
        assert client.post("/api/runs", json=body).status_code == 422, body
    assert client.post("/api/runs", json={"network_id": "x", "model": "SIR"}).status_code == 404


# ------------------------------------------------------------------ stored results
def test_finished_runs_are_stored_and_survive_a_restart(tmp_path: Any) -> None:
    client = TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path))
    net = _network(client)
    body = {"network_id": net["id"], "model": "SIR", "params": {"beta": 0.5},
            "initial": {"mode": "random", "count": 3}, "seed": 17}
    job = client.post("/api/runs", json=body).json()
    assert job["result_id"] is None
    _, frames, done = _play(client, job["id"])
    rid = done["result_id"]
    assert rid and client.get(f"/api/runs/{job['id']}").json()["result_id"] == rid

    # a new service on the same directory still has it
    again = TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path))
    listing = again.get("/api/results").json()
    assert [m["id"] for m in listing["results"]] == [rid]
    assert listing["results"][0]["model_name"] == "SIR" and listing["results"][0]["kind"] == "single"
    res = again.get(f"/api/results/{rid}").json()
    ref = unde.simulate("SIR", unde.graphs.erdos_renyi(1000, 8, seed=3), beta=0.5, initial=3, seed=17)
    assert res["scalars"]["cascade_size"] == ref.scalars["cascade_size"]
    assert res["series"]["R"][-1] == ref.scalars["final_R"]
    assert len(res["t"]) == len(frames) + 1 == len(res["series"]["I"])
    assert res["time_label"] == "Time" and res["stop_reason"] == "absorbed"
    assert "unde.rerun" in again.get(f"/api/results/{rid}/export?format=python").text

    assert again.patch(f"/api/results/{rid}", json={"name": "baseline"}).json()["name"] == "baseline"
    assert again.get("/api/results").json()["results"][0]["name"] == "baseline"
    assert again.delete(f"/api/results/{rid}").status_code == 200
    assert again.get(f"/api/results/{rid}").status_code == 404
    assert again.get("/api/results/..%2F..%2Fetc").status_code == 404


def test_stopped_runs_are_not_stored(client: TestClient) -> None:
    before = len(client.get("/api/results").json()["results"])
    net = _network(client, n=4000)
    body = {"network_id": net["id"], "model": "SIS", "params": {"beta": 0.5, "mu": 1.0},
            "initial": {"mode": "random", "count": 10}, "max_time": 500}
    job = client.post("/api/runs", json=body).json()
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        ws.receive_json()
        ws.send_json({"cmd": "stop"})
        while (msg := ws.receive_json())["type"] != "done":
            pass
    assert msg["result_id"] is None
    assert len(client.get("/api/results").json()["results"]) == before


def test_ensemble_extremes(client: TestClient) -> None:
    net = _network(client)
    body = {"network_id": net["id"], "model": "SIR", "params": {"beta": 0.14},
            "seed": 5, "kind": "ensemble", "n": 3000}
    job = client.post("/api/runs", json=body).json()
    _, _, done = _play(client, job["id"])
    rid = done["result_id"]
    res = client.get(f"/api/results/{rid}").json()
    assert len(res["scalars"]["cascade_size"]) == 3000
    r = client.post(f"/api/results/{rid}/extremes",
                    json={"scalar": "cascade_size", "n_boot": 20, "exceed": 100})
    assert r.status_code == 200, r.text
    out = r.json()
    sizes = np.asarray(res["scalars"]["cascade_size"])
    assert out["n"] == 3000 and out["ccdf"]["p"][0] == 1.0
    assert out["ccdf"]["x"][-1] == sizes.max()
    assert out["exceed"]["n_hits"] == int((sizes >= 100).sum())
    assert out["exceed"]["interval"][0] <= out["exceed"]["estimate"] <= out["exceed"]["interval"][1]
    assert out["tail"]["discrete"] and out["tail"]["alpha"] > 1 and out["tail"]["p_value"] is not None
    assert {c["alternative"] for c in out["tail"]["comparisons"]} == {"lognormal", "exponential"}
    assert out["empirical_levels"][0] == {"m": 10, "value": float(np.quantile(sizes, 0.9))}
    levels = out["gpd"]["levels"]
    assert levels and all(lv["low"] <= lv["estimate"] <= lv["high"] for lv in levels)
    assert [lv["extrapolated"] for lv in levels] == [lv["m"] > 3000 for lv in levels]
    assert client.post(f"/api/results/{rid}/extremes", json={"scalar": "nope"}).status_code == 422
    assert client.post(f"/api/results/{rid}/early-warning", json={"series": "I"}).status_code == 400


def test_single_run_early_warning(client: TestClient) -> None:
    net = _network(client)
    body = {"network_id": net["id"], "model": "SIS", "params": {"beta": 0.3, "mu": 1.0},
            "initial": {"mode": "random", "count": 50}, "seed": 2, "max_time": 40}
    job = client.post("/api/runs", json=body).json()
    _, _, done = _play(client, job["id"])
    r = client.post(f"/api/results/{done['result_id']}/early-warning",
                    json={"series": "I", "n_surrogates": 50, "n_points": 300})
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["t"]) == len(out["x"]) == 300
    assert len(out["t_indicator"]) == len(out["indicators"]["variance"]) == 300 - out["window"] + 1
    assert set(out["tau"]) == set(out["p_value"]) == {"variance", "autocorrelation", "skewness"}
    assert client.post(f"/api/results/{done['result_id']}/extremes",
                       json={"scalar": "cascade_size"}).status_code == 400


def test_explain(client: TestClient) -> None:
    net = _network(client)
    r = client.post("/api/explain", json={"model": "SIR", "network_id": net["id"],
                                          "params": {"beta": 0.3}})
    assert r.status_code == 200, r.text
    out = r.json()
    assert any("at rate β" in s for s in out["steps"])
    assert any("epidemic threshold" in s for s in out["thresholds"])
    assert out["parameters"][0]["symbol"] == "β" and out["source"]["substitute"] is True
    # without a network, or without a required parameter, there is no threshold statement
    assert client.post("/api/explain", json={"model": "SIR"}).json()["thresholds"] == []
    assert client.post("/api/explain", json={"model": "Voter"}).status_code == 404


# ---- Phase 4: models without a network, two-layer networks, stepped engines
def test_model_without_a_network_runs_and_matches_python_api(client: TestClient) -> None:
    detail = client.get("/api/models/PM-024").json()
    assert detail["spec"]["substrates"] == ["none"]
    assert detail["spec"]["rule"]["init_modes"] == [] and detail["spec"]["rule"]["needs_max_time"]
    body = {"network_id": None, "model": "PM-024", "max_time": 12.0}
    assert client.post("/api/experiments/check", json=body).json()["ok"]
    no_limit = client.post("/api/experiments/check", json={"network_id": None, "model": "PM-024"})
    assert not no_limit.json()["ok"]
    job = client.post("/api/runs", json=body).json()
    assert job["frame_kind"] == "series" and job["network_id"] is None
    assert job["series_labels"] == ["F", "adopters", "sales"]
    init, frames, done = _play(client, job["id"])
    assert init["kind"] == "series" and done["finished"] and done["stop_reason"] == "time-limit"
    assert all(f["kind"] == "series" and set(f["stats"]) == {"F", "adopters", "sales"} for f in frames)
    ref = unde.simulate("PM-024", max_time=12.0)
    assert done["scalars"]["final_F"] == pytest.approx(ref.scalars["final_F"], rel=1e-9)
    stored = client.get(f"/api/results/{done['result_id']}").json()
    assert stored["network"] == "no network" and len(stored["series"]["F"]) == len(stored["t"])
    script = client.get(f"/api/runs/{job['id']}/export", params={"format": "python"}).text
    scope: dict[str, Any] = {}
    exec(compile(script, "<export>", "exec"), scope)  # the exported script must run as it is


def test_vector_parameter_is_checked_and_run(client: TestClient) -> None:
    bad = {"network_id": None, "model": "PM-082", "params": {"offspring": [0.2, 0.3, 0.6]}}
    res = client.post("/api/experiments/check", json=bad).json()
    assert not res["ok"] and "sum to 1" in res["errors"][0]
    assert client.post("/api/runs", json=bad).status_code == 422
    good = {"network_id": None, "model": "PM-082", "params": {"offspring": [0.5, 0.25, 0.25]},
            "initial": {"mode": "random", "count": 1}, "seed": 4, "kind": "ensemble", "n": 400}
    job = client.post("/api/runs", json=good).json()
    _init, _batches, done = _play(client, job["id"])
    assert done["finished"] and done["summary"]["extinct"]["mean"] == 1.0  # mean offspring 0.75


def test_two_layer_network_and_substrate_mismatch(client: TestClient) -> None:
    single = _network(client)
    r = client.post("/api/networks", json={"generator": "interdependent", "seed": 2, "args": {
        "n": 2000, "mean_degree_a": 4, "mean_degree_b": 4}})
    assert r.status_code == 200, r.text
    two = r.json()
    assert two["kind"] == "multilayer" and [x["name"] for x in two["layers"]] == ["A", "B"]
    assert single["kind"] == "static"
    assert client.get(f"/api/networks/{two['id']}/layout").status_code == 200
    body = {"network_id": single["id"], "model": "PM-080", "params": {"p": 0.8}}
    res = client.post("/api/experiments/check", json=body).json()
    assert not res["ok"] and "two layers" in res["errors"][0]
    assert client.post("/api/runs", json=body).status_code == 422
    wrong = client.post("/api/experiments/check", json={
        "network_id": two["id"], "model": "SIR", "params": {"beta": 0.5}}).json()
    assert not wrong["ok"]
    none = client.post("/api/experiments/check", json={
        "network_id": None, "model": "SIR", "params": {"beta": 0.5}}).json()
    assert not none["ok"]
    body["network_id"] = two["id"]
    job = client.post("/api/runs", json={**body, "seed": 9}).json()
    assert job["frame_kind"] == "states" and len(job["states"]) == 3
    init, frames, done = _play(client, job["id"])
    codes = _arr(init["node"]).copy()
    for f in frames:
        codes[_arr(f["nodes"])] = _arr(f["codes"])
        assert np.bincount(codes, minlength=3).tolist() == f["counts"]
    ref = unde.simulate("PM-080", unde.graphs.interdependent(2000, 4, 4, seed=2), p=0.8,
                        seed=9)
    assert done["scalars"]["giant_size"] == ref.scalars["giant_size"]
    assert int(np.count_nonzero(codes == 2)) == ref.scalars["giant_size"]


def test_group_network_and_majority_rule(client: TestClient) -> None:
    shares = [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
    r = client.post("/api/networks", json={"generator": "gatherings", "seed": 4,
                                           "args": {"n": 1200, "shares": shares}})
    assert r.status_code == 200, r.text
    net = r.json()
    assert net["kind"] == "higher-order" and net["reproducible"] and net["n_nodes"] == 1200
    assert net["groups"] == {"n_groups": 544, "sizes": [1, 2, 3, 4, 5, 6],
                             "counts": [240, 120, 80, 60, 24, 20], "partition": True}
    # drawn as links between nodes of the same group
    assert net["n_edges"] == 120 + 80 * 3 + 60 * 6 + 24 * 10 + 20 * 15
    assert client.get(f"/api/networks/{net['id']}/layout").status_code == 200
    detail = client.get("/api/models/PM-107").json()
    assert detail["spec"]["engine"] == "E1" and detail["spec"]["states"] == ["against", "in favour"]
    assert detail["spec"]["rule"]["time_label"] == "Cycle" and detail["spec"]["params"] == []
    body = {"network_id": net["id"], "model": "PM-107", "initial": {"mode": "random", "count": 840}}
    ok = client.post("/api/experiments/check", json=body).json()
    assert ok["ok"] and "74.5%" in " ".join(h["text"] for h in ok["hints"])
    plain = _network(client)
    bad = client.post("/api/experiments/check", json={**body, "network_id": plain["id"]}).json()
    assert not bad["ok"] and "network of groups" in bad["errors"][0]
    overlapping = client.post("/api/networks", json={"generator": "random_groups", "seed": 1, "args": {
        "n": 100, "n_groups": 50, "size": 3}}).json()
    assert overlapping["groups"]["partition"] is False
    assert client.post("/api/runs", json={**body, "network_id": overlapping["id"]}).status_code == 422
    assert client.post("/api/networks", json={"generator": "equal_groups", "seed": 1, "args": {
        "n": 10, "size": 4}}).status_code == 422
    job = client.post("/api/runs", json={**body, "seed": 9}).json()
    assert job["frame_kind"] == "states" and job["states"] == ["against", "in favour"]
    init, frames, done = _play(client, job["id"])
    codes = _arr(init["node"]).copy()
    assert int(codes.sum()) == 840
    for f in frames:
        codes[_arr(f["nodes"])] = _arr(f["codes"])
        assert np.bincount(codes, minlength=2).tolist() == f["counts"]
    ref = unde.simulate("PM-107", unde.graphs.gatherings(1200, shares, seed=4), initial=840, seed=9)
    assert done["stop_reason"] == ref.stop_reason == "absorbed"
    assert done["scalars"]["cycles"] == ref.scalars["cycles"]
    assert np.array_equal(codes, ref.node["final_state"])


def test_load_cascade_stream_has_the_extra_series(client: TestClient) -> None:
    net = _network(client, n=300, mean_degree=4)
    body = {"network_id": net["id"], "model": "PM-078", "seed": 3,
            "params": {"alpha": 0.05, "attack": "highest-load"}}
    job = client.post("/api/runs", json=body).json()
    assert job["series_labels"][-1] == "largest component" and len(job["states"]) == 3
    _init, frames, done = _play(client, job["id"])
    assert all(set(job["series_labels"]) == set(f["stats"]) for f in frames)
    assert 0 < done["scalars"]["G"] <= 1
    picked = client.post("/api/experiments/check", json={
        **body, "initial": {"mode": "nodes", "nodes": [1]}}).json()
    assert picked["ok"]  # the run itself refuses picked nodes with a targeted attack
    assert client.post("/api/runs", json={**body, "initial": {"mode": "nodes", "nodes": [1]}}
                       ).status_code == 422


def test_activity_driven_network_and_echo_chamber_run(client: TestClient) -> None:
    r = client.post("/api/networks", json={"generator": "activity_driven", "seed": 2, "args": {
        "n": 300, "m": 5, "gamma": 2.1, "epsilon": 0.05}})
    assert r.status_code == 200, r.text
    net = r.json()
    assert net["kind"] == "adaptive" and net["n_nodes"] == 300 and net["n_edges"] == 0
    assert net["activity"]["contacts_per_activation"] == 5 and 0.05 <= net["activity"]["min"]
    assert client.get(f"/api/networks/{net['id']}/layout").status_code == 200
    static = _network(client)
    body = {"network_id": static["id"], "model": "PM-112", "max_time": 2.0,
            "params": {"K": 3.0, "alpha": 3.0, "beta": 1.0}}
    res = client.post("/api/experiments/check", json=body).json()
    assert not res["ok"] and "Activity-driven" in res["errors"][0]
    body["network_id"] = net["id"]
    no_end = client.post("/api/experiments/check", json={**body, "max_time": None}).json()
    assert not no_end["ok"] and "time limit" in no_end["errors"][0]
    ok = client.post("/api/experiments/check", json=body).json()
    assert ok["ok"] and any("α_c" in h["text"] for h in ok["hints"])
    job = client.post("/api/runs", json={**body, "seed": 9}).json()
    assert job["frame_kind"] == "states" and job["states"] == ["negative", "neutral", "positive"]
    assert job["series_labels"][-2:] == ["mean opinion", "mean conviction"]
    init, frames, done = _play(client, job["id"])
    codes = _arr(init["node"]).copy()
    for f in frames:
        codes[_arr(f["nodes"])] = _arr(f["codes"])
        assert np.bincount(codes, minlength=3).tolist() == f["counts"]
    ref = unde.simulate("PM-112", unde.graphs.activity_driven(300, 5, 2.1, 0.05, seed=2),
                        K=3.0, alpha=3.0, beta=1.0, seed=9, max_time=2.0)
    assert done["scalars"]["final_mean_opinion"] == ref.scalars["final_mean_opinion"]
    assert np.array_equal(codes, ref.node["final_state"])
    out = client.post("/api/explain", json={"model": "PM-112", "network_id": net["id"],
                                            "params": body["params"]}).json()
    assert len(out["steps"]) == 6 and "tanh" in " ".join(out["steps"])
    assert len(out["thresholds"]) == 2 and "α_c" in out["thresholds"][0]


def test_models_that_start_from_one_node_say_so(client: TestClient) -> None:
    """The interface asks for one node, and sends a count of 1, when the rule says so."""
    for model, single in (("PM-168", True), ("PM-206", True), ("PM-001", False), ("PM-191", False)):
        rule = client.get(f"/api/models/{model}").json()["spec"]["rule"]
        assert rule["single_start"] is single, model
