"""The order-up-to retailer with correlated demand (PM-141) and adaptive walks
on an uncorrelated fitness landscape (PM-207) through the web service:
catalogue entry, check before the run, explanation, a streamed single run to
its end, and a small ensemble; and that the model whose source could not be
read (PM-025) is reported as blocked."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde
import unde.analytic
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e4_supply import MAX_PERIODS, OrderUpToEngine
from unde.engines.e12_landscape import MAX_SEQUENCES, AdaptiveWalkEngine
from unde.models import BLOCKED

BULLWHIP, WALK = "PM-141", "PM-207"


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


# model, name, time label, request fields, stop reason
CASES: list[tuple[str, str, str, dict[str, Any], str]] = [
    (BULLWHIP, "Bullwhip: order-up-to retailer with correlated demand", "Period", {}, "absorbed"),
    (BULLWHIP, "Bullwhip: order-up-to retailer with correlated demand", "Period",
     {"params": {"rho": 0.8, "lead_time": 0, "periods": 50}}, "absorbed"),
    (BULLWHIP, "Bullwhip: order-up-to retailer with correlated demand", "Period",
     {"params": {"rho": -0.3, "periods": 400}, "max_steps": 25}, "step-limit"),
    (WALK, "Adaptive walk on an uncorrelated fitness landscape", "Step", {}, "absorbed"),
    (WALK, "Adaptive walk on an uncorrelated fitness landscape", "Step",
     {"params": {"N": 5, "B": 4, "move": "fittest", "start": "random"}}, "absorbed"),
    (WALK, "Adaptive walk on an uncorrelated fitness landscape", "Step",
     {"params": {"N": 14}, "max_steps": 1}, "step-limit"),
]


@pytest.mark.parametrize(("model", "name", "label", "fields", "why"), CASES,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_model_through_the_service(client: TestClient, model: str, name: str, label: str,
                                   fields: dict[str, Any], why: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    info = spec["rule"]
    assert spec["name"] == name and info["time_label"] == label
    assert info["states"] == [] and info["init_modes"] == []
    assert info["needs_max_time"] is False and info["single_start"] is False
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert spec["substrates"] == ["none"]
    assert spec["verification"] and all(v["test"] and v["file"].startswith("tests/verification/")
                                        for v in spec["verification"])
    assert all(p["default"] is not None and p["default_reason"] and p["default_origin"] in ("chosen", "source")
               for p in spec["params"])

    body = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"] and told.json()["thresholds"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == label and job["frame_kind"] == "series"
    init, n_frames, done = _play(client, job["id"])
    assert init["type"] == "init" and init["kind"] == "series"
    assert done["scalars"] and done["result_id"]
    assert done["stop_reason"] == why
    scalars = done["scalars"]
    given = fields.get("params", {})
    if model == BULLWHIP:
        assert n_frames > 0
        assert scalars["periods"] == (26 if why == "step-limit" else given.get("periods", 1000) + 1)
        assert scalars["variance_ratio_theory"] == pytest.approx(
            unde.analytic.order_up_to_amplification(given.get("rho", 0.5), given.get("lead_time", 3)))
        assert scalars["demand_variance"] > 0.0 and scalars["order_variance"] > 0.0
    else:
        total = given.get("B", 2) ** given.get("N", 10)
        assert scalars["sequences"] == total and 1 <= scalars["rank"] <= total
        assert scalars["neighbours"] == (given.get("B", 2) - 1) * given.get("N", 10)
        if why == "absorbed":
            assert scalars["fitter_neighbours"] == 0 and scalars["walk_length"] >= 0
            assert scalars["walk_length"] > 0 or scalars["rank"] == scalars["start_rank"]
        else:
            assert scalars["walk_length"] == 1 and scalars["fitter_neighbours"] > 0

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 3})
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

    net = client.post("/api/networks", json={"generator": "random_regular", "args": {"n": 20, "k": 3}, "seed": 1})
    for model in (BULLWHIP, WALK):
        assert "no network" in errors({"model": model, "network_id": net.json()["id"]})
    assert errors({"model": BULLWHIP, "params": {"rho": 1.0}})
    assert errors({"model": BULLWHIP, "params": {"rho": -1.0}})
    assert errors({"model": BULLWHIP, "params": {"sigma": -1.0}})
    assert "whole number" in errors({"model": BULLWHIP, "params": {"lead_time": 1.5}})
    assert "whole number" in errors({"model": BULLWHIP, "params": {"periods": 10.5}})
    assert errors({"model": BULLWHIP, "params": {"periods": MAX_PERIODS + 1}})
    assert "whole number" in errors({"model": WALK, "params": {"N": 3.5}})
    assert "whole number" in errors({"model": WALK, "params": {"B": 2.5}})
    assert "more than" in errors({"model": WALK, "params": {"N": 11, "B": 4}})  # 4^11 > 2^20
    assert errors({"model": WALK, "params": {"N": 21}})
    assert errors({"model": WALK, "params": {"move": "downhill"}})
    assert errors({"model": WALK, "params": {"start": "top"}})
    assert 4 ** 10 == MAX_SEQUENCES
    assert client.post("/api/experiments/check", json={"model": WALK, "params": {"N": 10, "B": 4}}).json()["ok"]


def test_rules_are_dispatched_to_their_engines() -> None:
    bullwhip, walk = unde.models.get(BULLWHIP), unde.models.get(WALK)
    assert unde.models.get("Bullwhip: order-up-to retailer with correlated demand") is bullwhip
    assert unde.models.get("Adaptive walk on an uncorrelated fitness landscape") is walk
    assert isinstance(engine_for("E4", bullwhip.rule), OrderUpToEngine)
    assert isinstance(engine_for("E12", walk.rule), AdaptiveWalkEngine)
    assert engine_for("E4", bullwhip.rule) is RULE_ENGINES["E4", "order-up-to"]
    assert engine_for("E12", walk.rule) is RULE_ENGINES["E12", "adaptive-walk"]
    for spec in (bullwhip, walk):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    # the earlier models of the same engines keep theirs
    assert engine_for("E4", unde.models.get("PM-280").rule) is not engine_for("E4", bullwhip.rule)
    assert engine_for("E12", unde.models.get("PM-064").rule) is not engine_for("E12", walk.rule)


def test_model_without_a_readable_source_is_blocked() -> None:
    assert "source not accessible" in BLOCKED["PM-025"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get("PM-025")


def test_explanations_name_the_formulas_and_the_end_of_a_run() -> None:
    told = unde.explain(BULLWHIP)
    assert told.steps and told.watch
    assert any("Eq. 3.5" in t and "375.5" in t and "2.816" in t for t in told.thresholds)
    assert any("Theorem 1" in t for t in told.thresholds)
    # a model that ends by itself says so and says that no time limit is needed
    assert any("ends by itself" in s and "no time limit" in s for s in told.steps)
    assert any("no memory" in t for t in unde.explain(BULLWHIP, params={"rho": 0.0}).thresholds)
    assert any("less than the demand" in t for t in unde.explain(BULLWHIP, params={"rho": -0.5}).thresholds)
    assert any("negative demands" in t for t in unde.explain(BULLWHIP, params={"d": 5.0}).thresholds)
    assert unde.explain(BULLWHIP, params={"rho": 1.0}).steps  # refused values: no hints, no error

    told = unde.explain(WALK)
    assert told.steps and told.watch
    assert any("1024 sequences" in t and "93.09" in t for t in told.thresholds)
    assert any("log2(10 - 1)" in t and "3.17" in t for t in told.thresholds)
    assert any("ends by itself" in s and "No time limit" in s for s in told.steps)
    greedy = unde.explain(WALK, params={"move": "fittest"})
    assert any("less than 2 steps" in t and "D / (2D - 1)" in t for t in greedy.thresholds)
    assert unde.explain(WALK, params={"N": 30}).steps


def test_runs_are_reproducible_and_can_be_continued() -> None:
    a = unde.simulate(BULLWHIP, seed=1, params={"periods": 200})
    b = unde.simulate(BULLWHIP, seed=1, params={"periods": 200})
    c = unde.simulate(BULLWHIP, seed=2, params={"periods": 200})
    assert np.array_equal(a.series["demand"], b.series["demand"]) and a.scalars == b.scalars
    assert not np.array_equal(a.series["demand"], c.series["demand"])
    assert a.stop_reason == "absorbed" and len(a.t) == 201 and a.t[-1] == 200.0
    short = unde.simulate(BULLWHIP, seed=1, params={"periods": 200}, max_steps=10)
    assert short.stop_reason == "step-limit" and len(short.t) == 11
    assert np.array_equal(short.series["order"], a.series["order"][:11])
    timed = unde.simulate(BULLWHIP, seed=1, params={"periods": 200}, max_time=50)
    assert timed.stop_reason == "time-limit" and timed.t[-1] == 50.0
    # without noise the demand stays at its long-run mean and so do the orders
    flat = unde.simulate(BULLWHIP, params={"sigma": 0.0, "periods": 20})
    assert flat.series["demand"] == pytest.approx(200.0, abs=1e-9)
    assert flat.series["order"] == pytest.approx(200.0, abs=1e-9)
    assert math.isnan(flat.scalars["variance_ratio"]) or flat.scalars["demand_variance"] < 1e-18
    ens = unde.ensemble(BULLWHIP, n=4, seed=1, params={"periods": 100})
    assert len(set(ens.scalars["order_variance"].tolist())) == 4

    w = unde.simulate(WALK, seed=3)
    assert w.stop_reason == "absorbed" and w.scalars["walk_length"] == len(w.t) - 1
    assert np.array_equal(w.series["fitness"], unde.simulate(WALK, seed=3).series["fitness"])
    one = unde.simulate(WALK, seed=3, max_steps=1)
    assert one.stop_reason == "step-limit" and one.scalars["walk_length"] == 1
    # a walk that starts on a local optimum has length 0 and one recorded point
    zero = [r for r in (unde.simulate(WALK, seed=s, params={"N": 3, "start": "random"}) for s in range(40))
            if r.scalars["walk_length"] == 0]
    assert zero and all(r.stop_reason == "absorbed" and len(r.t) == 1 and r.scalars["fitter_neighbours"] == 0
                        for r in zero)
    # one position with two letters: the walk from the less fit sequence is the single step to the other
    tiny = unde.simulate(WALK, seed=1, params={"N": 1})
    assert tiny.scalars["walk_length"] == 1 and tiny.scalars["at_global_optimum"] == 1
    ens = unde.ensemble(WALK, n=5, seed=2)
    assert ens.scalars["walk_length"].min() >= 1 and np.all(ens.scalars["start_rank"] == 1)
