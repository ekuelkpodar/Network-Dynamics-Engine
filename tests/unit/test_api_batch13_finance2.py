"""The Diamond-Dybvig bank run (PM-253) through the web service: catalogue
entry, check before the run, explanation, a streamed single run to its end,
and a small ensemble; and the two blocked rows of the package."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import unde.analytic
from unde import explain_finance2, models, simulate
from unde.api.app import create_app
from unde.engines import RULE_ENGINES, e2_deposit, engine_for
from unde.explain import how_it_works
from unde.models.catalogue import BLOCKED


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


CASES: list[dict[str, Any]] = [
    {},
    {"params": {"a": 0.25}},
    {"params": {"N": 50, "R": 3.0, "r1": 1.5, "t": 0.5, "f_hat": 0.6, "a": 0.9}},
    {"params": {"r1": 1.9, "t": 0.5, "a": 0.0}, "max_steps": 5},
]


@pytest.mark.parametrize("fields", CASES, ids=[str(i) for i in range(len(CASES))])
def test_bank_run_through_the_service(client: TestClient, fields: dict[str, Any]) -> None:
    detail = client.get("/api/models/PM-253")
    assert detail.status_code == 200, detail.text
    spec = detail.json()["spec"]
    assert spec["rule"]["time_label"] == "Round" and spec["source"]["implemented_from"]
    assert spec["substrates"] == ["none"] and not spec["rule"]["needs_max_time"]

    body = {"model": "PM-253", "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the model says where its parameters sit"

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
    assert told.status_code == 200, told.text
    assert told.json()["steps"] and told.json()["watch"]

    started = client.post("/api/runs", json=body)
    assert started.status_code == 200, started.text
    job = started.json()
    assert job["series_labels"] and job["time_label"] == "Round"
    with client.websocket_connect(f"/api/runs/{job['id']}/stream") as ws:
        init = ws.receive_json()
        ws.send_json({"cmd": "speed", "delay": 0})
        while True:
            done = ws.receive_json()
            if done["type"] == "done":
                break
            assert done["type"] == "frame", done
    assert init["type"] == "init" and init["kind"] == job["frame_kind"]
    assert done["stop_reason"] == "absorbed" and done["scalars"]["equilibrium"] == 1

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 4})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_service_refuses_what_the_model_does_not_allow(client: TestClient) -> None:
    made = client.post("/api/networks", json={"generator": "ring", "args": {"n": 20}, "seed": 1})
    assert made.status_code == 200, made.text
    for body in ({"model": "PM-253", "params": {"N": 1}},
                 {"model": "PM-253", "params": {"N": 10.5}},
                 {"model": "PM-253", "params": {"N": 2_000_000}},
                 {"model": "PM-253", "params": {"R": 1.0}},
                 {"model": "PM-253", "params": {"r1": 0.9}},
                 {"model": "PM-253", "params": {"t": 0.0}},
                 {"model": "PM-253", "params": {"t": 1.0}},
                 {"model": "PM-253", "params": {"N": 10, "t": 0.01}},
                 {"model": "PM-253", "params": {"f_hat": 0.0}},
                 {"model": "PM-253", "params": {"a": 1.5}},
                 {"model": "PM-253", "network_id": made.json()["id"]}):
        bad = client.post("/api/experiments/check", json=body).json()
        assert not bad["ok"], body


def test_spec_is_complete_and_dispatched() -> None:
    spec = models.get("PM-253")
    assert spec.rule.kind == "demand-deposit" and spec.engine == "E2"
    assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[("E2", "demand-deposit")]
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    for p in spec.params:
        assert p.default_origin == "chosen" and p.default_reason
    assert models.get("diamond-dybvig bank run").id == "PM-253"
    for blocked in ("PM-318", "PM-258"):
        assert blocked in BLOCKED and "16.C" in BLOCKED[blocked]
        with pytest.raises(KeyError):
            models.get(blocked)


def test_runs_repeat_with_the_seed_and_the_line_differs_without() -> None:
    a, b, c = (simulate("PM-253", seed=s) for s in (4, 4, 5))
    assert a.scalars == b.scalars
    for name in a.events:
        assert np.array_equal(a.events[name], b.events[name])
    assert not np.array_equal(a.events["depositor_place_in_line"], c.events["depositor_place_in_line"])
    # the outcome of the game itself does not depend on the seed
    assert a.scalars["withdrawal_share"] == c.scalars["withdrawal_share"] == 1.0


def test_rounds_step_limit_and_the_case_with_only_the_run() -> None:
    # t above the point where waiting pays less than the promise: the good outcome is not an
    # equilibrium, and the run is reached in two rounds from an anticipation of nobody withdrawing
    r = simulate("PM-253", seed=1, r1=1.9, t=0.5, a=0.0)
    assert r.stop_reason == "absorbed" and r.scalars["rounds"] == 2 and r.scalars["run"] == 1
    assert r.series["share withdrawing"].tolist() == [0.5, 1.0, 1.0]
    assert r.series["anticipated share withdrawn"].tolist() == [0.0, 0.5, 1.0]
    cut = simulate("PM-253", seed=1, r1=1.9, t=0.5, a=0.0, max_steps=1)
    assert cut.stop_reason == "step-limit" and cut.scalars["equilibrium"] == 0
    assert e2_deposit.patient_withdraws(1.0, 1.28, 2.0, 1.0) and not e2_deposit.patient_withdraws(0.25, 1.28, 2.0, 1.0)
    # payments never exceed what the bank has: period 1 payments plus the liquidation left for period 2
    for seed, r1, f_hat in ((0, 1.28, 1.0), (1, 1.7, 0.4), (2, 3.3, 1.0)):
        s = simulate("PM-253", seed=seed, N=333, r1=r1, f_hat=f_hat).scalars
        assert s["paid_share"] * r1 <= 1.0 + 1e-12 and s["period2_payoff"] >= 0.0


def test_explanations_name_the_threshold_and_the_possible_outcomes() -> None:
    spec = models.get("PM-253")
    assert len(how_it_works(spec)) >= 5
    hints = "\n".join(explain_finance2.hints(spec, None, spec.resolve_params({})))
    assert "0.562" in hints and "Two outcomes" in hints and "the run." in hints  # (2 - 1.28) / 1.28
    calm = "\n".join(explain_finance2.hints(spec, None, spec.resolve_params({"a": 0.3})))
    assert "without a run" in calm
    safe = "\n".join(explain_finance2.hints(spec, None, spec.resolve_params({"f_hat": 0.3})))
    assert "Only one outcome" in safe and "never pays" in safe
    assert "No run is possible" in "\n".join(explain_finance2.hints(spec, None, spec.resolve_params({"r1": 1.0})))
