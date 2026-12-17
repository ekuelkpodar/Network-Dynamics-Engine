"""The Frenkel-Kontorova model (PM-171) through the web service, its input
checks and explanations, and the two models of the package that are blocked
(PM-216, PM-170)."""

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
from unde.models import BLOCKED, get, implemented
from unde.substrates import complete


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


_SERIES = ["energy", "kinetic_energy", "spring_energy", "kink_position", "kink_velocity"]

# request fields
CASES: list[dict[str, Any]] = [
    {"params": {"atoms": 120}, "max_time": 30.0},
    {"params": {"atoms": 60, "coupling": 0.5, "velocity": 0.0, "friction": 0.5, "kinks": -2}, "max_time": 20.0},
    {"params": {"atoms": 80, "coupling": 9.0, "kinks": 0, "start": "breather", "position": 40.0},
     "max_time": 20.0},
    {"params": {"atoms": 32, "kinks": 0, "start": "wave", "mode": 4, "amplitude": 0.1}, "max_time": 20.0},
]


@pytest.mark.parametrize("fields", CASES, ids=[str(i) for i in range(len(CASES))])
def test_batch18_chains_model_through_the_service(client: TestClient, fields: dict[str, Any]) -> None:
    model = "PM-171"
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["state"] != "blocked"
    spec = detail.json()["spec"]
    assert spec["name"] == "Frenkel–Kontorova"
    assert spec["rule"]["time_label"] == "Time" and spec["rule"]["needs_max_time"]
    assert spec["source"]["implemented_from"] and not spec["source"]["substitute"]
    assert all(p["default_origin"] in ("source", "chosen") for p in spec["params"])

    body: dict[str, Any] = {"model": model, "seed": 5, **fields}
    checked = client.post("/api/experiments/check", json=body).json()
    assert checked["ok"], checked
    assert checked["hints"], "the check should say where the parameters sit"
    no_limit = client.post("/api/experiments/check",
                           json={k: v for k, v in body.items() if k != "max_time"}).json()
    assert not no_limit["ok"] and "time limit" in " ".join(no_limit["errors"])
    bad = client.post("/api/experiments/check",
                      json={**body, "params": {**body["params"], "kinks": 7.5}}).json()
    assert not bad["ok"] and "kinks must be a whole number" in " ".join(bad["errors"]).lower()

    told = client.post("/api/explain", json={k: v for k, v in body.items() if k in ("model", "params")})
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
    assert done["scalars"]["final_energy"] > 0
    if not body["params"].get("friction"):
        assert abs(done["scalars"]["energy_change"]) < 1e-8 * done["scalars"]["final_energy"]

    many = client.post("/api/runs", json={**body, "kind": "ensemble", "n": 3})
    assert many.status_code == 200, many.text
    with client.websocket_connect(f"/api/runs/{many.json()['id']}/stream") as ws:
        while True:
            msg = ws.receive_json()
            if msg["type"] == "done":
                break
    assert msg["finished"] and msg["result_id"], msg


def test_frenkel_kontorova_spec_is_complete() -> None:
    spec = get("PM-171")
    assert spec.engine == "E4" and spec.substrates == ("none",)
    assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
    assert all(p.default_origin in ("source", "chosen") and p.default_reason for p in spec.params)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-171")
    with pytest.raises(ValueError, match="not verified on"):
        simulate("PM-171", complete(3), max_time=1.0)
    a = simulate("PM-171", atoms=60, max_time=5.0, seed=1)
    b = simulate("PM-171", atoms=60, max_time=5.0, seed=2)
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])  # no randomness
    assert a.series["energy"].shape == (201,) and a.stop_reason == "time-limit"
    assert set(a.events) == {"site", "displacement", "velocity"} and a.events["site"].shape == (60,)
    text = str(unde.explain("PM-171"))
    assert "How it works" in text and "Peierls-Nabarro" in text


def test_frenkel_kontorova_inputs() -> None:
    for bad, message in (({"atoms": 2}, "atoms must be >= 3"),
                         ({"atoms": 20001}, "atoms must be <= 20000"),
                         ({"atoms": 7.5}, "atoms must be a whole number"),
                         ({"coupling": 0.0}, "coupling must be above 0"),
                         ({"coupling": 2.0e4}, "coupling must be <= 10000"),
                         ({"friction": -0.1}, "friction must be >= 0"),
                         ({"kinks": 0}, "start 'kinks' needs kinks different from 0"),
                         ({"kinks": 0.5}, "kinks must be a whole number"),
                         ({"kinks": 201}, "kinks must be between -200 and 200"),
                         ({"velocity": 1.0}, "velocity must be between -1 and 1"),
                         ({"start": "breather"}, "start 'breather' needs kinks = 0"),
                         ({"start": "wave"}, "start 'wave' needs kinks = 0"),
                         ({"start": "breather", "kinks": 0, "breather_frequency": 1.0},
                          "breather_frequency must be above 0 and below 1"),
                         ({"start": "wave", "kinks": 0, "mode": 201}, "mode must be between 0 and 200"),
                         ({"start": "wave", "kinks": 0, "mode": 1.5}, "mode must be a whole number")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-171", max_time=1.0, **bad)
    with pytest.raises(ValueError, match="displacements followed by"):
        simulate("PM-171", atoms=10, initial=[0.0] * 10, max_time=1.0)

    # given displacements and velocities are taken as they are: the uniform chain at rest stays at rest
    still = simulate("PM-171", atoms=10, kinks=0, start="wave", initial=[0.0] * 20, max_time=5.0)
    assert not still.series["energy"].any() and not still.events["displacement"].any()
    # one atom pushed: the energy is that of the push and is kept
    push = [0.0] * 10 + [0.3] + [0.0] * 9
    pushed = simulate("PM-171", atoms=10, kinks=0, start="wave", initial=push, max_time=5.0)
    assert pushed.series["energy"] == pytest.approx(0.045, rel=1e-9)

    # antikinks move like kinks; a negative velocity moves them the other way
    forward = simulate("PM-171", atoms=100, coupling=25.0, velocity=0.5, max_time=4.0)
    for kinks, velocity in ((-1, 0.5), (1, -0.5), (2, 0.5)):
        other = simulate("PM-171", atoms=100, coupling=25.0, kinks=kinks, velocity=velocity, max_time=4.0)
        sign = 1.0 if velocity > 0 else -1.0
        assert other.scalars["distance_travelled"] == pytest.approx(sign * forward.scalars["distance_travelled"],
                                                                    rel=1e-3)
        assert other.series["kink_velocity"][0] == pytest.approx(sign * 0.5, rel=1e-6)
    # 0.5 c for 4 time units at c = 5 sites per unit; the kink of the chain is a little slower
    assert forward.scalars["distance_travelled"] == pytest.approx(0.5 * 5.0 * 4.0, rel=5e-3)
    # the position is taken around the ring
    assert np.allclose(simulate("PM-171", atoms=50, position=60.5, max_time=1.0).events["displacement"],
                       simulate("PM-171", atoms=50, position=10.5, max_time=1.0).events["displacement"])


def test_frenkel_kontorova_explanations() -> None:
    said = " ".join(unde.explain("PM-171").thresholds)
    assert "between 1 and √(1 + 4g) = 2.147" in said and "0.95 sites wide" in said
    assert "Peierls-Nabarro barrier is 0.0368" in said and "sheds waves" in said
    wide = " ".join(unde.explain("PM-171", coupling=100.0, velocity=0.0).thresholds)
    assert "moves almost freely" in wide and "79.989" in wide
    crowded = " ".join(unde.explain("PM-171", atoms=40, kinks=8).thresholds)
    assert "overlap" in crowded
    breather = " ".join(unde.explain("PM-171", kinks=0, start="breather", coupling=25.0).thresholds)
    assert "frequency 0.5" in breather and f"{16 * 5 * math.sqrt(0.75):.5g}" in breather
    wave = " ".join(unde.explain("PM-171", kinks=0, start="wave", mode=200, friction=0.1).thresholds)
    assert "frequency 2.1471" in wave and "1/η = 10" in wave
    narrow = " ".join(unde.explain("PM-171", coupling=0.01).thresholds)
    assert "0.1 sites wide" in narrow and "barrier is 1.9" in narrow


def test_frenkel_kontorova_closed_forms() -> None:
    closed = unde.analytic
    assert closed.fk_sg_kink_energy(4.0) == 16.0
    assert closed.fk_sg_kink_mass(4.0) == pytest.approx(1.0 / math.pi ** 2)
    assert closed.fk_sg_breather_energy(4.0, 0.6) == pytest.approx(25.6)
    # Eq. 2.74 with Eqs. 2.50 and 2.33
    assert closed.fk_pn_frequency_bare(1.0) == pytest.approx(
        math.sqrt(closed.fk_pn_barrier_bare(1.0) * math.pi ** 2 / 4.0))
    assert closed.fk_pn_frequency_bare(1.0) == pytest.approx(0.29103, abs=1e-5)
    assert closed.fk_pn_frequency(1.0) == pytest.approx(0.24584, abs=1e-5)
    assert closed.fk_pn_barrier_bare(900.0) == pytest.approx(64 * math.pi ** 2 * 900 * math.exp(-30 * math.pi ** 2),
                                                             rel=1e-4)
    kink = closed.fk_static_kink(1.0)
    assert kink.displacements.size % 2 == 0 and np.all(np.diff(kink.displacements) <= 0)
    assert kink.displacements + kink.displacements[::-1] == pytest.approx(2 * math.pi)
    top = closed.fk_static_kink(1.0, saddle=True)
    assert top.displacements[top.displacements.size // 2] == math.pi
    for call in (lambda: closed.fk_phonon_frequency(0.0, 1.0), lambda: closed.fk_sg_kink_energy(-1.0),
                 lambda: closed.fk_sg_breather_energy(1.0, 1.0), lambda: closed.fk_pn_barrier(9.5),
                 lambda: closed.fk_static_kink(2.0e4), lambda: closed.fk_pn_barrier_bare(0.0)):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize(("model", "issue"), [("PM-216", "21.D.2"), ("PM-170", "21.D.3")])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    assert f"REGISTRY_ISSUES {issue}" in " ".join(BLOCKED[model].split())
    assert "Nothing was implemented" in BLOCKED[model]
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
