"""``/api/lab`` endpoints for the freight-hub experiment."""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from unde.api import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


def test_policies_and_compare(client):
    assert set(client.get("/api/lab/freight/policies").json()) >= {"no-transfers", "transfers-6h-fixed"}
    rows = client.get("/api/lab/freight/compare", params={"capacity2": 90}).json()
    assert all(r["outstanding"] >= 600 - 1e-7 for r in rows)
    assert client.get("/api/lab/freight/compare", params={"dt": 0.7}).status_code == 422


def test_run_and_replay(client):
    r = client.post("/api/lab/freight", json={"policy": "no-transfers"})
    assert r.status_code == 200
    res = r.json()
    assert res["values"]["outstanding"] == pytest.approx(1020.0)
    assert res["units"]["work"] == "load" and res["input_digest"]
    again = client.post("/api/lab/freight/replay", json={"result": res}).json()
    assert again["identical"] and again["input_digest"] == res["input_digest"]


def test_series_and_staffing(client):
    r = client.post("/api/lab/freight", json={"policy": "transfers-2h", "keep_series": True,
                                              "config": {"staffing": {"enabled": True, "T": 2.0, "L": 2.0}}}).json()
    assert len(r["values"]["series"]["t"]) == 385
    assert "transfers excluded" in r["warnings"][0]


@pytest.mark.parametrize("body", [
    {"policy": "teleport"},
    {"config": {"dt": 0.7}},
    {"config": {"arrivals": [1.0]}},
    {"config": {"colour": "red"}},
    {"policy": "transfers-2h", "config": {"transfer": {"delay": 3.0}}},
    {"config": {"horizon": 48.0, "dt": 0.0001}},
])
def test_bad_requests_are_refused(client, body):
    assert client.post("/api/lab/freight", json=body).status_code == 422
