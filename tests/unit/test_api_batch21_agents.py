"""The three models of the agents package (PM-095, PM-276, PM-287) are blocked:
the service lists each with its reason and refuses to run it."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "phrase", "entry"), [
    ("PM-095", "cites no source", "24.D.1"),
    ("PM-276", "in words only", "24.D.2"),
    ("PM-287", "no node ever bids", "24.D.3"),
])
def test_blocked_models_are_listed_with_their_reasons(client: TestClient, model: str, phrase: str,
                                                      entry: str) -> None:
    detail = client.get(f"/api/models/{model}")
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["spec"] is None and body["state"] == "blocked"
    assert phrase in body["blocked_reason"] and entry in body["blocked_reason"]
    started = client.post("/api/runs", json={"model": model})
    assert started.status_code == 422 and "not implemented" in started.text
