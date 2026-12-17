"""The point-process package of batch 7: its three models are blocked (sources
not retrievable), and the service and the library must say so."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import unde
from unde.api.app import create_app
from unde.models.catalogue import BLOCKED, SPECS


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize("model_id", ["PM-097", "PM-260", "PM-083"])
def test_model_is_blocked(client: TestClient, model_id: str) -> None:
    assert model_id in BLOCKED and model_id not in {s.id for s in SPECS}
    detail = client.get(f"/api/models/{model_id}").json()
    assert detail["spec"] is None and detail["state"] == "blocked"
    assert "could not be read" in detail["blocked_reason"]
    with pytest.raises(KeyError, match="not implemented"):
        unde.models.get(model_id)
