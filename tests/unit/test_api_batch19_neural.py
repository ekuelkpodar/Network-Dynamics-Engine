"""The three models of the neural package (PM-123, PM-218, PM-220) are
blocked: the catalogue gives the reason and the service reports it."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "issue"),
                         [("PM-123", "22.D.1"), ("PM-218", "22.D.2"), ("PM-220", "22.D.3")])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    assert f"REGISTRY_ISSUES {issue}" in " ".join(BLOCKED[model].split())
    assert "Nothing was implemented" in BLOCKED[model]
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
