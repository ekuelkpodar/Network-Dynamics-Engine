"""The three models of the media package (PM-044, PM-067, PM-284) are blocked:
their sources could not be read.  The service must say so and offer no run."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "issue"), [("PM-044", "22.B.1"), ("PM-067", "22.B.2"), ("PM-284", "22.B.3")])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {issue}" in reason
    assert "could not be read" in reason and "Nothing was implemented" in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
