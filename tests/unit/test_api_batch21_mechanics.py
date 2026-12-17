"""The three models of the mechanics package (PM-035, PM-133, PM-231) are
blocked: the catalogue and the web service must say so and give the reason."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "entry"), [("PM-035", "24.C.1"), ("PM-133", "24.C.2"), ("PM-231", "24.C.3")])
def test_blocked_models_of_the_package(client: TestClient, model: str, entry: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {entry}" in reason and "Nothing was implemented" in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
