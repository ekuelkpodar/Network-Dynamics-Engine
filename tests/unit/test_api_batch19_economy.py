"""The three input-output models of batch 19 (PM-092, PM-139, PM-093) are
blocked because their sources could not be read: the catalogue and the web
service must say so, and none of them may be offered as a model to run."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "entry"), [("PM-092", "22.F.1"), ("PM-139", "22.F.2"),
                                              ("PM-093", "22.F.3")])
def test_blocked_models_of_the_package(client: TestClient, model: str, entry: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    assert f"REGISTRY_ISSUES {entry}" in BLOCKED[model] and "Nothing was built" in BLOCKED[model]
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
