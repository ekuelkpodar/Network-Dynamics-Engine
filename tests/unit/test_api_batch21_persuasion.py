"""The persuasion package of batch 21 adds no model: its three registry rows
are blocked, and the service must say so with the recorded reason."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(
    ("model", "issue", "why"),
    [("PM-008", "24.A.1", "could not be read"),
     ("PM-022", "24.A.2", "cites no source"),
     ("PM-172", "24.A.3", "could not be read")],
)
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str, why: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {issue}" in reason
    assert why in reason and "Nothing was implemented" in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
