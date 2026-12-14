"""The three models of the batch-19 swarms package (PM-063, PM-288, PM-194)
are blocked: the catalogue and the web service say so and give the reason."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from unde.api.app import create_app
from unde.models import BLOCKED, get, implemented


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(web_dist="/nonexistent", data_dir=tmp_path_factory.mktemp("data")))


@pytest.mark.parametrize(("model", "issue", "words"), [
    ("PM-063", "22.E.1", "Nothing was implemented"),
    ("PM-288", "22.E.2", "not kept"),
    ("PM-194", "22.E.3", "Nothing was implemented"),
])
def test_blocked_models_of_the_package(client: TestClient, model: str, issue: str, words: str) -> None:
    assert model in BLOCKED and model not in {s.id for s in implemented()}
    reason = " ".join(BLOCKED[model].split())
    assert f"REGISTRY_ISSUES {issue}" in reason and words in reason
    detail = client.get(f"/api/models/{model}").json()
    assert detail["state"] == "blocked" and detail["blocked_reason"] == BLOCKED[model]
    with pytest.raises(KeyError):
        get(model)
