"""HTTP round trip through unde.api.create_app with the USDE router mounted."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import unde
from fastapi.testclient import TestClient

from unde.api import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(data_dir=tmp_path))


def _csv() -> bytes:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, 200)
    y = 2.5 * x**2 - 1.0
    return ("x,y\n" + "".join(f"{a},{b}\n" for a, b in zip(x, y, strict=True))).encode()


def test_usde_api_meta_still_served_and_usde_mounted(client: TestClient) -> None:
    meta = client.get("/api/meta")
    assert meta.status_code == 200 and meta.json()["n_models"] == len(unde.load_registry().models)
    engines = client.get("/api/usde/discovery/engines").json()
    assert len(engines) == 40
    assert [e["id"] for e in engines if e["status"] == "implemented"] == ["D11", "D12", "D14", "D15", "D16", "D21", "D22", "D27"]


def test_usde_api_dataset_round_trip(client: TestClient) -> None:
    r = client.post("/api/usde/datasets?filename=quad.csv&name=quadratic&dataset_id=quad-data", content=_csv())
    assert r.status_code == 200, r.text
    version = r.json()["version"]["version"]
    assert [d["id"] for d in client.get("/api/usde/datasets").json()] == ["quad-data"]
    assert client.get("/api/usde/datasets/quad-data").json()["versions"][0]["version"] == version
    prev = client.get("/api/usde/datasets/quad-data/preview?n=5").json()
    assert len(prev["rows"]) == 5
    prof = client.get("/api/usde/datasets/quad-data/profile").json()
    assert "markdown" in prof and "findings" in prof
    assert client.get("/api/usde/datasets/nope-data").status_code == 404


def test_usde_api_refuses_bad_uploads(client: TestClient) -> None:
    assert client.post("/api/usde/datasets?filename=evil.pkl", content=b"\x80\x04K\x01.").status_code == 422
    assert client.post("/api/usde/datasets?filename=a.csv&dataset_id=../x", content=b"a,b\n1,2\n").status_code == 422


def test_usde_api_unbuilt_engine_is_refused(client: TestClient) -> None:
    client.post("/api/usde/datasets?filename=quad.csv&dataset_id=quad-data", content=_csv())
    cfg = {"engine_id": "D40", "dataset": {"dataset_id": "quad-data"},
           "objective": {"task": "symbolic-regression", "target": "y", "inputs": ["x"]}}
    assert client.post("/api/usde/discovery/jobs", json={"configuration": cfg}).status_code == 422
    assert client.post("/api/usde/discovery/compatibility", json=cfg).status_code == 422


@pytest.mark.slow
def test_usde_api_symbolic_job_and_report(client: TestClient) -> None:
    client.post("/api/usde/datasets?filename=quad.csv&dataset_id=quad-data", content=_csv())
    cfg = {"engine_id": "D11", "dataset": {"dataset_id": "quad-data"},
           "objective": {"task": "symbolic-regression", "target": "y", "inputs": ["x"]},
           "backends": ["templates", "sparse"], "time_limit_s": 120}
    compat = client.post("/api/usde/discovery/compatibility", json=cfg).json()
    assert compat["compatible"], compat
    job = client.post("/api/usde/discovery/jobs", json={"configuration": cfg, "name": "quad"}).json()
    end = time.monotonic() + 180
    status = {}
    while time.monotonic() < end:
        status = client.get(f"/api/usde/discovery/jobs/{job['id']}").json()
        if status["status"] in ("succeeded", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert status["status"] == "succeeded", status
    exp = client.get(f"/api/usde/experiments/{job['id']}").json()
    assert exp["label"] == "candidate (not a verified UNDE model)"
    assert all(c["evidence_status"] == "candidate" for c in exp["result"]["candidates"])
    md = client.get(f"/api/usde/experiments/{job['id']}/report?format=md")
    assert md.status_code == 200 and "## Recommended equation" in md.text
    page = client.get(f"/api/usde/experiments/{job['id']}/report?format=html")
    assert "<script" not in page.text.lower()
    assert [e["id"] for e in client.get("/api/usde/experiments").json()] == [job["id"]]


def test_usde_api_model_selection_route_runs_only_the_arena(client: TestClient) -> None:
    cfg = {"engine_id": "D11", "dataset": {"dataset_id": "nope"},
           "objective": {"task": "symbolic-regression", "target": "y"}}
    r = client.post("/api/usde/model-selection/jobs", json={"configuration": cfg})
    assert r.status_code == 422 and "arena" in r.json()["detail"]
