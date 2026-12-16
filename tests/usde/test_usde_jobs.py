"""Job runner: separate processes, limits, cancellation, queueing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from usde.datasets import DatasetStore
from usde.jobs import JobManager
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective


def _hang(root: str, exp_id: str, flag: Any, memory_bytes: int | None) -> None:
    """A job process that ignores cancellation and the deadline (to test the watchdog)."""
    from usde.experiments import ExperimentStore

    store = ExperimentStore(Path(root))
    exp = store.get(exp_id)
    store._save(exp.model_copy(update={"status": "running"}))
    time.sleep(600)


def _cooperative(root: str, exp_id: str, flag: Any, memory_bytes: int | None) -> None:
    """A job process that stops when the cancel flag is set."""
    from usde.experiments import ExperimentStore

    store = ExperimentStore(Path(root))
    store._save(store.get(exp_id).model_copy(update={"status": "running"}))
    while not flag.value:
        time.sleep(0.05)
    store.mark(exp_id, "cancelled", "cancelled")


def _cfg(engine: str = "D01", limit: float = 60.0, backends: list[str] | None = None) -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id=engine, dataset=DatasetRef(dataset_id="quad-data"),
                                  objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=["x"]),
                                  backends=backends or ["templates"], time_limit_s=limit)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from usde.discovery import catalogue as cat

    # the watchdog tests replace the job process; the engine is only checked in this process
    monkeypatch.setitem(cat._FACTORIES, "D01", "test_usde_experiments:FakeEngine")
    monkeypatch.setitem(cat._STATUS, "D01", ("experimental", "test engine"))
    x = np.linspace(-2, 2, 120)
    csv = "x,y\n" + "".join(f"{a},{2.5 * a * a - 1}\n" for a in x)
    DatasetStore(tmp_path / "datasets").import_bytes(csv.encode(), "quad.csv", dataset_id="quad-data")
    return tmp_path


def test_usde_jobs_watchdog_kills_after_time_limit_and_grace(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("usde.jobs.GRACE_S", 1.0)
    jm = JobManager(root, target=_hang, poll_s=0.05)
    try:
        exp = jm.submit(_cfg(limit=1.0))
        st = jm.wait(exp.id, timeout=60)
        assert st["status"] == "failed" and "wall-time limit" in (st["error"] or "")
    finally:
        jm.shutdown()


def test_usde_jobs_cancel_is_cooperative_then_forced(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("usde.jobs.GRACE_S", 1.0)
    jm = JobManager(root, target=_cooperative, poll_s=0.05)
    try:
        exp = jm.submit(_cfg())
        time.sleep(1.5)
        jm.cancel(exp.id)
        assert jm.wait(exp.id, timeout=60)["status"] == "cancelled"
    finally:
        jm.shutdown()
    jm = JobManager(root, target=_hang, poll_s=0.05)
    try:
        exp = jm.submit(_cfg())
        time.sleep(1.5)
        jm.cancel(exp.id)
        st = jm.wait(exp.id, timeout=60)
        assert st["status"] == "cancelled" and st["killed"] == "cancel grace period exceeded"
    finally:
        jm.shutdown()


def test_usde_jobs_queue_runs_at_most_two(root: Path) -> None:
    jm = JobManager(root, target=_cooperative, poll_s=0.05)
    try:
        ids = [jm.submit(_cfg()).id for _ in range(3)]
        time.sleep(1.0)
        assert [jm.status(i)["status"] for i in ids].count("queued") == 1
        third = jm.cancel(ids[2])
        assert third["status"] == "cancelled"
        for i in ids[:2]:
            jm.cancel(i)
            assert jm.wait(i, timeout=60)["status"] == "cancelled"
    finally:
        jm.shutdown()


@pytest.mark.slow
def test_usde_jobs_run_d11_in_a_separate_process(root: Path) -> None:
    jm = JobManager(root)
    try:
        exp = jm.submit(_cfg("D11", backends=["templates", "sparse"]))
        st = jm.wait(exp.id, timeout=300)
        assert st["status"] == "succeeded", st
        assert jm.store.result(exp.id).recommended_id is not None
    finally:
        jm.shutdown()
