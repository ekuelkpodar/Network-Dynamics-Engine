"""The network-recovery benchmark harness: grid, one real case end to end, tables."""

from __future__ import annotations

from pathlib import Path

import pytest

from usde.benchmarks import network_recovery as nb


def test_usde_network_benchmark_grid() -> None:
    full = nb.cases()
    assert len(full) == len(nb.SYSTEMS) * len(nb.GRAPHS) * len(nb.NOISE_LEVELS) * len(nb.SEEDS)
    assert {c.graph for c in full} == {"erdos_renyi", "barabasi_albert"}
    assert {c.noise for c in full} == {0.0, 0.01}
    assert {c.seed for c in full} == {0, 1, 2}
    quick = nb.cases(quick=True)
    assert len(quick) == 2 and all(c.n == 20 and c.noise == 0.0 for c in quick)
    assert len({c.dataset_id for c in full}) == len(full)


def test_usde_network_benchmark_diffusion_case(tmp_path: Path) -> None:
    """One quick case through the synthetic factory and both engines (truth from the manifest)."""
    rows = nb.run_case(nb.NetCase("graph-diffusion", "erdos_renyi", 20, 0.0, 0), tmp_path)
    by = {r["task"]: r for r in rows}
    assert not by["D15"].get("error") and not by["D14"].get("error")
    assert by["D15"]["recall"] == 1.0 and by["D15"]["precision"] >= 0.9 and by["D15"]["pr_auc"] >= 0.9
    assert by["D14"]["recovered"] is True
    md = nb.to_markdown(rows)
    assert "D15 network reconstruction" in md and "D14 network dynamics discovery" in md
    assert md.count("\n| D1") == 2


@pytest.mark.slow
def test_usde_network_benchmark_quick_run() -> None:
    rows = nb.run(quick=True)
    assert len(rows) == 4
    assert all(not r.get("error") for r in rows)
