"""D14 task network-and-dynamics (Task 4, WP-S6 part B): alternating D15 and D14 on node series alone.

Stated tolerances (fixed before running): on noise-free graph diffusion (n = 15) and
Kuramoto (n = 12, started from the diffusive coupling) the edges have F1 >= 0.9 and the
recommended coupling is exactly the true term.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from usde.benchmarks import task4
from usde.discovery.base import Cancelled, RunContext
from usde.discovery.network.dynamics import NetworkDynamicsEngine
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

ENGINE = NetworkDynamicsEngine()


def _cfg(options: dict[str, Any], task: str = "network-and-dynamics") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D14", dataset=DatasetRef(dataset_id="any"),
                                  objective=DiscoveryObjective(task=task),  # type: ignore[arg-type]
                                  options=options, seed=0)


def _f1(found: list[list[Any]], truth: set[tuple[str, str]]) -> float:
    f = {tuple(sorted(e[:2])) for e in found}
    tp = len(f & truth)
    return 0.0 if not tp else 2 * tp / (len(f) + len(truth))


@pytest.fixture(scope="module")
def diffusion() -> tuple[Any, set[tuple[str, str]]]:
    return task4.simulate("graph-diffusion", 0)


@pytest.fixture(scope="module")
def kuramoto() -> tuple[Any, set[tuple[str, str]]]:
    return task4.simulate("kuramoto", 0)


def test_usde_joint_recovers_graph_diffusion(diffusion: tuple[Any, set[tuple[str, str]]]) -> None:
    data, truth = diffusion
    res = ENGINE.run(data, _cfg({"trajectory_column": "run"}), RunContext())
    d = res.details
    assert _f1(d["edges"], truth) >= 0.9
    assert list(d["recommended_terms"]["x"]["coupling"]) == ["x_j - x_i"]
    assert d["converged"] and d["evidence_status"] == "inferred" and d["task"] == "network-and-dynamics"
    assert {"method", "null_model", "seed", "assumptions"} <= set(d)
    assert [h["step"] for h in d["history"]][:3] == ["D15", "D14", "D15"]
    assert all("every edge has weight 1" in " ".join(e["assumptions"]) for e in d["inferred_edges"])
    assert "non-identifiable" in {w.code for w in res.warnings}
    assert res.candidates and res.recommended_id
    # same input, same output
    again = ENGINE.run(data, _cfg({"trajectory_column": "run"}), RunContext())
    assert again.details["edges"] == d["edges"] and again.details["coupling_term"] == d["coupling_term"]


def test_usde_joint_finds_kuramoto_from_a_diffusive_start(kuramoto: tuple[Any, set[tuple[str, str]]]) -> None:
    data, truth = kuramoto
    res = ENGINE.run(data, _cfg({"trajectory_column": "run", "node_intercepts": "per-node"}), RunContext())
    d = res.details
    assert d["history"][0]["coupling_term"] == "theta_j - theta_i"
    assert list(d["recommended_terms"]["theta"]["coupling"]) == ["sin(theta_j - theta_i)"]
    assert _f1(d["edges"], truth) >= 0.9 and d["rounds"] >= 2
    # one round is not enough to see the fixed point
    one = ENGINE.run(data, _cfg({"trajectory_column": "run", "node_intercepts": "per-node", "max_iterations": 1}),
                     RunContext())
    assert not one.details["converged"] and "not-converged" in {w.code for w in one.warnings}


def test_usde_joint_refusals_and_cancellation(diffusion: tuple[Any, set[tuple[str, str]]]) -> None:
    data, _ = diffusion
    for opts, match in [({"nonsense": 1}, "unknown option"), ({"max_iterations": 0}, "max_iterations"),
                        ({"threshold": -1}, "threshold"), ({"initial_coupling": "x_i"}, "depend on x_j"),
                        ({"target_state": "y"}, "not one of the states")]:
        comp = ENGINE.check_compatibility(data, _cfg({"trajectory_column": "run", **opts}))
        assert not comp.compatible and any(match in r for r in comp.reasons), (opts, comp.reasons)
        with pytest.raises(ValueError, match="cannot run"):
            ENGINE.run(data, _cfg({"trajectory_column": "run", **opts}), RunContext())
    import unde

    from usde.ingestion.readers import read
    from usde.schemas import ReaderConfig

    net = read(b"a b\nb c\n", "g.edgelist", ReaderConfig())
    assert not ENGINE.check_compatibility(net, _cfg({})).compatible
    two = read(b"t,x_0,x_1,x_2,y_0,y_1,y_2\n" + b"".join(f"{i},{i},1,2,3,4,{i}\n".encode() for i in range(40)),
               "two.csv", ReaderConfig(time_column="t"))
    comp = ENGINE.check_compatibility(two, _cfg({}))
    assert not comp.compatible and any("one state only" in r for r in comp.reasons)
    with pytest.raises(Cancelled):
        ENGINE.run(data, _cfg({"trajectory_column": "run"}), RunContext(cancelled=lambda: True))
    assert ENGINE.estimate_resources(data, _cfg({"trajectory_column": "run"})).seconds > 0
    assert unde  # the graphs come from UNDE


def test_usde_joint_metadata_cli_and_bench(tmp_path: Path, diffusion: tuple[Any, set[tuple[str, str]]]) -> None:
    from typer.testing import CliRunner

    from usde.cli import app

    meta = ENGINE.metadata()
    assert "initial_coupling" in meta.options and "max_iterations" in meta.options
    assert any(x.startswith("network-and-dynamics:") for x in meta.limitations)
    assert "task4" in meta.status_reason
    data, _ = diffusion
    assert data.frame is not None
    csv = tmp_path / "nodes.csv"
    data.frame.to_csv(csv, index=False)
    runner = CliRunner()
    res = runner.invoke(app, ["dataset", "import", str(csv), "--time-column", "t", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    dsid = res.output.split()[0]
    res = runner.invoke(app, ["discover", "network-and-dynamics", dsid, "--trajectory-column", "run",
                              "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    row = task4.Row("graph-diffusion", 0, 0.0, f1=1.0, coupling=["x_j - x_i"])
    assert row.passed and row.checked and not task4.Row("kuramoto", 0, 0.0, f1=1.0, coupling=["x_j - x_i"]).passed
    assert not task4.Row("graph-diffusion", 0, 0.01, f1=0.5).checked
    s = task4.summary([row])
    assert s["quick"] and "graph-diffusion" in task4.to_markdown([row])


def test_usde_joint_never_imports_the_synthetic_factory() -> None:
    import usde

    path = Path(usde.__file__).parent / "discovery" / "network" / "joint.py"
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] + [a.name for a in node.names]
        elif isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        else:
            continue
        assert not any("synthetic" in m or "manifest" in m for m in mods), mods
