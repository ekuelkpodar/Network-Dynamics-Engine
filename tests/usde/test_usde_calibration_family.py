"""D22 with UNDE PM-003 and an unknown network: the graph-family (nuisance sampling) approach.

A smoke test of the interface (tiny network, 4 realisations, no profiles): it checks what the
result states about the approach and its assumptions, not the accuracy of the estimates.
"""

from __future__ import annotations

from pathlib import Path


def test_usde_calibration_unknown_network_graph_family(tmp_path: Path) -> None:
    from usde.inference.demos import _run, network_epidemic

    data = network_epidemic(0, n_nodes=200, t_end=40, root=tmp_path)
    res, _ = _run(data["root"], data["dataset"],
                  {"model": "unde:PM-003", "network": "graph-family:erdos_renyi",
                   "graph_args": {"mean_degree": [6.0, 10.0]}, "n_nodes": 200, "n_realisations": 4,
                   "observed": {"cases": "incidence", "I": "prevalence"}, "initial": 10, "n_search": 16, "n_starts": 1,
                   "profiles": False, "n_draws": 10}, seed=0)
    net = res.details["network_approach"]
    assert net["approach"].startswith("graph family") and net["generator"] == "erdos_renyi"
    assert "conditional on the family" in net["assumes"] and "not identified" in net["assumes"]
    assert len(res.details["calibration"]["model_info"]["graph_args"]) == 4
    assert res.details["identifiability"]["network"]["identified"] is False
