"""D22 with UNDE PM-003: known network, unknown network (mean-field, graph family).

Tolerances stated before running these tests:

* full demo (1000-node ER graph, mean degree 8, 20 realisations, profiles; marked slow):
  beta and gamma within 15 % relative error of the truth;
* fast variant (500 nodes, 10 realisations, no profiles): beta and gamma within 25 %
  (a smaller network has relatively larger stochastic fluctuations);
* the 90 % predictive band (one stochastic realisation per draw plus Poisson noise)
  covers at least half of the held-out days.

Profile intervals of stochastic models are NOT required to contain the truth: the
likelihood ignores the variability between realisations, so they are optimistic (see
docs/AUTOUNDE.md); the tests check only that they are reported.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from usde.inference.demos import demo_known_network, demo_unknown_network


def _check_known(out: dict, tol: float) -> None:  # type: ignore[type-arg]
    rel = out["relative_error"]
    assert rel["beta"] < tol and rel["gamma"] < tol, (out["estimates"], out["truth"])
    res = out["result"]
    net = res.details["network_approach"]
    assert net["approach"] == "known network" and net["source"].startswith("graph dataset")
    assert net["n_nodes"] == out["truth"]["n_nodes"]
    cal = res.details["calibration"]
    assert cal["deterministic"] is False and cal["n_realisations"] == out["options"]["n_realisations"]
    assert "common random numbers" in cal["model_info"]["simulation"]
    assert res.details["predictive"]["coverage"] >= 0.5
    ident = res.details["identifiability"]
    assert ident["network"]["identified"] is False
    assert "not inferred" in ident["network"]["statement"]
    assert set(res.details["observation_model"]) == {"cases", "I"}


def test_usde_calibration_known_network_fast(tmp_path: Path) -> None:
    out = demo_known_network(seed=0, n_nodes=500, n_realisations=10, profiles=False, n_search=32, n_draws=20,
                             root=tmp_path)
    _check_known(out, 0.25)


@pytest.mark.slow
def test_usde_calibration_known_network_demo(tmp_path: Path) -> None:
    out = demo_known_network(seed=0, root=tmp_path)
    _check_known(out, 0.15)
    cal = out["result"].details["calibration"]
    for p in cal["parameters"]:
        assert p["low"] is not None and p["high"] is not None and p["low"] <= p["value"] <= p["high"]
    assert {pr["name"] for pr in cal["profiles"]} == {"beta", "gamma"}


def test_usde_calibration_unknown_network_mean_field(tmp_path: Path) -> None:
    out = demo_unknown_network(seed=0, n_nodes=500, root=tmp_path)
    mf = out["mean_field"]
    res = mf["result"]
    assert mf["network_approach"]["approach"] == "mean-field"
    assert "well-mixed" in mf["network_approach"]["assumes"]
    ident = mf["identifiability"]
    assert ident["network"]["identified"] is False
    assert "network is not identified" in ident["network"]["statement"]
    assert any("not identified" in s for s in ident["summary"])
    assert any(w.code == "network-assumed" for w in res.warnings)
    est = {p["name"] for p in res.details["calibration"]["parameters"]}
    assert "beta_mf" in est and "beta" not in est  # per-edge beta is not reported without the mean degree
    assert {c["name"] for c in ident["combinations"]} == {"growth_rate"}
