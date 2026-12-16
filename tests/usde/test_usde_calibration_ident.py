"""Identifiability in the early epidemic: beta and gamma are not separately identified, the growth rate is.

Design (stated before running the test): km-sir with beta 0.5, gamma 0.25, i0 1e-4 in a
population of 1e5, daily incidence with Poisson noise, observed only until 1 % of the
population has been infected (the exponential phase). Theory: there I(t) ~ i0 exp(r t)
with r = beta S0 - gamma, so only r (and the incidence scale) is determined. Expected:
beta and gamma both flagged not identified (flat profile or an interval reaching a search
bound), the growth rate identified with a 95 % interval that contains the truth and is
narrower than half the true value.
"""

from __future__ import annotations

from pathlib import Path

from usde.inference.demos import demo_early_identifiability


def test_usde_calibration_early_epidemic_identifiability(tmp_path: Path) -> None:
    out = demo_early_identifiability(seed=0, root=tmp_path)
    truth = out["truth"]
    rep = out["identifiability"]
    cal = out["result"].details["calibration"]
    profiles = {p["name"]: p for p in cal["profiles"]}
    for k in ("beta", "gamma"):
        assert k in rep["not_identified"], (k, profiles[k])
        p = profiles[k]
        assert p["flat"] or p["low_at_bound"] or p["high_at_bound"]
    combo = {c["name"]: c for c in rep["combinations"]}["growth_rate"]
    assert combo["identified"], combo
    assert combo["low"] <= truth["growth_rate"] <= combo["high"], (combo, truth)
    assert (combo["high"] - combo["low"]) < 0.5 * truth["growth_rate"]
    assert "growth_rate" in " ".join(rep["summary"])
    # flat profiles are reported as a serious warning by the engine
    if rep["flat"]:
        assert any(w.code == "non-identifiable" and w.severity == "serious" for w in out["result"].warnings)
