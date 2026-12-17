"""Growth processes and rule comparison (WP-S5, D-25)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from usde.expressions import Binary, Const, Unary, Var, parse, to_dict
from usde.structure.growth import (
    DIST_CAP,
    N_PROBE,
    GrowthRule,
    choice_probabilities,
    growth_edge_count,
    mean_total_variation,
    rule_from_spec,
    simulate,
    size_from_graph,
)
from usde.structure.growth_select import classify, probe_states

DEG = Var("deg")


def _degrees(g) -> np.ndarray:  # type: ignore[no-untyped-def]
    return np.diff(np.asarray(g.indptr))


def _simple(g) -> bool:  # type: ignore[no-untyped-def]
    a = g.to_scipy()
    return bool(a.diagonal().sum() == 0 and a.max() <= 1 and (a != a.T).nnz == 0)


def test_usde_growth_process_preferential_attachment_has_the_ba_edge_count_and_minimum_degree() -> None:
    r = GrowthRule("growth", DEG, 300, 3)
    g = simulate(r, 0)
    assert g.n_edges == growth_edge_count(300, 3) == r.n_edges == 3 * 297 + 3
    assert _degrees(g).min() == 3 and _simple(g)
    # a hub emerges under preferential attachment, not under uniform attachment
    assert _degrees(g).max() > 2 * _degrees(simulate(GrowthRule("growth", Const(1.0), 300, 3), 0)).max()


def test_usde_edge_process_constant_rule_is_g_n_m() -> None:
    n, m = 400, 1200
    degs = np.concatenate([_degrees(simulate(GrowthRule("edge", Const(1.0), n, m), s)) for s in range(5)])
    g = simulate(GrowthRule("edge", Const(1.0), n, m), 0)
    assert g.n_edges == m and _simple(g)
    # G(n, M) degrees are close to Poisson(2M/n) for this size
    lam = 2 * m / n
    k = np.arange(15)
    expected = stats.poisson.pmf(k, lam) * degs.size
    observed = np.array([(degs == x).sum() for x in k])
    assert np.abs(observed - expected).sum() / degs.size < 0.06
    assert abs(degs.mean() - lam) < 1e-9


def test_usde_growth_weights_zero_negative_nan_and_overflow() -> None:
    n = 120
    for w in (Const(0.0), Const(-1.0), Binary("div", Const(0.0), Const(0.0)), Unary("exp", Binary("mul", Const(900.0), DEG))):
        g = simulate(GrowthRule("growth", w, n, 2), 1)
        assert g.n_edges == growth_edge_count(n, 2) and _simple(g)
    st = {"deg": np.array([1.0, 2.0, 3.0])}
    assert np.allclose(choice_probabilities(Const(-1.0), st), 1 / 3)
    p = choice_probabilities(Unary("exp", Binary("mul", Const(900.0), DEG)), st)
    assert np.isfinite(p).all() and abs(p.sum() - 1) < 1e-12


def test_usde_growth_is_deterministic_and_dist_only_when_used(monkeypatch: pytest.MonkeyPatch) -> None:
    r = GrowthRule("growth", DEG, 150, 2)
    a, b = simulate(r, 5), simulate(r, 5)
    assert a.fingerprint() == b.fingerprint() and simulate(r, 6).fingerprint() != a.fingerprint()
    import usde.structure.growth as growth

    calls = {"n": 0}
    real = growth._bfs

    def counting(*args):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        return real(*args)

    monkeypatch.setattr(growth, "_bfs", counting)
    simulate(r, 5)
    assert calls["n"] == 0
    simulate(GrowthRule("growth", Binary("div", DEG, Var("dist")), 150, 2), 5)
    assert calls["n"] > 100
    states: list[dict[str, np.ndarray]] = []
    simulate(r, 5, probe=states)
    assert len(states) == N_PROBE and all(set(s) == {"deg", "age", "dist"} for s in states)
    assert all(s["dist"].max() <= DIST_CAP and 0 < s["age"].min() and s["age"].max() <= 1 for s in states)


def test_usde_growth_rule_refusals_and_spec_round_trip() -> None:
    with pytest.raises(ValueError, match="variables"):
        GrowthRule("growth", Var("deg_b"), 100, 2)
    with pytest.raises(ValueError, match="unknown growth process"):
        GrowthRule("preferential", DEG, 100, 2)
    with pytest.raises(ValueError, match="m must be"):
        GrowthRule("growth", DEG, 100, 100)
    with pytest.raises(ValueError, match="edge count"):
        GrowthRule("edge", Const(1.0), 10, 46)
    with pytest.raises(ValueError, match="n must be"):
        GrowthRule("edge", Const(1.0), 2, 1)
    r = GrowthRule("edge", parse("deg_b*dist + 1", variables={"deg_b", "dist"}), 100, 300)
    assert rule_from_spec(r.spec()) == r
    for bad in ({**r.spec(), "process": "growth"}, {**r.spec(), "extra": 1}, {**r.spec(), "variables": ["x"]},
                {**r.spec(), "weight": {"type": "call", "name": "os.system"}}, "edge"):
        with pytest.raises(ValueError):
            rule_from_spec(bad)
    assert size_from_graph("growth", 500, 1494) == 3 and size_from_graph("edge", 500, 1494) == 1494
    assert to_dict(rule_from_spec(r.spec()).weight) == r.spec()["weight"]


def test_usde_growth_behavioural_equivalence_and_known_forms() -> None:
    rule = GrowthRule("growth", DEG, 300, 3)
    states = probe_states(rule, 0)
    assert len(states) == 3 * N_PROBE
    assert mean_total_variation(DEG, Binary("mul", Const(2.0), DEG), states) < 1e-12
    assert mean_total_variation(DEG, Binary("add", DEG, Const(0.01)), states) < 0.01
    assert mean_total_variation(DEG, Const(1.0), states) > 0.2
    c = classify(rule, states)
    assert c["form"] == "linear preferential attachment" and c["tv_degree"] < 1e-12 and c["linear_offset"] == 0.0
    flat = GrowthRule("edge", Const(0.3), 300, 900)
    assert classify(flat, probe_states(flat, 0))["form"] == "constant"
    # a rule that depends on the origin's degree only is, in the edge process, the same as a constant
    origin = GrowthRule("edge", Binary("add", Var("deg_a"), Const(1.0)), 300, 900)
    assert classify(origin, probe_states(origin, 0))["form"] == "constant"
    sq = GrowthRule("growth", Binary("pow", DEG, Const(2.0)), 300, 3)
    c2 = classify(sq, probe_states(sq, 0))
    assert c2["form"] == "power preferential attachment" and c2["power_exponent"] == 2.0
    with pytest.raises(ValueError):
        mean_total_variation(DEG, DEG, [])
