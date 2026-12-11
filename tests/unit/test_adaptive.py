"""Unit tests for the adaptive (activity-driven) substrate, the E4 engine that
runs on it and the dispatcher that puts two engines behind the code E4."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import ensemble, rerun, simulate
from unde.engines import ENGINES
from unde.engines.dispatch import RuleDispatch
from unde.engines.e4_ode import OdeEngine
from unde.engines.e4_temporal import (
    TemporalOdeEngine,
    contact_history,
    homophily_weights,
    input_links,
    rk4_step,
)
from unde.engines.e6_branching import BranchingEngine
from unde.run import LiveRun
from unde.run.results import RunResult
from unde.substrates import (
    ActivityDrivenGraph,
    TemporalGraph,
    activity_driven,
    erdos_renyi,
    from_spec,
)
from unde.substrates.adaptive import power_law_activities

PARAMS = {"K": 3.0, "alpha": 3.0, "beta": 1.0}


def _graph(n: int = 120, seed: int = 4) -> ActivityDrivenGraph:
    return activity_driven(n, 5, 2.1, 0.05, seed=seed)


# ------------------------------------------------------------- substrate
def test_generator_is_reproducible_and_rebuildable() -> None:
    a, b, c = _graph(seed=4), _graph(seed=4), _graph(seed=5)
    assert np.array_equal(a.activity, b.activity) and a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != c.fingerprint()
    assert a.kind == "adaptive" and a.n_nodes == 120 and a.n_edges == 0 and a.directed
    assert a.activity.min() >= 0.05 and a.activity.max() <= 1.0
    again = from_spec(a.spec.to_dict())  # type: ignore[union-attr]
    assert isinstance(again, ActivityDrivenGraph) and again.fingerprint() == a.fingerprint()
    assert "activity_driven" in unde.graphs.GENERATORS


def test_substrate_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="at least two"):
        ActivityDrivenGraph(np.array([0.5]), 1)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ActivityDrivenGraph(np.array([0.5, 1.5, 0.1]), 1)
    with pytest.raises(ValueError, match="m must be"):
        ActivityDrivenGraph(np.array([0.5, 0.5, 0.1]), 3)
    with pytest.raises(ValueError, match="epsilon"):
        power_law_activities(10, 2.1, 0.0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least two"):
        activity_driven(1, 1, 2.1, 0.1)


def test_draw_gives_m_distinct_other_targets_per_active_node() -> None:
    g = ActivityDrivenGraph(np.array([1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0]), 3)
    rng = np.random.default_rng(1)
    seen_4 = set()
    for _ in range(200):
        ini, tgt = g.draw(rng)
        assert ini.size == tgt.size and ini.size % 3 == 0
        active = np.unique(ini)
        assert {0, 2, 7} <= set(active.tolist()) <= {0, 2, 4, 7}  # activity 0 never, 1 always
        seen_4.add(4 in active)
        for i in active:
            mine = tgt[ini == i]
            assert mine.size == 3 and np.unique(mine).size == 3 and i not in mine
    assert seen_4 == {True, False}


def test_draw_is_reproducible() -> None:
    g = _graph()
    x = np.linspace(-1, 1, g.n_nodes)

    def pref(active: np.ndarray) -> np.ndarray:
        return homophily_weights(x, active, 2.0)

    for p in (None, pref):
        a = [g.draw(np.random.default_rng(9), p) for _ in range(2)]
        assert np.array_equal(a[0][0], a[1][0]) and np.array_equal(a[0][1], a[1][1])


def test_draw_handles_infinite_and_zero_weights() -> None:
    g = ActivityDrivenGraph(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 2)
    rng = np.random.default_rng(3)
    # infinite weights come first; two of them: both are always chosen
    w = np.array([[0.0, np.inf, 1.0, 1.0, np.inf, 1.0]])
    for _ in range(50):
        _, tgt = g.draw(rng, lambda active: w)
        assert set(tgt.tolist()) == {1, 4}
    # three infinite weights for two places: every pair turns up
    w3 = np.array([[0.0, np.inf, 1.0, np.inf, np.inf, 1.0]])
    pairs = {tuple(sorted(g.draw(rng, lambda active: w3)[1].tolist())) for _ in range(200)}
    assert pairs == {(1, 3), (1, 4), (3, 4)}
    # zero weight: never chosen; too few positive weights: an error, not a silent choice
    w0 = np.array([[5.0, 0.0, 1.0, 1.0, 0.0, 1.0]])
    for _ in range(50):
        _, tgt = g.draw(rng, lambda active: w0)
        assert not {0, 1, 4} & set(tgt.tolist())
    with pytest.raises(ValueError, match="fewer than m"):
        g.draw(rng, lambda active: np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="non-negative"):
        g.draw(rng, lambda active: np.array([[0.0, 1.0, -1.0, 1.0, 1.0, 1.0]]))


def test_temporal_network_of_plain_activity_driven_process() -> None:
    g = _graph(60)
    t = g.temporal(50, dt=0.5, seed=2)
    assert isinstance(t, TemporalGraph) and t.directed and t.n_nodes == 60
    assert t.fingerprint() == g.temporal(50, dt=0.5, seed=2).fingerprint()
    assert t.fingerprint() != g.temporal(50, dt=0.5, seed=3).fingerprint()
    assert t.n_contacts % g.m == 0 and t.span[1] <= 49 * 0.5
    # each step's contacts are those of draw() with the same generator stream
    rng = np.random.Generator(np.random.PCG64(2))
    ini, tgt = g.draw(rng)
    first = t.time == 0.0
    assert np.array_equal(t.src[first], ini) and np.array_equal(t.dst[first], tgt)
    assert g.temporal(0).n_contacts == 0
    assert g.nodes_only().n_nodes == 60 and g.nodes_only().n_edges == 0


# ------------------------------------------------------------ engine parts
def test_input_links_directions_and_duplicates() -> None:
    ini = np.array([0, 0, 2, 2])
    tgt = np.array([1, 2, 0, 3])
    rows, cols = input_links(4, ini, tgt, np.array([False, True, True, False]))
    got = set(zip(rows.tolist(), cols.tolist(), strict=True))
    # (receiver, sender): 1<-0, 2<-0, 0<-2 (reciprocated and also contacted: once), 3<-2
    assert got == {(1, 0), (2, 0), (0, 2), (3, 2)} and rows.size == 4


def test_rk4_step_without_input_is_the_rk4_decay_factor() -> None:
    x = np.array([1.0, -2.0, 0.5])
    none = np.empty(0, np.int64)
    dt = 0.1
    factor = 1 - dt + dt**2 / 2 - dt**3 / 6 + dt**4 / 24
    assert np.allclose(rk4_step(x, none, none, 3.0, 2.0, dt), factor * x, rtol=1e-15)


# ----------------------------------------------------------------- engine
def test_engine_is_reproducible_and_seeds_differ() -> None:
    g = _graph()
    a = simulate("PM-112", g, PARAMS, seed=7, max_time=2.0)
    b = simulate("PM-112", g, PARAMS, seed=7, max_time=2.0)
    c = simulate("PM-112", g, PARAMS, seed=8, max_time=2.0)
    assert np.array_equal(a.node["final_opinion"], b.node["final_opinion"])
    for k in ("t", "src", "dst"):
        assert np.array_equal(a.events[k], b.events[k])
    assert contact_history(a).fingerprint() == contact_history(b).fingerprint()
    assert contact_history(a).fingerprint() != contact_history(c).fingerprint()
    assert a.stop_reason == "time-limit" and a.scalars["duration"] == pytest.approx(2.0)
    assert a.scalars["n_time_steps"] == 200 and a.t.size == 201
    assert a.scalars["states"] == ["negative", "neutral", "positive"]
    assert np.array_equal(a.node["initial_opinion"], np.linspace(-1, 1, g.n_nodes))
    counts = a.series["negative"] + a.series["neutral"] + a.series["positive"]
    assert np.all(counts == g.n_nodes)


def test_ensemble_member_equals_single_run_and_rerun(tmp_path) -> None:  # type: ignore[no-untyped-def]
    g = _graph()
    e = ensemble("PM-112", g, PARAMS, n=5, seed=11, max_time=1.0)
    for k in (0, 4):
        r = simulate("PM-112", g, PARAMS, seed=11, realisation=k, max_time=1.0)
        for name, values in e.scalars.items():
            assert values[k] == r.scalars[name], name
    r = simulate("PM-112", g, PARAMS, seed=3, max_time=1.0)
    back = RunResult.load(r.save(tmp_path / "run"))
    again = rerun(back.config)  # rebuilds the activities from the stored generator and seed
    assert isinstance(again, RunResult)
    assert np.array_equal(again.node["final_opinion"], r.node["final_opinion"])
    assert np.array_equal(again.events["src"], r.events["src"])


def test_live_run_ends_where_batch_run_ends() -> None:
    g = _graph()
    batch = simulate("PM-112", g, PARAMS, seed=5, max_time=1.5)
    live = LiveRun("PM-112", g, PARAMS, seed=5, max_time=1.5)
    assert live.kind == "states" and live.states == ("negative", "neutral", "positive")
    rows, times = [], []
    while live.stop_reason is None:
        f = live.step()
        if f is not None:
            times.append(f.t)
            rows.append(live.series_row(f))
    res = live.result(times, rows)
    assert res.stop_reason == batch.stop_reason
    assert np.array_equal(res.node["final_opinion"], batch.node["final_opinion"])
    assert res.scalars["n_contacts"] == batch.scalars["n_contacts"]


def test_output_steps_do_not_change_the_trajectory() -> None:
    """A run of 37 time steps and a run of 370 (reported at 200 times) pass
    through the same states: reporting is independent of the integration."""
    g = _graph()
    short = simulate("PM-112", g, PARAMS, seed=2, max_time=0.37)
    assert short.scalars["n_time_steps"] == 37 and short.t.size == 38
    long = simulate("PM-112", g, PARAMS, seed=2, max_time=3.7)
    assert long.scalars["n_time_steps"] == 370 and long.t.size == 201
    k = int(np.flatnonzero(np.isclose(long.t, 0.37))[0])
    assert long.series["mean opinion"][k] == short.series["mean opinion"][-1]
    # a max_time that is not a multiple of dt is rounded up to the next step
    odd = simulate("PM-112", g, PARAMS, seed=2, max_time=0.365)
    assert odd.scalars["n_time_steps"] == 37


def test_no_interaction_is_pure_decay() -> None:
    """K = 0: every opinion decays as exp(-t); with dt = 0.01 the Runge-Kutta
    factor differs from exp(-dt) by about dt^5/120 per step."""
    g = _graph()
    r = simulate("PM-112", g, K=0.0, alpha=1.0, beta=0.0, seed=1, max_time=3.0)
    assert np.allclose(r.node["final_opinion"], np.exp(-3.0) * r.node["initial_opinion"], rtol=1e-9)


def test_initial_values_and_errors() -> None:
    g = _graph(50)
    x0 = np.linspace(2.0, 3.0, 50)
    r = simulate("PM-112", g, PARAMS, initial=x0, seed=1, max_time=0.1)
    assert np.array_equal(r.node["initial_opinion"], x0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-112", g, PARAMS, initial=[0.1, 0.2], seed=1, max_time=0.1)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-112", g, PARAMS, seed=1)
    with pytest.raises(ValueError, match="dt must be positive"):
        simulate("PM-112", g, PARAMS, dt=0.0, seed=1, max_time=1.0)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-112", g, K=1.0, alpha=1.0, max_time=1.0)
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-112", erdos_renyi(50, 4.0, seed=1), PARAMS, max_time=1.0)


def test_equal_opinions_do_not_break_homophily() -> None:
    """All opinions equal: Eq. (2) is 0/0.  The run must proceed (every peer is
    then equally close, so the choice is uniform) and stay finite."""
    g = _graph(40)
    r = simulate("PM-112", g, K=1.0, alpha=1.0, beta=2.0, initial=np.full(40, 0.3), seed=1, max_time=0.5)
    assert np.all(np.isfinite(r.node["final_opinion"])) and r.scalars["n_contacts"] > 0


def test_old_contacts_are_dropped_beyond_the_cap(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import unde.engines.e4_temporal as mod

    g = _graph()
    full = simulate("PM-112", g, PARAMS, seed=5, max_time=1.0)
    monkeypatch.setattr(mod, "MAX_KEPT_CONTACTS", 300)
    capped = simulate("PM-112", g, PARAMS, seed=5, max_time=1.0)
    assert np.array_equal(capped.node["final_opinion"], full.node["final_opinion"])
    assert capped.scalars["n_contacts"] == full.scalars["n_contacts"]
    kept_from = capped.scalars["contacts_kept_from"]
    assert kept_from > 0 and capped.events["t"].min() == kept_from
    late = full.events["t"] >= kept_from
    assert np.array_equal(capped.events["src"], full.events["src"][late])
    assert full.scalars["contacts_kept_from"] == 0.0


# -------------------------------------------------------------- dispatcher
def test_e4_dispatches_by_rule_kind_and_keeps_bass() -> None:
    e4 = ENGINES["E4"]
    assert isinstance(e4, RuleDispatch) and e4.code == "E4"
    assert isinstance(e4.members["ode"], OdeEngine)
    assert isinstance(e4.members["temporal-ode"], TemporalOdeEngine)
    assert e4.default_max_steps == OdeEngine.default_max_steps and e4.needs_max_time
    bass = simulate("PM-024", max_time=15.0)
    assert bass.config.stop.max_steps == OdeEngine.default_max_steps and bass.t.size == 201
    assert bass.series["F"][-1] == pytest.approx(
        float(unde.analytic.bass_fraction(0.027877, 0.25105, 15.0)), rel=1e-9)
    with pytest.raises(ValueError, match="no implementation"):
        e4.member(unde.models.get("PM-082").rule)
    with pytest.raises(ValueError, match="must share"):
        RuleDispatch({"ode": OdeEngine(), "branching": BranchingEngine()})
