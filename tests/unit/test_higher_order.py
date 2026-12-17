"""Unit tests for the higher-order substrate and the E1 group-update engine."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import unde
from unde import ensemble, rerun, simulate
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e1_discrete import DiscreteStateEngine
from unde.engines.e1_group import GroupUpdateEngine
from unde.run import LiveEnsemble, LiveRun
from unde.run.results import EnsembleResult, RunResult
from unde.substrates import (
    GENERATORS,
    Hypergraph,
    equal_groups,
    erdos_renyi,
    from_spec,
    gatherings,
    random_groups,
)
from unde.substrates.higher_order import gathering_sizes


# ------------------------------------------------------------- substrate
def test_both_layouts_agree_with_the_groups_given() -> None:
    groups = [[3, 0, 5], [1], [5, 2], [0, 1, 2, 3, 4, 5], [3, 0, 5]]
    h = Hypergraph.from_groups(7, groups)
    assert h.kind == "higher-order" and not h.directed
    assert h.n_nodes == 7 and h.n_edges == 5
    assert h.sizes.tolist() == [3, 1, 2, 6, 3]
    assert h.groups() == [sorted(g) for g in groups]  # order of hyperedges kept, members sorted
    for v in range(7):
        assert h.edges_of(v).tolist() == [e for e, g in enumerate(groups) if v in g]
    assert h.degrees.tolist() == [3, 2, 2, 3, 1, 4, 0]
    b = h.incidence().toarray()
    assert b.shape == (7, 5)
    assert all(b[v, e] == (v in g) for v in range(7) for e, g in enumerate(groups))
    assert not h.is_partition()
    assert np.allclose(h.size_shares(), [1 / 15, 2 / 15, 6 / 15, 0, 0, 6 / 15])
    assert "5 hyperedges" in repr(h)
    again = Hypergraph.from_arrays(7, h.edge_ptr, h.edge_nodes)
    assert again.fingerprint() == h.fingerprint()


def test_projection_links_exactly_the_nodes_that_share_a_group() -> None:
    h = random_groups(40, 25, 4, seed=3)
    want = {(a, b) for g in h.groups() for a, b in itertools.combinations(g, 2)}
    p = h.projection()
    got = {(u, int(v)) for u in range(40) for v in p.indices[p.indptr[u]:p.indptr[u + 1]] if u < v}
    assert got == want and p.n_edges == len(want) and not p.directed
    assert Hypergraph.from_groups(3, [[0], [1], [2]]).projection().n_edges == 0


def test_fingerprint_depends_on_structure() -> None:
    a = Hypergraph.from_groups(4, [[0, 1], [2, 3]])
    assert a.fingerprint() == Hypergraph.from_groups(4, [[1, 0], [3, 2]]).fingerprint()
    assert a.fingerprint() != Hypergraph.from_groups(4, [[0, 2], [1, 3]]).fingerprint()
    assert a.fingerprint() != Hypergraph.from_groups(5, [[0, 1], [2, 3]]).fingerprint()
    assert a.fingerprint() != Hypergraph.from_groups(4, [[0, 1, 2, 3]]).fingerprint()
    assert a.is_partition() and a.spec is None


def test_bad_groups_are_refused() -> None:
    with pytest.raises(ValueError, match="only once"):
        Hypergraph.from_groups(4, [[0, 1, 1]])
    with pytest.raises(ValueError, match="at least one member"):
        Hypergraph.from_groups(4, [[0, 1], []])
    with pytest.raises(ValueError, match="outside"):
        Hypergraph.from_groups(4, [[0, 4]])
    with pytest.raises(ValueError, match="outside"):
        Hypergraph.from_groups(4, [[-1, 2]])
    with pytest.raises(ValueError, match="edge_ptr"):
        Hypergraph.from_arrays(4, [0, 2, 3], [0, 1])
    empty = Hypergraph.from_groups(3, [])
    assert empty.n_edges == 0 and empty.degrees.tolist() == [0, 0, 0] and not empty.is_partition()


def test_generators_are_seeded_and_rebuilt_from_their_spec() -> None:
    for make in (lambda s: equal_groups(60, 4, seed=s),
                 lambda s: gatherings(600, [0.2, 0.3, 0.5], seed=s),
                 lambda s: random_groups(50, 30, 3, seed=s)):
        a, b, c = make(1), make(1), make(2)
        assert a.fingerprint() == b.fingerprint() != c.fingerprint()
        assert a.spec is not None and a.spec.generator in GENERATORS
        back = from_spec(a.spec.to_dict())
        assert isinstance(back, Hypergraph) and back.fingerprint() == a.fingerprint()


def test_equal_groups_and_random_groups() -> None:
    h = equal_groups(60, 4, seed=0)
    assert h.is_partition() and h.sizes.tolist() == [4] * 15
    assert sorted(h.edge_nodes.tolist()) == list(range(60))
    with pytest.raises(ValueError, match="multiple"):
        equal_groups(10, 4)
    for n, m, size in ((200, 500, 3), (6, 300, 5), (5, 4, 5)):  # both sampling branches
        r = random_groups(n, m, size, seed=1)
        assert r.n_edges == m and np.all(r.sizes == size)
        assert all(len(set(g)) == size for g in r.groups())
    # each node is equally likely to be picked: memberships are spread evenly
    big = random_groups(20, 20_000, 3, seed=5)
    assert np.all(np.abs(big.degrees - 3000) < 5 * np.sqrt(20_000 * 0.15 * 0.85))
    with pytest.raises(ValueError, match="between 1 and"):
        random_groups(4, 2, 5)


def test_gatherings_fit_whole_groups_to_the_shares() -> None:
    # shares that divide exactly are met exactly
    shares = [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]
    h = gatherings(12_000, shares, seed=0)
    assert h.is_partition() and np.allclose(h.size_shares(), shares, atol=1e-12)
    assert np.bincount(h.sizes, minlength=7)[1:].tolist() == [2400, 1200, 800, 600, 240, 200]
    # otherwise every node is still seated, only sizes in use appear, and the shares are close
    for n in (10_000, 9_999, 37):
        s = gathering_sizes(n, shares)
        assert s.sum() == n and s.min() >= 1 and s.max() <= 6
        got = np.bincount(s, weights=s, minlength=7)[1:] / n
        assert np.abs(got - shares).max() <= 6 / n + 1e-12
    # no size in use fits the last node: it forms a group of its own
    s = gathering_sizes(11, [0, 0.5, 0.5])
    assert s.sum() == 11 and sorted(set(s.tolist())) in ([2, 3], [1, 2, 3])
    assert gathering_sizes(7, [0, 0, 1.0]).tolist() == [1, 3, 3]
    assert gathering_sizes(9, [0, 0, 1.0]).tolist() == [3, 3, 3]
    for bad in ([0.5, 0.4], [1.2, -0.2], []):
        with pytest.raises(ValueError, match="sum to 1"):
            gathering_sizes(10, bad)


# ----------------------------------------------------------- dispatcher
def test_engine_code_e1_has_two_implementations_chosen_by_rule() -> None:
    assert isinstance(ENGINES["E1"], DiscreteStateEngine)  # unchanged
    sir, majority = unde.models.get("PM-003"), unde.models.get("PM-107")
    assert sir.engine == majority.engine == "E1"
    assert engine_for("E1", sir.rule) is ENGINES["E1"]
    group = engine_for("E1", majority.rule)
    assert isinstance(group, GroupUpdateEngine) and group is RULE_ENGINES["E1", "group-update"]
    assert group.code == "E1"
    # models whose kind of rule has its own implementation behind the engine code
    own = {s.id for s in unde.models.implemented() if (s.engine, s.rule.kind) in RULE_ENGINES}
    for spec in unde.models.implemented():
        if spec.id not in own:
            assert engine_for(spec.engine, spec.rule) is ENGINES[spec.engine]
        else:
            assert engine_for(spec.engine, spec.rule) is RULE_ENGINES[spec.engine, spec.rule.kind]
            assert engine_for(spec.engine, spec.rule).code == spec.engine  # type: ignore[attr-defined]


# -------------------------------------------------------------- engine
def _g() -> Hypergraph:
    return gatherings(600, [0.2, 0.2, 0.2, 0.2, 0.1, 0.1], seed=1)


def test_one_cycle_by_hand() -> None:
    """After a cycle every group is uniform, a group holds 'in favour' only if
    more than half of the opinions dealt to it were, and the counts add up."""
    g = Hypergraph.from_groups(9, [[0, 1], [2, 3, 4], [5, 6, 7, 8]])
    seen = set()
    for seed in range(200):
        r = simulate("PM-107", g, initial=[0, 2, 5, 6], seed=seed, max_steps=1)
        assert r.node["initial_state"].tolist() == [1, 0, 1, 0, 0, 1, 1, 0, 0]
        final = r.node["final_state"]
        assert all(len(set(final[m].tolist())) == 1 for m in ([0, 1], [2, 3, 4], [5, 6, 7, 8]))
        up = int(final.sum())
        assert up == r.scalars["final_in_favour"] == 9 - r.scalars["final_against"]
        assert r.series["in favour"].tolist() == [4.0, float(up)]
        seen.add(up)
    # four supporters: the pair wins with 2, the triple with 2 or 3, the four only with 3 or 4
    assert seen == {0, 2, 3, 4, 5}


def test_ensemble_member_equals_single_run_and_rerun(tmp_path) -> None:  # type: ignore[no-untyped-def]
    g = _g()
    e = ensemble("PM-107", g, initial=440, n=6, seed=11)
    for k in (0, 3, 5):
        r = simulate("Majority rule", g, initial=440, seed=11, realisation=k)
        for name, values in e.scalars.items():
            assert values[k] == r.scalars[name], (name, k)
        assert e.stop_reasons[k] == r.stop_reason == "absorbed"
    r = simulate("PM-107", g, initial=440, seed=3)
    back = RunResult.load(r.save(tmp_path / "run"))
    assert back.config.graph == {"generator": "gatherings", "seed": 1,
                                 "args": {"n": 600, "shares": [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]}}
    again = rerun(back.config)  # the hypergraph is rebuilt from the stored generator
    assert isinstance(again, RunResult)
    for name in r.series:
        assert np.array_equal(again.series[name], r.series[name])
    assert np.array_equal(again.node["final_state"], r.node["final_state"])
    eb = EnsembleResult.load(e.save(tmp_path / "ens"))
    for name in e.scalars:
        assert np.array_equal(eb.scalars[name], e.scalars[name], equal_nan=True)
    with pytest.raises(ValueError, match="fingerprint"):
        rerun(back.config, gatherings(600, [0.2, 0.2, 0.2, 0.2, 0.1, 0.1], seed=2))


def test_live_run_ends_like_simulate() -> None:
    g = _g()
    live = LiveRun("PM-107", g, initial=440, seed=5)
    assert live.kind == "states" and live.states == ("against", "in favour")
    assert live.time_label == "Cycle"
    first = live.first()
    shown = np.zeros(g.n_nodes, np.int8)
    shown[first.nodes] = first.codes
    t, rows = [first.t], [live.series_row(first)]
    while not live.finished:
        f = live.step()
        assert f is not None and f.counts is not None and f.counts.sum() == g.n_nodes
        shown[f.nodes] = f.codes
        t.append(f.t)
        rows.append(live.series_row(f))
    r = simulate("PM-107", g, initial=440, seed=5)
    assert live.stop_reason == r.stop_reason
    assert np.array_equal(shown, r.node["final_state"])
    assert np.array_equal(np.asarray(rows)[:, 1], r.series["in favour"])
    got = live.scalars()
    assert all(got[k] == v for k, v in r.scalars.items() if k != "states")
    le = LiveEnsemble("PM-107", g, initial=440, n=5, seed=5, batch=2)
    while not le.finished:
        le.step()
    e = ensemble("PM-107", g, initial=440, n=5, seed=5)
    for name in e.scalars:
        assert np.array_equal(le.result().scalars[name], e.scalars[name], equal_nan=True)


def test_limits_and_trivial_starts() -> None:
    g = _g()
    r = simulate("PM-107", g, initial=440, seed=1, max_steps=2)
    assert r.stop_reason == "step-limit" and r.t.tolist() == [0.0, 1.0, 2.0]
    assert np.isnan(r.scalars["cycles"]) and r.scalars["all_in_favour"] == r.scalars["all_against"] == 0
    full = simulate("PM-107", g, initial=600, seed=1)
    assert full.stop_reason == "absorbed" and full.scalars["cycles"] == 0
    assert full.scalars["all_in_favour"] == 1 and full.scalars["support"] == 1.0


def test_unsuitable_substrates_are_refused() -> None:
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-107", erdos_renyi(50, 4, seed=1), initial=10)
    with pytest.raises(ValueError, match="not verified on higher-order"):
        simulate("PM-003", _g(), beta=1.0, gamma=1.0)
    with pytest.raises(ValueError, match="exactly one group"):
        simulate("PM-107", random_groups(50, 30, 3, seed=1), initial=10)
    with pytest.raises(ValueError, match="single member"):
        simulate("PM-107", Hypergraph.from_groups(3, [[0], [1], [2]]), initial=1)
    with pytest.raises(ValueError, match="more initial nodes"):
        simulate("PM-107", _g(), initial=601)


def test_explain_and_hints() -> None:
    ex = unde.explain("PM-107", _g())
    assert len(ex.steps) >= 4 and len(ex.watch) >= 3 and str(ex)
    assert "74.5%" in " ".join(ex.thresholds)
    pairs = unde.explain("PM-107", gatherings(600, [0, 0.5, 0.5], seed=1))
    assert "everyone against" in " ".join(pairs.thresholds)
    stall = unde.explain("PM-107", gatherings(2200, [0, 0.51, 0, 0, 0, 0, 0, 0, 0, 0, 0.49], seed=1))
    assert "stalls" in " ".join(stall.thresholds)
    assert unde.explain("PM-107").thresholds == []


def test_tie_can_be_given_to_either_opinion() -> None:
    """The rule's ``tie`` field: with ties going in favour the process is the
    mirror image of the registered model, so one cycle from support p must land
    on 1 - f(1 - p), f being Eq. 4 with ties against.  Checked in groups of four
    (where ties matter most) with 120,000 people, to 4 standard deviations."""
    from unde import analytic
    from unde.spec import GroupUpdateRule

    base = unde.models.get("PM-107")
    mirrored = base.model_copy(update={
        "rule": GroupUpdateRule(update="majority", states=("against", "in favour"), tie="in favour")})
    g = equal_groups(120_000, 4, seed=2)
    shares = [0, 0, 0, 1.0]
    for p in (0.3, 0.5):
        want = 1.0 - float(analytic.majority_rule_map(1 - p, shares))
        assert want == pytest.approx(float(analytic.majority_rule_map(p, shares, tie_in_favour=True)))
        q = want  # each of the 30,000 groups ends in favour with probability q
        sd = 4 * np.sqrt(30_000 * q * (1 - q)) / 120_000
        got = simulate(mirrored, g, initial=round(p * 120_000), seed=1, max_steps=1).scalars["support"]
        assert abs(got - want) < 4 * sd
        plain = simulate(base, g, initial=round(p * 120_000), seed=1, max_steps=1).scalars["support"]
        assert got - plain > 0.2  # the tie rule matters: about 3/8 of groups of four are tied at p = 1/2
