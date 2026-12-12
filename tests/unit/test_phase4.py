"""Unit tests for the Phase 4 substrates and the stepped-engine plumbing."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import unde
from unde import ensemble, rerun, simulate
from unde.engines import structural as sk
from unde.run import LiveEnsemble, LiveRun
from unde.run.config import InitSpec
from unde.run.results import EnsembleResult, RunResult
from unde.substrates import (
    MultilayerGraph,
    NoGraph,
    TemporalGraph,
    complete,
    erdos_renyi,
    from_spec,
    interdependent,
    lattice,
    multilayer,
    path,
    ring,
)

#: (model, graph factory, parameters, extra keyword arguments)
CASES = [
    ("PM-024", lambda: None, {}, {"max_time": 15.0}),
    ("PM-146", lambda: None, {"kappa": 2.0}, {}),
    ("PM-094", lambda: None, {}, {"max_time": 20.0}),
    ("PM-094", lambda: erdos_renyi(60, 3.0, seed=1), {"alpha_cross": 0.5}, {"max_time": 5.0}),
    ("PM-058", lambda: erdos_renyi(60, 4.0, seed=1), {"coupling": 0.4}, {"max_time": 10.0}),
    ("PM-082", lambda: None, {}, {"initial": 3, "max_steps": 30}),
    ("PM-078", lambda: erdos_renyi(300, 4.0, seed=1), {"alpha": 0.1}, {"initial": 2}),
    ("PM-086", lambda: lattice([24, 24], periodic=False), {"piles": 3}, {}),
    ("PM-073", lambda: erdos_renyi(500, 3.0, seed=1), {"occupation": 0.6}, {}),
    ("PM-074", lambda: erdos_renyi(500, 3.0, seed=1), {"occupation": 0.6}, {}),
    ("PM-076", lambda: erdos_renyi(500, 6.0, seed=1), {"k": 3, "occupation": 0.8}, {}),
    ("PM-080", lambda: interdependent(500, 4.0, seed=1), {"p": 0.9}, {}),
    ("PM-064", lambda: None, {"eta": 2.0, "L": 5.0}, {"initial": 100, "max_steps": 40}),
    ("PM-049", lambda: None, {"epsilon": 0.1}, {"initial": 200}),
    ("PM-283", lambda: None, {"servers": 30, "arrival_rate": 0.8, "choices": 2}, {"max_time": 40.0}),
    ("PM-214", lambda: None, {"list_length": 5, "p": 0.9}, {"max_time": 700}),
]
IDS = [c[0] for c in CASES]


@pytest.mark.parametrize(("model", "make", "params", "kw"), CASES, ids=IDS)
def test_ensemble_member_equals_single_run(model, make, params, kw) -> None:  # type: ignore[no-untyped-def]
    g = make()
    e = ensemble(model, g, params, n=6, seed=11, **kw)
    assert e.n == 6
    for k in (0, 3, 5):
        r = simulate(model, g, params, seed=11, realisation=k, **kw)
        for name, values in e.scalars.items():
            a, b = values[k], r.scalars[name]
            assert (np.isnan(a) and np.isnan(b)) or a == b, (name, k)
        assert e.stop_reasons[k] == r.stop_reason


@pytest.mark.parametrize(("model", "make", "params", "kw"), CASES, ids=IDS)
def test_save_load_and_rerun(model, make, params, kw, tmp_path) -> None:  # type: ignore[no-untyped-def]
    g = make()
    r = simulate(model, g, params, seed=3, **kw)
    back = RunResult.load(r.save(tmp_path / "run"))
    for name, v in r.scalars.items():
        if isinstance(v, float) and np.isnan(v):
            assert back.scalars[name] is None or np.isnan(back.scalars[name])
        else:
            assert back.scalars[name] == v
    again = rerun(back.config)  # the graph is rebuilt from the stored generator
    assert isinstance(again, RunResult)
    assert np.array_equal(again.t, r.t)
    for name in r.series:
        assert np.array_equal(again.series[name], r.series[name])
    e = ensemble(model, g, params, n=4, seed=3, **kw)
    eb = EnsembleResult.load(e.save(tmp_path / "ens"))
    for name in e.scalars:
        assert np.array_equal(eb.scalars[name], e.scalars[name], equal_nan=True)


@pytest.mark.parametrize(("model", "make", "params", "kw"), CASES, ids=IDS)
def test_live_run_ends_like_simulate(model, make, params, kw) -> None:  # type: ignore[no-untyped-def]
    g = make()
    live = LiveRun(model, g, params, seed=5, **kw)
    first = live.first()
    t, rows = [first.t], [live.series_row(first)]
    shown = None if live.kind == "series" else np.zeros(g.n_nodes, np.int8)
    if shown is not None:
        shown[first.nodes] = first.codes
    while not live.finished:
        f = live.step()
        assert f is not None
        t.append(f.t)
        rows.append(live.series_row(f))
        if shown is not None:
            shown[f.nodes] = f.codes
            assert f.counts is not None and f.counts.sum() == g.n_nodes
    r = simulate(model, g, params, seed=5, **kw)
    assert live.stop_reason == r.stop_reason
    got = live.scalars()
    for name, v in r.scalars.items():
        if name != "states":
            assert got[name] == pytest.approx(v, nan_ok=True), name
    if shown is not None:
        # applying the frames one after another reproduces the final node states
        assert np.array_equal(shown, r.node["final_state"])
    res = live.result(t, rows)
    assert set(res.series) == set(r.series)
    for name in r.series:
        assert res.series[name][-1] == pytest.approx(r.series[name][-1])
    le = LiveEnsemble(model, g, params, n=5, seed=5, batch=2, **kw)
    while not le.finished:
        le.step()
    e = ensemble(model, g, params, n=5, seed=5, **kw)
    for name in e.scalars:
        assert np.array_equal(le.result().scalars[name], e.scalars[name], equal_nan=True)


def test_substrate_mismatch_and_bad_input_are_refused() -> None:
    g = erdos_renyi(100, 3.0, seed=1)
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-080", g, p=0.5)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-073", occupation=0.5)
    with pytest.raises(ValueError, match="not verified on multilayer"):
        simulate("PM-073", interdependent(100, 3.0, seed=1), occupation=0.5)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-024")
    with pytest.raises(ValueError, match="sum to 1"):
        simulate("PM-082", offspring=[0.5, 0.2])
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-076", g, k=2.5)
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-073", unde.graphs.StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True),
                 occupation=0.5)
    with pytest.raises(ValueError, match="scalars only"):
        ensemble("PM-073", g, occupation=0.5, n=2, keep_series=True)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-078", g)


def test_hawkes_and_kuramoto_inputs() -> None:
    g = erdos_renyi(40, 3.0, seed=2)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-094")
    with pytest.raises(ValueError, match="must be positive"):
        simulate("PM-094", lam=0.0, max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-094", lam=[1.0, 2.0], max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-094", g, lam=[1.0, 2.0], max_time=1.0)
    # no network: one stream, no per-node output; alpha_cross has no effect
    a = simulate("PM-094", max_time=30.0, seed=4)
    b = simulate("PM-094", alpha_cross=3.0, max_time=30.0, seed=4)
    assert a.node == {} and set(a.events) == {"t", "background"}
    assert np.array_equal(a.events["t"], b.events["t"])
    assert a.scalars["n_events"] == a.series["events"][-1] == a.events["t"].size
    # a run stopped at a time limit continues to a later one
    r = simulate("PM-094", g, alpha_cross=0.5, max_time=4.0, seed=4)
    assert r.stop_reason == "time-limit" and r.t[-1] == 4.0
    assert r.node["events"].sum() == r.scalars["n_events"] and r.events["node"].max() < 40
    assert r.series["intensity"][0] == pytest.approx(40.0)  # 40 streams at the background rate 1
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-058", g, coupling=1.0)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-058", coupling=1.0, max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-058", g, coupling=1.0, frequencies="given", omega=[0.0, 1.0], max_time=1.0)
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-058", g, coupling=1.0, initial=[0.1, 0.2], max_time=1.0)
    with pytest.raises(ValueError, match="not available"):
        simulate("PM-058", g, coupling=1.0, initial=InitSpec(mode="nodes", nodes=[0]), max_time=1.0)
    k = simulate("PM-058", g, coupling=1.0, max_time=5.0, seed=6)
    assert set(k.node) == {"phase", "natural_frequency", "mean_frequency"}
    assert np.all(np.abs(k.node["phase"]) <= np.pi) and k.series["r"].shape == (201,)
    # same seed, same draw of frequencies and phases; another realisation differs
    again = simulate("PM-058", g, coupling=1.0, max_time=5.0, seed=6)
    other = simulate("PM-058", g, coupling=1.0, max_time=5.0, seed=6, realisation=1)
    assert np.array_equal(k.node["phase"], again.node["phase"])
    assert not np.array_equal(k.node["natural_frequency"], other.node["natural_frequency"])
    for dist, check in (("uniform", lambda w: np.all(np.abs(w) <= 0.5)),
                        ("lorentzian", lambda w: np.median(np.abs(w)) < 2.0)):
        w = simulate("PM-058", erdos_renyi(400, 3.0, seed=2), coupling=0.0, frequencies=dist,
                     frequency_width=0.5, max_time=0.1).node["natural_frequency"]
        assert check(w) and w.std() > 0


def test_stop_limits() -> None:
    # a supercritical line that never dies stops at the generation limit ...
    r = simulate("PM-082", offspring=[0.0, 0.0, 1.0], max_steps=12)
    assert r.stop_reason == "step-limit" and r.series["population"][-1] == 2**12
    assert np.isnan(r.scalars["extinction_generation"]) and r.scalars["extinct"] == 0
    # ... or at the size limit, whichever comes first
    r = simulate("PM-082", offspring=[0.0, 0.0, 1.0])
    assert r.stop_reason == "size-limit" and r.scalars["final_population"] > 10**15
    # a point process stops exactly at the time limit
    r = simulate("PM-146", mu=5.0, kappa=0.0, population=10**6, seed_events=0, max_time=3.0)
    assert r.stop_reason == "time-limit" and r.t[-1] == 3.0
    assert np.all(np.diff(r.events["t"]) > 0) and r.events["t"][-1] < 3.0


def test_multilayer_and_nograph() -> None:
    m = interdependent(200, 3.0, 5.0, seed=4)
    assert isinstance(m, MultilayerGraph) and m.kind == "multilayer" and m.n_nodes == 200
    assert m.layer("A").n_edges == 300 and m.layer(1).n_edges == 500 and m.n_edges == 800
    assert m.layer("A").fingerprint() != m.layer("B").fingerprint()
    again = from_spec(m.spec.to_dict())  # type: ignore[union-attr]
    assert again.fingerprint() == m.fingerprint()
    assert multilayer([m.layer(1), m.layer(0)]).fingerprint() != m.fingerprint()
    with pytest.raises(ValueError, match="same number of nodes"):
        multilayer([ring(4), ring(5)])
    with pytest.raises(ValueError, match="at least two"):
        multilayer([ring(4)])
    none = NoGraph()
    assert none.kind == "none" and none.n_nodes == 0 and none.fingerprint() == "none"


def _brute_arrival(n: int, contacts: list[tuple[int, int, float]], source: int, start: float) -> np.ndarray:
    """Earliest arrival by trying every ordering-respecting path (tiny inputs only):
    relax all contacts repeatedly until nothing changes."""
    arr = np.full(n, np.inf)
    arr[source] = start
    for _ in range(len(contacts) + 1):
        for u, v, t in contacts:
            for a, b in ((u, v), (v, u)):
                if t >= start and arr[a] <= t < arr[b]:
                    arr[b] = t
    return arr


def test_temporal_graph_window_and_reachability() -> None:
    # 0-1 at t=1, 1-2 at t=2, 2-3 at t=1: from 0 node 3 is unreachable (its only
    # contact is over before the walker reaches 2), but 0 is reachable from 3.
    tg = TemporalGraph.from_contacts(4, [1, 0, 2], [2, 1, 3], [2.0, 1.0, 1.0])
    assert list(tg.time) == [1.0, 1.0, 2.0] and tg.n_contacts == 3 and tg.span == (1.0, 2.0)
    assert list(tg.earliest_arrival(0)) == [-np.inf, 1.0, 2.0, np.inf]
    assert list(tg.earliest_arrival(3)) == [np.inf, 2.0, 1.0, -np.inf]
    assert list(tg.earliest_arrival(0, start=1.5)) == [1.5, np.inf, np.inf, np.inf]
    # simultaneous contacts chain in either order
    same = TemporalGraph.from_contacts(3, [1, 0], [2, 1], [5.0, 5.0])
    assert list(same.earliest_arrival(0, start=0.0)) == [0.0, 5.0, 5.0]
    # windows
    assert tg.window().fingerprint() == path(4).fingerprint()
    assert tg.window(1.0, 2.0).n_edges == 2 and tg.window(2.0, 3.0).n_edges == 1
    rep = TemporalGraph.from_contacts(2, [0, 0, 1], [1, 1, 0], [0.0, 1.0, 2.0])
    assert rep.window(weighted=True).weights is not None
    assert rep.window(weighted=True).weights[0] == 3.0  # type: ignore[index]
    assert rep.n_edges == 1
    # random small cases against brute force
    rng = np.random.default_rng(0)
    for _ in range(200):
        n, m = 6, int(rng.integers(1, 12))
        s, d = rng.integers(0, n, m), rng.integers(0, n, m)
        t = rng.integers(0, 5, m).astype(float)
        keep = s != d
        contacts = list(zip(s[keep].tolist(), d[keep].tolist(), t[keep].tolist(), strict=True))
        g = TemporalGraph.from_contacts(n, s, d, t)
        for source, start in itertools.product(range(n), (0.0, 2.0)):
            assert np.array_equal(g.earliest_arrival(source, start),
                                  _brute_arrival(n, contacts, source, start))
    with pytest.raises(ValueError, match="outside"):
        TemporalGraph.from_contacts(2, [0], [5], [0.0])
    with pytest.raises(ValueError, match="not verified on temporal"):
        simulate("SIR", tg, beta=1.0, gamma=1.0)


def test_structural_kernels_on_known_graphs() -> None:
    g = path(5)
    alive = np.ones(5, bool)
    # path 0-1-2-3-4, ordered pairs, end nodes not counted: 0, 6, 8, 6, 0
    assert list(sk.shortest_path_load(g.indptr, g.indices, alive, False)) == [0, 6, 8, 6, 0]
    # with end nodes counted every node gains 2 (n - 1) = 8
    assert list(sk.shortest_path_load(g.indptr, g.indices, alive, True)) == [8, 14, 16, 14, 8]
    # a 4-ring has two shortest paths between opposite nodes: each carries half
    r4 = ring(4)
    assert list(sk.shortest_path_load(r4.indptr, r4.indices, np.ones(4, bool), False)) == [1, 1, 1, 1]
    alive[2] = False
    label, sizes = sk.components(g.indptr, g.indices, alive, np.zeros(5, np.int64))
    assert list(label) == [0, 0, -1, 1, 1] and list(sizes) == [2, 2]
    core = np.ones(5, bool)
    assert sk.k_core(g.indptr, g.indices, core, 2) == 0 and not core.any()
    ring_core = np.ones(6, bool)
    r6 = ring(6)
    assert sk.k_core(r6.indptr, r6.indices, ring_core, 2) == 6


def test_explain_covers_new_engines() -> None:
    for model, make, params, _kw in CASES:
        ex = unde.explain(model, make(), params)
        assert len(ex.steps) >= 2 and len(ex.watch) >= 2 and str(ex)
    assert "2.4554" in " ".join(unde.explain("PM-080", interdependent(2000, 4.0, seed=1), p=0.7).thresholds)
    assert "dies out with probability 1" in " ".join(unde.explain("PM-082").thresholds)
    assert "T*" in " ".join(unde.explain("PM-024").thresholds)
    assert "λ/(1 − n) = 1.33" in " ".join(unde.explain("PM-094").thresholds)
    assert "grows without bound" in " ".join(unde.explain("PM-094", ring(10), alpha_cross=4.0).thresholds)
    assert "critical value" in " ".join(unde.explain("PM-058", complete(50), coupling=0.1).thresholds)
    assert "estimates of the critical coupling" in " ".join(
        unde.explain("PM-058", erdos_renyi(200, 5.0, seed=1), coupling=0.1).thresholds)
