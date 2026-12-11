"""Property-based tests (Hypothesis): invariants that must hold for any input."""

from __future__ import annotations

import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

import unde

settings.register_profile("unde", max_examples=40, deadline=None)
settings.load_profile("unde")

graph_seed = st.integers(0, 10_000)
run_seed = st.integers(0, 2**32)


@st.composite
def graphs(draw: st.DrawFn) -> unde.StaticGraph:
    n = draw(st.integers(5, 60))
    k = draw(st.floats(1.0, 6.0))
    return unde.graphs.erdos_renyi(n, min(k, n - 1), seed=draw(graph_seed))


@given(g=graphs(), seed=run_seed, beta=st.floats(0.05, 3.0), omega=st.floats(0.05, 2.0),
       model=st.sampled_from(["SI", "SIS", "SIR", "SIRS", "SEIR", "SEIRS"]))
def test_compartment_counts_are_conserved_and_events_are_valid(
    g: unde.StaticGraph, seed: int, beta: float, omega: float, model: str
) -> None:
    spec = unde.models.get(model)
    params = {"beta": beta}
    if any(p.name == "omega" for p in spec.params):
        params["omega"] = omega
    if any(p.name == "sigma" for p in spec.params):
        params["sigma"] = 1.0
    run = unde.simulate(model, g, params, initial=1, seed=seed, max_time=4.0, max_steps=5000)
    total = sum(run.series[s] for s in spec.rule.states)  # type: ignore[union-attr]
    assert np.all(total == g.n_nodes)
    assert all(np.all(run.series[s] >= 0) for s in spec.rule.states)  # type: ignore[union-attr]
    ev = run.events
    assert np.all(np.diff(ev["t"]) >= 0)
    if ev["t"].size:
        assert ev["t"][0] >= 0 and ev["t"][-1] <= 4.0
    allowed = {(spec.rule.states.index(t.src), spec.rule.states.index(t.dst))  # type: ignore[union-attr]
               for t in spec.rule.transitions}  # type: ignore[union-attr]
    assert {(int(a), int(b)) for a, b in zip(ev["from"], ev["to"], strict=True)} <= allowed
    # an infection needs an infectious neighbour at that moment: replay and check
    states = spec.rule.states  # type: ignore[union-attr]
    i_code, s_code = states.index("I"), states.index("S")
    cur = run.node["initial_state"].copy()
    for node, a, b in zip(ev["node"], ev["from"], ev["to"], strict=True):
        if a == s_code:
            nb = g.indices[g.indptr[node]:g.indptr[node + 1]]
            assert np.any(cur[nb] == i_code)
        cur[node] = b


@given(g=graphs(), seed=run_seed, p=st.floats(0.0, 1.0))
def test_ic_cascade_is_monotone_and_inside_seed_components(
    g: unde.StaticGraph, seed: int, p: float
) -> None:
    run = unde.simulate("Independent Cascade", g, p=p, initial=1, seed=seed)
    assert np.all(np.diff(run.series["active"]) >= 0)
    assert run.series["active"][-1] == run.scalars["cascade_size"] <= g.n_nodes
    t = run.node["first_activation_time"]
    seeds = np.flatnonzero(t == 0)
    assert seeds.size == 1
    # every non-seed active node has a neighbour activated exactly one round earlier
    for v in np.flatnonzero(t > 0):
        nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
        assert np.any(t[nb] == t[v] - 1)
    if p == 1.0:
        from scipy.sparse.csgraph import connected_components

        _, labels = connected_components(g.to_scipy(), directed=False)
        assert run.scalars["cascade_size"] == int((labels == labels[seeds[0]]).sum())
    if p == 0.0:
        assert run.scalars["cascade_size"] == 1


@given(g=graphs(), seed=run_seed, phi=st.floats(0.01, 1.0), extra=st.integers(1, 4))
def test_threshold_cascades_grow_with_more_seeds(
    g: unde.StaticGraph, seed: int, phi: float, extra: int
) -> None:
    """Monotonicity: adding seed nodes can only enlarge the final active set
    (fixed thresholds)."""
    rng = np.random.default_rng(seed)
    nodes = rng.permutation(g.n_nodes)[: 1 + extra].tolist()
    small = unde.simulate("Watts Cascade", g, phi=phi, initial=nodes[:1], seed=0)
    big = unde.simulate("Watts Cascade", g, phi=phi, initial=nodes, seed=0)
    a = ~np.isnan(small.node["first_activation_time"])
    b = ~np.isnan(big.node["first_activation_time"])
    assert np.all(b[a])


@given(g=graphs(), seed=run_seed, phi=st.floats(0.05, 0.6))
def test_watts_result_is_invariant_under_relabelling(
    g: unde.StaticGraph, seed: int, phi: float
) -> None:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(g.n_nodes)
    src = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    h = unde.StaticGraph.from_edges(g.n_nodes, perm[src], perm[g.indices])
    a = unde.simulate("Watts Cascade", g, phi=phi, initial=[0], seed=0)
    b = unde.simulate("Watts Cascade", h, phi=phi, initial=[int(perm[0])], seed=0)
    ta, tb = a.node["first_activation_time"], b.node["first_activation_time"]
    assert np.array_equal(ta, tb[perm], equal_nan=True)


@given(n=st.integers(4, 40), seed=graph_seed, t=st.floats(0.01, 5.0), d=st.floats(0.1, 3.0))
def test_laplacian_flow_conserves_total_and_contracts_range(
    n: int, seed: int, t: float, d: float
) -> None:
    g = unde.graphs.watts_strogatz(n, 2, 0.3, seed=seed)
    x0 = np.random.default_rng(seed).uniform(-1, 1, n)
    run = unde.simulate("Graph Laplacian diffusion", g, diffusion=d, max_time=t, n_grid=5,
                        initial={"mode": "values", "values": x0.tolist()})
    assert np.allclose(run.series["sum"], x0.sum(), atol=1e-9)
    assert np.all(np.diff(run.series["max"]) <= 1e-9) and np.all(np.diff(run.series["min"]) >= -1e-9)


@given(n=st.integers(4, 40), seed=graph_seed, restart=st.floats(0.05, 0.95))
def test_restart_walk_scores_are_a_probability_distribution(
    n: int, seed: int, restart: float
) -> None:
    g = unde.graphs.watts_strogatz(n, 2, 0.3, seed=seed)
    assume(g.out_degree.min() > 0)  # the walk is undefined on isolated nodes (the engine raises)
    run = unde.simulate("Random Walk with Restart", g, restart=restart, initial=[0])
    r = run.node["final_value"]
    assert run.stop_reason == "absorbed"
    assert np.all(r >= 0) and abs(r.sum() - 1) < 1e-9
    assert r[0] >= restart - 1e-12  # the start keeps at least the restart mass
