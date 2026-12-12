"""E2 monotone activation models: Independent Cascade, Linear Threshold, Watts.

IC and LT follow Kempe, Kleinberg and Tardos, "Maximizing the spread of
influence through a social network", KDD 2003 (Sec. 2; Claims 2.3 and 2.6).
The Watts model follows Watts, PNAS 99, 5766 (2002).
"""

from __future__ import annotations

import itertools

import numpy as np
from conftest import P_MIN, Z, chi_square_p, sem

import unde
from unde import analytic
from unde.substrates import metrics

# a small directed graph with a cycle, a fork and a node (5) reachable by two routes
D_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 1), (1, 4), (3, 4), (4, 5), (2, 5)]
D_N = 6


def _reachable(n: int, edges: list[tuple[int, int]], seed: int) -> tuple[int, ...]:
    out: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        out[a].append(b)
    seen = {seed}
    stack = [seed]
    while stack:
        for w in out[stack.pop()]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return tuple(sorted(seen))


def _compare(ens: unde.EnsembleResult, p_node: np.ndarray, p_size: np.ndarray, n: int) -> None:
    runs = ens.n
    active = ~np.isnan(ens.node["first_activation_time"])
    freq = active.mean(axis=0)
    for v in range(n):
        if min(p_node[v], 1 - p_node[v]) < 1e-12:  # certain in the exact enumeration (the seed)
            assert freq[v] == round(p_node[v])
        else:
            se = np.sqrt(p_node[v] * (1 - p_node[v]) / runs)
            assert abs(freq[v] - p_node[v]) < Z * se, (v, freq[v], p_node[v])
    observed = np.bincount(ens.scalars["cascade_size"], minlength=n + 1)
    assert chi_square_p(observed, p_size) > P_MIN


def test_ic_matches_exact_enumeration() -> None:
    """IC is equivalent to reachability in a random graph in which each edge
    is live independently with its probability (Kempe et al., Claim 2.3).
    All 2^9 live-edge patterns of a small directed graph are enumerated to get
    the exact activation probability of every node and the exact cascade-size
    distribution; the engine runs the round-by-round process."""
    probs = np.array([0.5, 0.3, 0.6, 0.7, 0.4, 0.2, 0.55, 0.35, 0.45])
    p_node = np.zeros(D_N)
    p_size = np.zeros(D_N + 1)
    for mask in itertools.product([0, 1], repeat=len(D_EDGES)):
        w = float(np.prod(np.where(mask, probs, 1 - probs)))
        live = [e for e, m in zip(D_EDGES, mask, strict=True) if m]
        reach = _reachable(D_N, live, 0)
        p_node[list(reach)] += w
        p_size[len(reach)] += w
    src, dst = zip(*D_EDGES, strict=True)
    g = unde.StaticGraph.from_edges(D_N, src, dst, probs, directed=True)
    ens = unde.ensemble("Independent Cascade", g, edge_probabilities="edge-weights", n=60_000,
                        initial=[0], seed=12, keep_node_times=True)
    _compare(ens, p_node, p_size, D_N)


def test_lt_matches_live_edge_enumeration() -> None:
    """LT is equivalent to reachability when every node picks at most one
    incoming edge, edge (w -> v) with probability b_{v,w} and none with
    probability 1 - sum_w b_{v,w} (Kempe et al., Claim 2.6)."""
    weights = np.array([0.6, 0.3, 0.5, 0.8, 0.3, 0.4, 0.5, 0.35, 0.45])
    incoming: list[list[tuple[int, float]]] = [[] for _ in range(D_N)]
    for (a, b), w in zip(D_EDGES, weights, strict=True):
        incoming[b].append((a, float(w)))
    assert all(sum(w for _, w in inc) <= 1 + 1e-12 for inc in incoming)
    choices = []
    for v in range(D_N):
        opts: list[tuple[tuple[int, int] | None, float]] = [((a, v), w) for a, w in incoming[v]]
        opts.append((None, 1 - sum(w for _, w in incoming[v])))
        choices.append(opts)
    p_node = np.zeros(D_N)
    p_size = np.zeros(D_N + 1)
    for combo in itertools.product(*choices):
        w = float(np.prod([c[1] for c in combo]))
        if w == 0:
            continue
        reach = _reachable(D_N, [c[0] for c in combo if c[0] is not None], 0)
        p_node[list(reach)] += w
        p_size[len(reach)] += w
    assert abs(p_size.sum() - 1) < 1e-12
    src, dst = zip(*D_EDGES, strict=True)
    g = unde.StaticGraph.from_edges(D_N, src, dst, weights, directed=True)
    ens = unde.ensemble("Linear Threshold", g, weights="edge-weight", n=60_000, initial=[0],
                        seed=13, keep_node_times=True)
    _compare(ens, p_node, p_size, D_N)


def test_lt_inverse_in_degree_weights_on_a_path() -> None:
    """With weights 1 / d_v (Kempe et al., Sec. 3) on an undirected path seeded
    at one end, interior node v activates iff its threshold is <= 1/2 and the
    last node iff its predecessor is active, so P(size = s) is geometric."""
    n = 8
    g = unde.graphs.path(n)
    ens = unde.ensemble("Linear Threshold", g, n=60_000, initial=[0], seed=14)
    p_size = np.zeros(n + 1)
    for s in range(1, n - 1):
        p_size[s] = 0.5**s  # s - 1 interior successes then a failure
    p_size[n] = 0.5 ** (n - 2)  # all interior nodes succeed, the end node follows
    assert abs(p_size.sum() - 1) < 1e-12
    observed = np.bincount(ens.scalars["cascade_size"], minlength=n + 1)
    assert observed[n - 1] == 0
    assert chi_square_p(observed, p_size) > P_MIN


def test_ic_bond_percolation_threshold() -> None:
    """IC with uniform p from one seed grows the seed's bond-percolation
    cluster.  On a random graph the threshold is p_c = <k> / (<k^2> - <k>);
    below it the mean cluster size is 1 + p <k> / (1 - p / p_c); above it a
    cascade is global with probability S and then has size S, the giant
    cluster fraction."""
    n = 50_000
    g = unde.graphs.erdos_renyi(n, 5, seed=41)
    k1, _ = metrics.degree_moments(g)
    pc = analytic.bond_percolation_threshold(g)

    p = 0.6 * pc
    sub = unde.ensemble("Independent Cascade", g, p=p, n=20_000, initial=1, seed=15)
    s = sub.scalars["cascade_size"].astype(np.float64)
    assert s.max() < 0.01 * n
    assert abs(s.mean() - (1 + p * k1 / (1 - p / pc))) < Z * sem(s)

    p = 2.0 * pc
    runs = 2000
    sup = unde.ensemble("Independent Cascade", g, p=p, n=runs, initial=1, seed=16)
    frac = sup.scalars["cascade_size"] / n
    is_large = frac > 0.05
    assert np.all(is_large | (frac < 0.01))
    giant = analytic.percolation_giant_fraction(g, p)
    large = frac[is_large]
    assert abs(large.mean() - giant) < 0.003 + Z * sem(large)
    assert abs(is_large.mean() - giant) < Z * np.sqrt(giant * (1 - giant) / runs)


def _global_cascade_frequency(z: float, phi: float, runs: int, seed: int) -> tuple[float, np.ndarray]:
    n = 10_000  # the size used by Watts
    g = unde.graphs.erdos_renyi(n, z, seed=seed)
    ens = unde.ensemble("Watts Cascade", g, phi=phi, n=runs, initial=1, seed=seed + 1)
    frac = ens.scalars["cascade_size"] / n
    return float((frac > 0.1).mean()), frac


def test_watts_cascade_window() -> None:
    """Global cascades from a single seed occur only inside a window of mean
    degree z (Watts 2002, Fig. 1 and the cascade condition z Q(K* - 1, z) = 1
    for Poisson random graphs with a common threshold phi*).  For phi* = 0.18
    (the value of Watts' Fig. 2) the condition gives 1.02 < z < 5.76.

    The paper gives no numerical definition of "global"; this test uses "more
    than 10 % of nodes" (my choice).  Watts reports that finite networks
    deviate from the condition near the upper boundary, so the points tested
    are away from it: z = 0.6 and z = 9 (outside), z = 2 and z = 4 (inside).
    """
    phi = 0.18
    window = analytic.watts_cascade_window_poisson(phi)
    assert window is not None
    low, high = window
    assert abs(low - 1.02) < 0.01 and abs(high - 5.76) < 0.01
    assert analytic.watts_cascade_condition_poisson(3.0, phi) > 1
    assert analytic.watts_cascade_condition_poisson(0.6, phi) < 1
    assert analytic.watts_cascade_condition_poisson(9.0, phi) < 1

    for z in (0.6, 9.0):
        freq, frac = _global_cascade_frequency(z, phi, 2000, seed=int(10 * z))
        assert freq == 0.0, (z, freq, frac.max())
    for z in (2.0, 4.0):
        freq, frac = _global_cascade_frequency(z, phi, 2000, seed=int(10 * z))
        assert freq > 0.02, (z, freq)
        # inside the window cascades are bimodal: tiny or global
        assert np.all((frac > 0.1) | (frac < 0.02)), z


def test_threshold_final_set_is_order_independent() -> None:
    """Watts updates nodes in random asynchronous order; the engine updates in
    synchronous rounds.  Because activation is monotone, the final active set
    is the same for any order.  Checked against a direct asynchronous
    implementation written here."""
    rng = np.random.default_rng(99)
    for trial in range(20):
        n = 400
        g = unde.graphs.erdos_renyi(n, 3.0, seed=500 + trial)
        phi = rng.uniform(0.05, 0.4, size=n)
        seeds = [int(v) for v in rng.choice(n, size=3, replace=False)]
        run = unde.simulate("Watts Cascade", g, phi=phi, initial=seeds, seed=trial)
        engine_set = set(np.flatnonzero(~np.isnan(run.node["first_activation_time"])).tolist())

        active = np.zeros(n, bool)
        active[seeds] = True
        changed = True
        while changed:
            changed = False
            for v in rng.permutation(n):
                if active[v]:
                    continue
                nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
                if nb.size and active[nb].sum() / nb.size >= phi[v]:
                    active[v] = True
                    changed = True
        assert engine_set == set(np.flatnonzero(active).tolist())
        assert run.scalars["cascade_size"] == int(active.sum())
