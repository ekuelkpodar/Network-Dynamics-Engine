"""Verification of engine E13: DC power flow (PM-149) and the random fuse network (PM-188).

Sources: Cetinay et al., SIGMETRICS Perform. Eval. Rev. 45(3) (2018), Sec. 2.2 and 3.2;
de Arcangelis, Redner, Herrmann, J. Physique Lett. 46 (1985) L-585.
"""

from __future__ import annotations

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.engines.e13_network_solver import (
    dc_power_flow,
    edge_list,
    node_balance,
    solve_potentials,
)
from unde.engines.rng import derive_seeds
from unde.engines.stepped import generator
from unde.substrates import StaticGraph, erdos_renyi, lattice

#: agreement expected between two double-precision solutions of the same
#: well-conditioned linear system (a few hundred unknowns)
EXACT = 1e-9


def _connected_weighted(n: int, seed: int) -> StaticGraph:
    """A connected graph with random susceptances in [0.5, 2]: a random graph plus a ring."""
    rng = np.random.default_rng(seed)
    g = erdos_renyi(n, 3.0, seed=seed)
    u, v, _ = edge_list(g)
    u = np.concatenate([u, np.arange(n)])
    v = np.concatenate([v, (np.arange(n) + 1) % n])
    pairs = np.unique(np.sort(np.stack([u, v], axis=1), axis=1), axis=0)
    return StaticGraph.from_edges(n, pairs[:, 0], pairs[:, 1], rng.uniform(0.5, 2.0, len(pairs)))


def _balanced(n: int, seed: int) -> np.ndarray:
    p = np.random.default_rng(seed).normal(size=n)
    return p - p.mean()


# ------------------------------------------------------------------ PM-149
def test_dc_flow_matches_independent_dense_solve() -> None:
    """Line flows and angle differences against a dense solve done another way.

    Reference: theta = pinv(L) P with L the dense weighted Laplacian (Eq. 4 of
    the paper in matrix form), flows B_ik (theta_i - theta_k).  The pseudo-inverse
    fixes the mean angle to zero instead of a slack node, so angles are compared
    as differences.  Tolerance: rounding only.
    """
    for seed in range(5):
        n = 120
        g = _connected_weighted(n, seed)
        p = _balanced(n, 100 + seed)
        a = g.to_scipy().toarray()
        theta_ref = np.linalg.pinv(np.diag(a.sum(axis=1)) - a) @ p
        r = simulate("PM-149", g, injections=p)
        u, v, f = r.events["line_from"], r.events["line_to"], r.events["line_flow"]
        assert u.size == g.n_edges
        assert np.allclose(f, a[u, v] * (theta_ref[u] - theta_ref[v]), rtol=0, atol=EXACT)
        theta = r.node["angle"]
        assert theta[0] == 0.0
        assert np.allclose(theta - theta.mean(), theta_ref - theta_ref.mean(), rtol=0, atol=EXACT)
        assert r.scalars["largest_flow"] == pytest.approx(np.abs(f).max())
        assert r.stop_reason == "absorbed"


def test_dc_flow_obeys_kirchhoff_laws() -> None:
    """Kirchhoff's two laws on a 12 x 9 lattice with random susceptances.

    Current law: at every node the flows leaving sum to the injection (Eq. 4).
    Voltage law: around every unit square of the lattice the angle drops
    flow / susceptance sum to zero.  Tolerance: rounding only.
    """
    cols, rows = 12, 9
    base = lattice([cols, rows], periodic=False)
    u, v, _ = edge_list(base)
    rng = np.random.default_rng(7)
    b = rng.uniform(0.2, 5.0, u.size)
    g = StaticGraph.from_edges(base.n_nodes, u, v, b)
    p = _balanced(g.n_nodes, 8)
    s = dc_power_flow(g, p)
    f = s["line_flow"]
    assert np.allclose(node_balance(g.n_nodes, s["line_from"], s["line_to"], f), p, rtol=0, atol=EXACT)
    drop = {(int(a), int(c)): fl / w for a, c, fl, w in zip(u, v, f, b, strict=True)}

    def d(a: int, c: int) -> float:
        return drop[(a, c)] if a < c else -drop[(c, a)]

    for y in range(rows - 1):
        for x in range(cols - 1):
            i = x + cols * y
            loop = d(i, i + 1) + d(i + 1, i + 1 + cols) + d(i + 1 + cols, i + cols) + d(i + cols, i)
            assert abs(loop) < EXACT
    r = simulate("PM-149", g, injections=p)
    assert r.scalars["balance_error"] < EXACT
    assert r.scalars["total_supply"] == pytest.approx(p[p > 0].sum())


def test_dc_flow_on_hand_worked_networks() -> None:
    """Small networks solved by hand.

    * One line of susceptance 2 carrying 1: angle difference 1/2.
    * A path: every line carries the injections summed up to it.
    * A triangle of equal lines, 1 in at node 0 and out at node 2: the direct
      line has susceptance 1, the detour through node 1 has 1/2 (two in
      series), so the split is 2/3 and 1/3.
    * Two parallel routes of susceptance 3 and 1 (each two equal lines in
      series, 6+6 and 2+2): the flow divides 3 : 1.
    """
    s = dc_power_flow(StaticGraph.from_edges(2, [0], [1], [2.0]), [1.0, -1.0])
    assert s["line_flow"][0] == pytest.approx(1.0) and s["angle"][1] == pytest.approx(-0.5)

    s = dc_power_flow(StaticGraph.from_edges(4, [0, 1, 2], [1, 2, 3], [1.0, 4.0, 0.5]),
                      [3.0, -1.0, 2.0, -4.0])
    assert s["line_flow"] == pytest.approx([3.0, 2.0, 4.0])

    s = dc_power_flow(StaticGraph.from_edges(3, [0, 0, 1], [1, 2, 2]), [1.0, 0.0, -1.0])
    assert list(zip(s["line_from"], s["line_to"], strict=True)) == [(0, 1), (0, 2), (1, 2)]
    assert s["line_flow"] == pytest.approx([1 / 3, 2 / 3, 1 / 3])

    g = StaticGraph.from_edges(4, [0, 1, 0, 2], [1, 3, 2, 3], [6.0, 6.0, 2.0, 2.0])
    s = dc_power_flow(g, [8.0, 0.0, 0.0, -8.0])
    flow = dict(zip(zip(s["line_from"].tolist(), s["line_to"].tolist(), strict=True),
                    s["line_flow"].tolist(), strict=True))
    assert flow[(0, 1)] == pytest.approx(6.0) and flow[(1, 3)] == pytest.approx(6.0)
    assert flow[(0, 2)] == pytest.approx(2.0) and flow[(2, 3)] == pytest.approx(2.0)


def test_dc_flow_is_slack_independent_and_linear() -> None:
    """Statements of Sec. 3.2: the flows do not depend on the slack node, and the
    equations are linear.  Also: separate parts are solved on their own (Sec. 3),
    and unbalanced supply and demand is refused rather than silently balanced.

    Slack independence is tested by renumbering the nodes, which changes the
    reference node (the lowest-numbered one) and must leave every flow as it was.
    """
    n = 60
    g = _connected_weighted(n, 3)
    p, q = _balanced(n, 4), _balanced(n, 5)
    s = dc_power_flow(g, p)
    u, v, w = edge_list(g)
    perm = np.random.default_rng(6).permutation(n)
    g2 = StaticGraph.from_edges(n, perm[u], perm[v], w)
    p2 = np.empty(n)
    p2[perm] = p
    s2 = dc_power_flow(g2, p2)
    assert s2["angle"][0] == 0.0 and perm[0] != 0
    a = {(int(perm[i]), int(perm[j])): f for i, j, f in zip(u, v, s["line_flow"], strict=True)}
    for i, j, f in zip(s2["line_from"], s2["line_to"], s2["line_flow"], strict=True):
        ref = a[(int(i), int(j))] if (int(i), int(j)) in a else -a[(int(j), int(i))]
        assert f == pytest.approx(ref, abs=EXACT)
    both = dc_power_flow(g, 2.0 * p - 3.0 * q)["line_flow"]
    assert np.allclose(both, 2.0 * s["line_flow"] - 3.0 * dc_power_flow(g, q)["line_flow"],
                       rtol=0, atol=EXACT)
    # two separate lines, each balanced
    two = StaticGraph.from_edges(4, [0, 2], [1, 3])
    assert dc_power_flow(two, [1.0, -1.0, -2.0, 2.0])["line_flow"] == pytest.approx([1.0, -2.0])
    with pytest.raises(ValueError, match="balance"):
        dc_power_flow(two, [1.0, 0.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="balance"):
        simulate("PM-149", g, injections=np.ones(n))
    with pytest.raises(ValueError, match="one value per node"):
        simulate("PM-149", g, injections=[1.0, -1.0])
    with pytest.raises(ValueError, match="positive"):
        dc_power_flow(StaticGraph.from_edges(2, [0], [1], [-1.0]), [1.0, -1.0])


def test_dc_flow_large_networks_iterative_path() -> None:
    """Above 3000 unknowns the solver first tries conjugate gradients.  That path
    against the factorisation on a 70 x 70 lattice (4899 unknowns): flows must
    agree to 1e-7 of the largest flow (the iteration stops at a relative residual
    of 1e-12; the lattice's condition number, about 10^4, bounds how far the
    solution can then be off).  And Kirchhoff's current law on a random network
    of 20 000 nodes with several separate parts, to 1e-8 of the largest injection.
    """
    side = 70
    g = lattice([side, side], periodic=False)
    n = g.n_nodes
    p = _balanced(n, 11)
    eu, ev, w = edge_list(g)
    slack, zero = np.array([0]), np.zeros(1)
    auto = solve_potentials(n, eu, ev, w, p, slack, zero, "auto")
    direct = solve_potentials(n, eu, ev, w, p, slack, zero, "direct")
    assert not np.array_equal(auto, direct)  # two different computations
    f_auto, f_direct = auto[eu] - auto[ev], direct[eu] - direct[ev]
    assert np.abs(f_auto - f_direct).max() < 1e-7 * np.abs(f_direct).max()
    assert np.allclose(dc_power_flow(g, p)["line_flow"], f_auto, rtol=0, atol=0)

    big = erdos_renyi(20_000, 6.0, seed=5)
    label = dc_power_flow(big, np.zeros(big.n_nodes))["component"]
    assert label.max() >= 1  # more than one part
    q = np.random.default_rng(12).normal(size=big.n_nodes)
    q -= (np.bincount(label, weights=q) / np.bincount(label))[label]
    s = dc_power_flow(big, q)
    resid = node_balance(big.n_nodes, s["line_from"], s["line_to"], s["line_flow"]) - q
    assert np.abs(resid).max() < 1e-8 * np.abs(q).max()


# ------------------------------------------------------------------ PM-188
def _bars(rows: int, cols: int) -> dict[str, list[int]]:
    """First and last row of ``lattice([cols, rows])`` (node = column + cols * row)."""
    return {"positive": list(range(cols)), "negative": list(range((rows - 1) * cols, rows * cols))}


def test_fuse_series_and_parallel_by_hand() -> None:
    """Resistor networks solved by hand (every fuse: resistance 1, burns at voltage 1).

    * Two fuses in series: conductance 1/2, each sees half the applied voltage,
      so 2 volts burn one; the bars are 2 links apart, so 1 per unit length.
    * A direct fuse in parallel with two in series: conductance 1 + 1/2.  The
      direct fuse sees the full voltage and burns at 1 (length 1).  What is
      left is the series pair: conductance 1/2, burning at 2.
    * A fuse leading nowhere carries no current and never burns.
    """
    r = simulate("PM-188", StaticGraph.from_edges(3, [0, 1], [1, 2]), p=1.0, positive=[0], negative=[2])
    assert r.scalars["conductance_first"] == pytest.approx(0.5)
    assert r.scalars["voltage_first"] == pytest.approx(1.0) and r.scalars["length"] == 2
    assert r.scalars["n_burnt"] == 1 and r.stop_reason == "absorbed"
    assert (r.events["burnt_from"][0], r.events["burnt_to"][0]) == (0, 1)  # the tie goes to the first link

    g = StaticGraph.from_edges(4, [0, 0, 2, 1], [1, 2, 1, 3])  # 0-1 direct, 0-2-1 detour, 1-3 dead end
    r = simulate("PM-188", g, p=1.0, positive=[0], negative=[1])
    assert r.scalars["length"] == 1 and r.scalars["n_burnt"] == 2
    assert r.scalars["conductance_first"] == pytest.approx(1.5)
    assert r.scalars["voltage_first"] == pytest.approx(1.0)
    assert r.scalars["conductance_last"] == pytest.approx(0.5)
    assert r.scalars["voltage_last"] == pytest.approx(2.0)
    assert list(r.series["burnt fuses"]) == [0, 1, 2]
    assert r.series["conductance"] == pytest.approx([1.5, 0.5, 0.0])
    assert list(zip(r.events["burnt_from"], r.events["burnt_to"], strict=True)) == [(0, 1), (0, 2)]
    # states: 0 positive bar, 1 negative bar, 2 carrying current, 3 no current
    assert list(r.node["final_state"]) == [0, 1, 3, 3]

    # no fuse at all: nothing conducts, nothing burns
    r = simulate("PM-188", g, p=0.0, positive=[0], negative=[1])
    assert r.scalars["n_burnt"] == 0 and r.scalars["conductance_first"] == 0.0
    assert np.isnan(r.scalars["voltage_first"]) and np.isnan(r.scalars["voltage_last"])


def _fuses(seed: int, m: int, p: float) -> np.ndarray:
    """Which links are fuses in realisation 0 of a run with this seed: the engine
    draws one uniform number per link, in link order, from the run's stream."""
    return generator(int(derive_seeds(seed, 1)[0])).random(m) < p


def _dense_voltages(n: int, eu: np.ndarray, ev: np.ndarray, on: np.ndarray, plus: np.ndarray,
                    minus: np.ndarray) -> np.ndarray:
    """Independent reference: node voltages with the bars at 1 and 0 from the
    dense Laplacian, the bar rows eliminated by hand and the rest solved with
    ``numpy.linalg.lstsq`` (pieces touching no bar make the matrix singular;
    least squares still returns the right drops on the pieces that do)."""
    lap = np.zeros((n, n))
    for a, b in zip(eu[on], ev[on], strict=True):
        lap[a, a] += 1
        lap[b, b] += 1
        lap[a, b] -= 1
        lap[b, a] -= 1
    x = np.zeros(n)
    x[plus] = 1.0
    bar = np.zeros(n, bool)
    bar[plus] = bar[minus] = True
    free = np.flatnonzero(~bar)
    x[free] = np.linalg.lstsq(lap[np.ix_(free, free)], -lap[np.ix_(free, np.flatnonzero(bar))] @ x[bar],
                              rcond=None)[0]
    return x


def test_fuse_voltages_match_independent_dense_solve() -> None:
    """The shared sparse kernel against a dense solve on diluted lattices.

    Compared: the voltage drop across every conducting link (drops, not node
    voltages, because a piece touching neither bar has no defined voltage) and
    the conductance the engine reports before any fuse burns.  Tolerance:
    rounding, with a margin for the least-squares reference.
    """
    rows, cols = 9, 8
    g = lattice([cols, rows], periodic=False)
    n = g.n_nodes
    eu, ev, _ = edge_list(g)
    bars = _bars(rows, cols)
    plus, minus = np.asarray(bars["positive"]), np.asarray(bars["negative"])
    fixed = np.concatenate([plus, minus])
    value = np.concatenate([np.ones(cols), np.zeros(cols)])
    for seed in range(6):
        on = np.random.default_rng(seed).random(eu.size) < 0.7
        x = solve_potentials(n, eu, ev, on.astype(float), np.zeros(n), fixed, value)
        ref = _dense_voltages(n, eu, ev, on, plus, minus)
        known = np.isfinite(x)
        both = on & known[eu] & known[ev]
        assert both.sum() > 40
        assert np.allclose(x[eu[both]] - x[ev[both]], ref[eu[both]] - ref[ev[both]], rtol=0, atol=1e-8)
    # the engine's first conductance: current out of the positive bar at unit voltage
    for seed in range(6):
        r = simulate("PM-188", g, p=0.8, **bars, seed=seed)
        on = _fuses(seed, eu.size, 0.8)
        assert int(on.sum()) == r.scalars["n_fuses"]
        ref = _dense_voltages(n, eu, ev, on, plus, minus)
        leaving = sum(ref[a] - ref[b] for a, b in zip(eu[on], ev[on], strict=True) if a < cols <= b)
        assert r.scalars["conductance_first"] == pytest.approx(leaving, abs=1e-8)


def test_fuse_undiluted_lattice_statements() -> None:
    """What the paper says about p = 1, on 13 x 12 and 21 x 20 lattices.

    * The drop across every bond between the bars is the same, so the first
      fuse burns at an external voltage of 1 per unit length (p. L-588; the
      paper prints 'V_fin' in that sentence but gives the reason for V_in).
    * Initial conductance: columns / (rows - 1), exact (parallel chains).
    * The ratio of burnt fuses lying along the bars to those across is zero
      (p. L-590, 'one expects this ratio to be zero'): the crack runs straight
      across and burns exactly one fuse per column.
    * V_fin is smaller than V_in (p. L-588, 'considerably smaller').
    The first three are exact up to rounding.
    """
    for rows, cols in ((13, 12), (21, 20)):
        r = simulate("PM-188", lattice([cols, rows], periodic=False), p=1.0, **_bars(rows, cols))
        assert r.scalars["length"] == rows - 1
        assert r.scalars["voltage_first"] == pytest.approx(1.0, abs=EXACT)
        assert r.scalars["conductance_first"] == pytest.approx(
            analytic.uniform_lattice_conductance(rows, cols), abs=EXACT)
        a, b = r.events["burnt_from"], r.events["burnt_to"]
        assert r.scalars["n_burnt"] == cols
        assert np.all(b - a == cols)  # every burnt fuse joins two rows
        assert np.unique(a // cols).size == 1  # all in the same layer
        assert r.scalars["voltage_last"] < 0.5 * r.scalars["voltage_first"]
        # the voltage needed falls monotonically as the crack grows (p. L-587)
        assert np.all(np.diff(r.events["breaking_voltage"]) < 0)


def test_fuse_last_fuse_carries_the_whole_current() -> None:
    """'Just before the network breaks ... a single bond along which the entire
    current of the network must pass' (pp. L-587/588).

    With unit resistance and unit threshold the last fuse burns when its
    current is 1, so the total current, conductance x applied voltage, must be 1
    at that moment: G_fin x V_fin x length = 1.  Exact up to rounding; checked
    on 40 diluted lattices.  Also: burning is irreversible and the conductance
    never rises when a fuse is removed (Rayleigh monotonicity).
    """
    rows, cols = 13, 12
    g = lattice([cols, rows], periodic=False)
    done = 0
    for seed in range(40):
        r = simulate("PM-188", g, p=0.75, **_bars(rows, cols), seed=seed)
        if r.scalars["n_burnt"] == 0:
            assert r.scalars["conductance_first"] == 0.0
            continue
        done += 1
        s = r.scalars
        assert s["conductance_last"] * s["voltage_last"] * s["length"] == pytest.approx(1.0, abs=1e-8)
        assert np.all(np.diff(r.series["conductance"]) <= 1e-12)
        assert r.series["conductance"][-1] == 0.0
        pairs = set(zip(r.events["burnt_from"].tolist(), r.events["burnt_to"].tolist(), strict=True))
        assert len(pairs) == s["n_burnt"]
    assert done >= 35


def _reference_fuse(n: int, eu: np.ndarray, ev: np.ndarray, on: np.ndarray, plus: list[int],
                    minus: list[int], length: int) -> tuple[list[int], list[float]]:
    """The whole breaking process written independently: each bar is merged into
    one node, only the piece joining the two is kept, and the voltages come from a
    dense solve.  Returns the burnt links and the external voltages per unit length."""
    on = on.copy()
    burnt: list[int] = []
    volts: list[float] = []
    merged = np.arange(n)
    merged[plus] = plus[0]
    merged[minus] = minus[0]
    while True:
        a, b = merged[eu], merged[ev]
        live = on & (a != b)
        # nodes reachable from the positive bar
        seen = {plus[0]}
        frontier = [plus[0]]
        nbr: dict[int, list[int]] = {}
        for x, y in zip(a[live].tolist(), b[live].tolist(), strict=True):
            nbr.setdefault(x, []).append(y)
            nbr.setdefault(y, []).append(x)
        while frontier:
            x = frontier.pop()
            for y in nbr.get(x, []):
                if y not in seen:
                    seen.add(y)
                    frontier.append(y)
        if minus[0] not in seen:
            return burnt, volts
        nodes = sorted(seen)
        pos = {x: k for k, x in enumerate(nodes)}
        lap = np.zeros((len(nodes), len(nodes)))
        for x, y in zip(a[live].tolist(), b[live].tolist(), strict=True):
            if x in pos:
                i, j = pos[x], pos[y]
                lap[i, i] += 1
                lap[j, j] += 1
                lap[i, j] -= 1
                lap[j, i] -= 1
        ip, im = pos[plus[0]], pos[minus[0]]
        free = [k for k in range(len(nodes)) if k not in (ip, im)]
        x_all = np.zeros(len(nodes))
        x_all[ip] = 1.0
        if free:
            x_all[free] = np.linalg.solve(lap[np.ix_(free, free)], -lap[free, ip])
        drop = np.zeros(eu.size)
        for e in np.flatnonzero(live):
            if int(a[e]) in pos:
                drop[e] = abs(x_all[pos[int(a[e])]] - x_all[pos[int(b[e])]])
        top = drop.max()
        e = int(np.flatnonzero(drop >= top * (1 - 1e-9))[0])
        burnt.append(e)
        volts.append(1.0 / top / length)
        on[e] = False


def test_fuse_matches_independent_reference_implementation() -> None:
    """Whole runs against an independent implementation of the paper's procedure
    (bars merged into single nodes, dense solves, plain Python search).

    Same fuses, same tie rule; the sequence of burnt links must be identical and
    the voltages equal to rounding.  10 x 9 lattices at p = 0.8 and a random
    graph with one-node bars.
    """
    rows, cols = 10, 9
    g = lattice([cols, rows], periodic=False)
    eu, ev, _ = edge_list(g)
    bars = _bars(rows, cols)
    compared = 0
    for seed in range(12):
        r = simulate("PM-188", g, p=0.8, **bars, seed=seed)
        on = _fuses(seed, eu.size, 0.8)
        assert int(on.sum()) == r.scalars["n_fuses"]
        burnt, volts = _reference_fuse(g.n_nodes, eu, ev, on, bars["positive"], bars["negative"], rows - 1)
        got = [int(np.flatnonzero((eu == a) & (ev == b))[0])
               for a, b in zip(r.events["burnt_from"], r.events["burnt_to"], strict=True)]
        assert got == burnt
        assert np.allclose(r.events["breaking_voltage"], volts, rtol=1e-8, atol=0)
        compared += len(burnt)
    assert compared > 50
    er = erdos_renyi(60, 5.0, seed=9)
    u, v, _ = edge_list(er)
    r = simulate("PM-188", er, p=1.0, positive=[0], negative=[59])
    burnt, volts = _reference_fuse(60, u, v, np.ones(u.size, bool), [0], [59], int(r.scalars["length"]))
    assert len(burnt) == r.scalars["n_burnt"] >= 1
    assert np.allclose(r.events["breaking_voltage"], volts, rtol=1e-8, atol=0)


def test_fuse_voltages_match_figure_3() -> None:
    """V_in and V_fin against Fig. 3 of the paper (80 x 80 lattice, 25 samples for p > 0.55).

    Fig. 3 is a log-log plot; the values below were read off it by pixel position
    (reading error about 5 %).  With p_c = 1/2:

    =====  ==================  ==================
    p      V_in (error bar)    V_fin (error bar)
    =====  ==================  ==================
    0.7    0.38 (0.34 - 0.43)  0.176 (0.15 - 0.21)
    0.6    0.40 (0.35 - 0.46)  0.335 (0.25 - 0.42)
    =====  ==================  ==================

    Here: 81 x 81 nodes (80 bonds between the bars; the paper does not say whether
    80 counts nodes or bonds), 25 realisations.  The test asserts that the
    ensemble mean lies inside the paper's error bar.  Measured when written:
    p = 0.7: V_in 0.421 +- 0.010, V_fin 0.171 +- 0.006; p = 0.6: V_in 0.441 +- 0.010,
    V_fin 0.321 +- 0.016 (mean +- standard error).  V_in comes out about 10 % above
    the centre of the paper's symbols at both p, which is inside its bars but more
    than my standard error; the cause was not established (the paper relaxes the
    voltages iteratively and does not state its lattice convention).
    """
    g = lattice([81, 81], periodic=False)
    paper = {0.7: ((0.34, 0.43), (0.15, 0.21)), 0.6: ((0.35, 0.46), (0.25, 0.42))}
    for p, (vin, vfin) in paper.items():
        e = ensemble("PM-188", g, {"p": p, **_bars(81, 81)}, n=25, seed=1)
        first, last = e.scalars["voltage_first"], e.scalars["voltage_last"]
        assert not np.isnan(first).any()  # every sample spans at these p
        assert vin[0] < first.mean() < vin[1], (p, first.mean())
        assert vfin[0] < last.mean() < vfin[1], (p, last.mean())
        assert last.mean() < first.mean()  # p. L-588: V_fin below V_in away from p_c
