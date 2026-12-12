"""Verification of engine E7: the Bak-Tang-Wiesenfeld sandpile (PM-086).

Source: Bak, Tang, Wiesenfeld, Phys. Rev. Lett. 59, 381 (1987).  The rule (p. 382):
a site of a square array whose integer z exceeds K loses 4 and its four
neighbours gain 1 each; z is held at 0 on the boundary, which is represented
here by removing the units sent over the edge of the array.
"""

from __future__ import annotations

import numba
import numpy as np
import pytest
import scipy.sparse as sps
from numpy.typing import NDArray

from unde import analytic, ensemble, simulate
from unde.engines import sandpile as sp
from unde.engines.e7_sandpile import prepare_pile
from unde.extremes import fit_power_law
from unde.run.results import EnsembleResult
from unde.substrates import erdos_renyi, lattice
from unde.substrates.static import StaticGraph

K = 3
Ints = NDArray[np.int64]


def _open(a: int, b: int) -> StaticGraph:
    return lattice([a, b], periodic=False)


def _avalanche(g: StaticGraph, z: Ints, site: int) -> tuple[Ints, Ints, tuple[int, int, int, int]]:
    """Run the synchronous kernel on a copy: (final z, topplings per site, counters)."""
    w = z.copy()
    count = np.zeros(g.n_nodes, np.int64)
    out = sp.avalanche(w, g.indptr, g.indices, K, 4, site, count)
    return w, count, tuple(int(x) for x in out)  # type: ignore[return-value]


# ------------------------------------------------- independent implementations
def _reference_one_at_a_time(z: Ints, rows: int, cols: int, rng: np.random.Generator | None
                             ) -> tuple[Ints, Ints, int]:
    """Topple a single unstable site at a time on a 2-D array with a border of
    sink cells: a random unstable site if ``rng`` is given, else the first in
    row order.  Returns (final z, topplings per site, units that reached the border).
    Shares no code or data structure with the kernels."""
    grid = np.zeros((rows + 2, cols + 2), np.int64)
    grid[1:-1, 1:-1] = z.reshape(rows, cols)
    count = np.zeros((rows + 2, cols + 2), np.int64)
    while True:
        unstable = np.argwhere(grid[1:-1, 1:-1] > K) + 1
        if not len(unstable):
            break
        r, c = unstable[rng.integers(len(unstable))] if rng is not None else unstable[0]
        grid[r, c] -= 4
        count[r, c] += 1
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            grid[r + dr, c + dc] += 1
    inner = grid[1:-1, 1:-1].copy()
    return inner.ravel(), count[1:-1, 1:-1].ravel(), int(grid.sum() - inner.sum())


def _reference_synchronous(z: Ints, rows: int, cols: int) -> tuple[Ints, int]:
    """The paper's synchronous update on whole arrays: (final z, number of updates)."""
    grid = z.reshape(rows, cols).copy()
    updates = 0
    while True:
        over = grid > K
        if not over.any():
            return grid.ravel(), updates
        updates += 1
        grid -= 4 * over
        grid[1:, :] += over[:-1, :]
        grid[:-1, :] += over[1:, :]
        grid[:, 1:] += over[:, :-1]
        grid[:, :-1] += over[:, 1:]


# ----------------------------------------------------------------------- tests
def test_small_piles_worked_by_hand() -> None:
    """Three piles small enough to topple on paper (K = 3; a site topples above 3).

    * 2 x 2, every site at 3, one unit added at a corner.  Every site has two
      neighbours, so each toppling loses 2 units over the edge.
      Update 1: the corner (4) topples -> 0, its two neighbours -> 4.
      Update 2: both topple -> 0; the first corner gets 2, the opposite one 3 + 2 = 5.
      Update 3: the opposite corner topples -> 1, its neighbours -> 1.
      Result (2, 1, 1, 1): 4 sites, 4 topplings, 3 updates, 8 units lost (13 - 8 = 5).
    * 3 x 3, every site at 3, one unit added at the centre.
      Update 1: centre -> 0, the four edge sites -> 4.
      Update 2: the edge sites topple -> 0 (1 unit lost each); centre -> 4, corners -> 5.
      Update 3: centre -> 0 and corners -> 1 (2 lost each); each edge site gets 1 + 2 = 3.
      Result: centre 0, edges 3, corners 1; 9 sites, 10 topplings (the centre
      twice), 3 updates, 12 units lost (28 - 12 = 16).
    * 3 x 3, all 0 except the centre: at 3, the added unit topples it once and
      nothing else (1 site, 1 toppling, 1 update, 0 lost); at 2, nothing topples.
    """
    g2 = _open(2, 2)
    z, count, out = _avalanche(g2, np.full(4, 3, np.int64), 0)
    assert z.tolist() == [2, 1, 1, 1] and count.tolist() == [1, 1, 1, 1]
    assert out == (4, 4, 3, 8)

    g3 = _open(3, 3)
    z, count, out = _avalanche(g3, np.full(9, 3, np.int64), 4)
    assert z.tolist() == [1, 3, 1, 3, 0, 3, 1, 3, 1]
    assert count.tolist() == [1, 1, 1, 1, 2, 1, 1, 1, 1]
    assert out == (9, 10, 3, 12)

    start = np.zeros(9, np.int64)
    start[4] = 3
    z, count, out = _avalanche(g3, start, 4)
    assert z.tolist() == [0, 1, 0, 1, 0, 1, 0, 1, 0] and out == (1, 1, 1, 0)
    start[4] = 2
    z, count, out = _avalanche(g3, start, 4)
    assert z.tolist() == [0, 0, 0, 0, 3, 0, 0, 0, 0] and out == (0, 0, 0, 0)

    # the stack kernel used to prepare piles gives the same answers
    for g, first, site in ((g2, np.full(4, 3, np.int64), 0), (g3, np.full(9, 3, np.int64), 4)):
        expect, count, out = _avalanche(g, first, site)
        w = first.copy()
        w[site] += 1
        assert sp.relax(w, g.indptr, g.indices, K, 4) == (out[1], out[3])
        assert np.array_equal(w, expect)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_final_configuration_does_not_depend_on_toppling_order(seed: int) -> None:
    """The same start is relaxed in four orders and must end identically
    (final values, topplings per site, units lost):

    1. the stack kernel ``relax`` (a site topples as often as it can per visit),
    2. the synchronous kernel ``sweep`` (the paper's update),
    3. an independent NumPy routine toppling one random unstable site at a time,
    4. the same routine always toppling the first unstable site in row order.

    Two starts are used on a 9 x 12 array (not square, so that a transposed
    indexing would show): random values far above K, as in the preparation of a
    pile, and the relaxed pile plus one unit at each site in turn.  The number
    of synchronous updates is compared with a whole-array NumPy version of the
    paper's update."""
    cols, rows = 9, 12
    g = _open(cols, rows)
    n = g.n_nodes
    rng = np.random.default_rng(seed)
    start = rng.integers(K + 1, K + 9, size=n).astype(np.int64)

    by_stack = start.copy()
    topplings, lost = sp.relax(by_stack, g.indptr, g.indices, K, 4)

    by_sweep = start.copy()
    count = np.zeros(n, np.int64)
    active = np.flatnonzero(by_sweep > K).astype(np.int64)
    nxt, stamp = np.empty(n, np.int64), np.zeros(n, np.int64)
    m, updates, lost_sweep = active.size, 0, 0
    active = np.concatenate([active, np.empty(n - m, np.int64)])
    while m:
        updates += 1
        m, gone, _ = sp.sweep(by_sweep, g.indptr, g.indices, K, 4, active, m, nxt, stamp, updates, count)
        lost_sweep += gone
        active, nxt = nxt, active

    ref_random, count_random, lost_random = _reference_one_at_a_time(start, rows, cols, rng)
    ref_first, count_first, lost_first = _reference_one_at_a_time(start, rows, cols, None)
    ref_sync, updates_sync = _reference_synchronous(start, rows, cols)

    assert topplings > 5 * n  # a long relaxation, not a trivial one
    for other in (by_sweep, ref_random, ref_first, ref_sync):
        assert np.array_equal(by_stack, other)
    assert np.array_equal(count, count_random) and np.array_equal(count, count_first)
    assert count.sum() == topplings
    assert lost == lost_sweep == lost_random == lost_first
    assert updates == updates_sync
    assert by_stack.min() >= K - 3 and by_stack.max() <= K

    # single avalanches from the relaxed pile
    sizes = []
    for site in range(n):
        z, count, (n_sites, n_topplings, n_updates, n_lost) = _avalanche(g, by_stack, site)
        first = by_stack.copy()
        first[site] += 1
        ref, ref_count, ref_lost = _reference_one_at_a_time(first, rows, cols, rng)
        _, ref_updates = _reference_synchronous(first, rows, cols)
        assert np.array_equal(z, ref) and np.array_equal(count, ref_count)
        assert (n_sites, n_topplings, n_lost) == (np.count_nonzero(ref_count), ref_count.sum(), ref_lost)
        assert n_updates == ref_updates
        sizes.append(n_sites)
    assert max(sizes) > 1 and min(sizes) == 0  # avalanches of several sites and none at all both occur


def test_units_are_conserved_except_at_the_edge() -> None:
    """For 300 runs on a 20 x 20 array through the public interface, with n_i the
    number of topplings of site i, A the adjacency matrix and e the unit vector
    of the perturbed site:

    * final = prepared + e - 4 n + A n exactly (each toppling moves 4 units, one
      to each neighbour that exists);
    * units lost = sum_i n_i (4 - degree_i) = total before + 1 - total after, so
      nothing is lost unless a site on the edge toppled;
    * all values end within K - 3 .. K; size, topplings and duration agree with n.
    """
    g = _open(20, 20)
    adj = sps.csr_matrix((np.ones(g.indices.size, np.int64), g.indices, g.indptr), shape=(400, 400))
    degree = np.diff(g.indptr)
    seen_loss = seen_interior = 0
    for k in range(300):
        r = simulate("PM-086", g, piles=4, seed=3, realisation=k)
        before, after, n = (r.node[name].astype(np.int64) for name in ("height_before", "height", "topplings"))
        e = np.zeros(400, np.int64)
        e[r.scalars["site"]] = 1
        assert np.array_equal(after, before + e - 4 * n + adj @ n)
        lost = int(n @ (4 - degree))
        assert r.scalars["lost"] == lost == before.sum() + 1 - after.sum()
        assert before.min() >= K - 3 and before.max() <= K and after.min() >= K - 3 and after.max() <= K
        assert r.scalars["size"] == np.count_nonzero(n) and r.scalars["topplings"] == n.sum()
        assert (r.scalars["duration"] == 0) == (n.sum() == 0) and r.scalars["duration"] <= n.sum()
        assert r.stop_reason == "absorbed"
        if not n[degree < 4].any():
            assert lost == 0
            seen_interior += int(n.sum() > 0)
        seen_loss += int(lost > 0)
    assert seen_loss >= 10 and seen_interior >= 10  # both kinds of avalanche were exercised


def test_prepared_arrays_and_runs_are_reproducible() -> None:
    """The critical state is part of the model's definition, so it must not
    depend on how runs are scheduled.  Checked: a prepared array is a function
    of (lattice, parameters, array number) only; an ensemble gives identical
    scalars with 1 and with several threads, is a prefix of a longer ensemble
    with the same seed, and its member k equals the single run k; another
    ``pile_seed`` gives other arrays; the arrays a run draws cover 0 .. piles - 1."""
    g = _open(30, 30)
    a = prepare_pile(g.indptr, g.indices, K, 4, 8, 0, 2)
    for i in (5, 2, 0, 2):
        again = prepare_pile(g.indptr, g.indices, K, 4, 8, 0, i)
        assert np.array_equal(again, a) == (i == 2)
    assert not np.array_equal(prepare_pile(g.indptr, g.indices, K, 4, 8, 1, 2), a)

    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = ensemble("PM-086", g, piles=6, n=400, seed=9)
    finally:
        numba.set_num_threads(threads)
    many = ensemble("PM-086", g, piles=6, n=400, seed=9)
    longer = ensemble("PM-086", g, piles=6, n=700, seed=9)
    for name in one.scalars:
        assert np.array_equal(one.scalars[name], many.scalars[name])
        assert np.array_equal(one.scalars[name], longer.scalars[name][:400])
    assert set(one.scalars["pile"].tolist()) == set(range(6))
    for k in (0, 123, 399):
        r = simulate("PM-086", g, piles=6, seed=9, realisation=k)
        assert all(one.scalars[name][k] == r.scalars[name] for name in one.scalars)
        assert np.array_equal(r.node["height_before"],
                              prepare_pile(g.indptr, g.indices, K, 4, 8, 0, r.scalars["pile"]))
    # a step limit that cuts an avalanche short gives the same partial result either way
    k = int(np.argmax(one.scalars["duration"]))
    assert one.scalars["duration"][k] > 3
    cut = ensemble("PM-086", g, piles=6, n=k + 1, seed=9, max_steps=3)
    r = simulate("PM-086", g, piles=6, seed=9, realisation=k, max_steps=3)
    assert cut.stop_reasons[k] == r.stop_reason == "step-limit"
    assert cut.scalars["duration"][k] == r.scalars["duration"] == 3
    assert cut.scalars["topplings"][k] == r.scalars["topplings"] < one.scalars["topplings"][k]
    # a shift of K shifts z and changes nothing else (the paper's "no parameters")
    shifted = ensemble("PM-086", g, piles=6, n=400, seed=9, threshold=-7)
    for name in one.scalars:
        assert np.array_equal(one.scalars[name], shifted.scalars[name])
    r7 = simulate("PM-086", g, piles=6, seed=9, realisation=123, threshold=-7)
    r3 = simulate("PM-086", g, piles=6, seed=9, realisation=123)
    assert np.array_equal(r7.node["height"] + 10, r3.node["height"])


def test_only_open_square_lattices_are_accepted() -> None:
    """The source's rule is for a two-dimensional array with a boundary where
    units leave; other graphs are refused instead of being given a made-up rule."""
    for g in (lattice([10, 10], periodic=True), lattice([10], periodic=False),
              lattice([5, 5, 5], periodic=False), erdos_renyi(50, 3.0, seed=1)):
        with pytest.raises(ValueError, match="lattice"):
            simulate("PM-086", g)
    g = _open(10, 10)
    with pytest.raises(ValueError, match="single site"):
        simulate("PM-086", g, initial=2)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-086", g, threshold=2.5)
    assert simulate("PM-086", g, initial=[37]).scalars["site"] == 37


# ------------------------------------------------------------ the paper's exponent
def _density(x: NDArray[np.int64], per_decade: int = 5) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Coarse-grained distribution: counts in logarithmic bins with whole-number
    edges, divided by the number of integers in the bin.  Returns (geometric
    centre of each bin, density)."""
    top = np.log10(x.max() + 1)
    edges = np.unique(np.ceil(10 ** np.arange(0, top + 1.0 / per_decade, 1.0 / per_decade) - 1e-9))
    hist, _ = np.histogram(x, bins=edges)
    return np.sqrt(edges[:-1] * (edges[1:] - 1)), hist / np.diff(edges)


def _slope(x: NDArray[np.int64], lo: float, hi: float) -> float:
    """Minus the least-squares slope of log density against log size on [lo, hi]."""
    centre, density = _density(x)
    ok = (density > 0) & (centre >= lo) & (centre <= hi)
    return float(-np.polyfit(np.log(centre[ok]), np.log(density[ok]), 1)[0])


@pytest.fixture(scope="module")
def paper_ensemble() -> EnsembleResult:
    """The setting of the paper's Fig. 2(a): a 50 x 50 array, 200 prepared arrays
    (the model's defaults), probed here by 250 000 runs."""
    return ensemble("PM-086", _open(50, 50), n=250_000, seed=1987)


def test_size_distribution_slope_matches_paper(paper_ensemble: EnsembleResult) -> None:
    """Paper, p. 383 and Fig. 2(a): for a 50 x 50 array averaged over 200 samples
    the distribution of cluster sizes is a straight line on a log-log plot of
    coarse-grained data, D(s) ~ s^-tau with tau = 0.98, "linear over two decades".

    The same quantity is measured the same way: the least-squares slope of the
    logarithmically binned density of ``size`` (distinct sites toppled, runs
    with no avalanche left out) for s from 1 to 100, the two decades the paper
    names.  Its standard error comes from a bootstrap that resamples whole
    prepared arrays (runs on one array are not independent).

    Tolerance: the paper gives no error for 0.98.  Its estimate rests on the
    same lattice size and number of arrays, so its error is taken to equal the
    one measured here; the tolerance is 3 standard errors of the difference
    plus 0.005 for the paper's rounding to two decimals.  Measured when
    written: tau = 1.000, standard error 0.006, so tolerance 0.030 and
    difference 0.020.

    What this does not show.  (1) The slope depends on the fitted range, which
    the paper does not state: 0.99 on [1, 50], 1.005 on [1, 200], and 1.025 on
    [1, 1000], where the finite-size fall-off the paper mentions sets in and the
    difference from 0.98 exceeds this tolerance.  (2) It depends on the
    unspecified distribution of the random start: 0.99 to 1.02 for
    initial_excess 4 to 32, but 0.96 for 2.  So the agreement is at the level
    of a few per cent and no better.  (3) The paper's second two-dimensional
    exponent, alpha = 0.42 for lifetimes weighted by s/t (Fig. 3a), is NOT
    reproduced: the same procedure applied to ``duration`` gives 0.49 to 0.52
    depending on the range, with a standard error of 0.007.  It is not asserted.
    """
    e = paper_ensemble
    size, pile = np.asarray(e.scalars["size"]), np.asarray(e.scalars["pile"])
    hit = size > 0
    size, pile = size[hit], pile[hit]
    assert size.size > 100_000 and size.max() > 1000  # avalanches up to the scale of the array
    tau = _slope(size, 1, 100)
    members = [np.flatnonzero(pile == i) for i in range(200)]
    rng = np.random.default_rng(0)
    boot = [_slope(size[np.concatenate([members[i] for i in rng.integers(0, 200, 200)])], 1, 100)
            for _ in range(200)]
    se = float(np.std(boot))
    tolerance = 3.0 * np.sqrt(2.0) * se + 0.005
    assert se < 0.01
    assert abs(tau - analytic.btw_reported_exponents()["size"]) < tolerance, (tau, se, tolerance)


def test_unbounded_power_law_is_rejected_by_tail_fit(paper_ensemble: EnsembleResult) -> None:
    """``unde.extremes.fit_power_law`` does NOT return the paper's exponent, and
    this test records why instead of asserting agreement.

    The estimator fits p(s) ~ s^-alpha on [xmin, infinity) by maximum likelihood,
    which requires alpha > 1; the paper's 0.98 is the slope of a distribution
    that is cut off by the size of the array, and no law with exponent below 1
    can extend to infinity.  Applied from xmin = 1 to the avalanche sizes of the
    50 x 50 array the fit gives alpha = 1.26 (standard error 0.003 for the
    10 000 sizes used here), far from 0.98 and from the binned slope 1.00,
    because the missing weight beyond the cut-off is read as a steeper tail.
    With xmin chosen freely the fit moves into the cut-off itself (xmin above 1000,
    alpha about 10).  Neither number is an estimate of the paper's tau.

    What can be asserted honestly is the estimator's own verdict: its
    goodness-of-fit test rejects the unbounded power law (p below 0.1, the
    threshold of Clauset, Shalizi and Newman), so the tool does not mislead."""
    size = np.asarray(paper_ensemble.scalars["size"])
    size = size[size > 0][:10_000]
    fit = fit_power_law(size, xmin=1, n_boot=20, seed=0)
    assert fit.discrete and fit.n_tail == 10_000
    assert fit.p_value is not None and fit.p_value < 0.1
    assert fit.ks > 0.1  # a poor fit by any standard for 10 000 points
    assert fit.alpha > 1.2  # the documented, non-comparable value; see the docstring
