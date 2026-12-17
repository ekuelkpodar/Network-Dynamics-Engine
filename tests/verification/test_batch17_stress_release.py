"""Verification of the Olami-Feder-Christensen earthquake automaton (PM-087).

Source: Olami, Feder, Christensen, Phys. Rev. Lett. 68, 1244 (1992): the
algorithm of p. 1245 (steps 1 to 4 and Eq. 7) on an L x L array with a rigid
boundary.

Checks of different kinds:

* two small arrays worked by hand, with numbers that are exact in binary;
* an independent implementation of the printed algorithm in exact rational
  arithmetic (coordinates and dictionaries instead of the engine's arrays),
  compared earthquake by earthquake;
* the exact balance of force: what the drive adds, minus what is lost, is the
  change of the total;
* a closed form without coupling (alpha = 0): the blocks slip one by one in
  the order of their starting values;
* two numbers published in the source: the exponent B = 0.91 at alpha = 0.20
  (Fig. 3) and B = 0.22 in the conservative case alpha = 0.25 (p. 1247 and
  Fig. 2b), both on a 35 x 35 array as in Fig. 2.

The source does not state the range of sizes over which it fitted its slopes
nor how many earthquakes it left out at the start; those are chosen here and
named in the tests.  The other points of Fig. 2(b) are given only as a plot
and the L^2.2 scaling of the cutoff is not compared.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

import unde
from unde.engines import e7_release, engine_for
from unde.engines.e7_release import earthquake, sequence
from unde.run.config import InitSpec, StopSpec
from unde.substrates.static import StaticGraph

MODEL = "PM-087"


def _lattice(a: int, b: int) -> StaticGraph:
    return unde.graphs.lattice([a, b], periodic=False)


def _quake(graph: StaticGraph, force: np.ndarray, alpha: float, limit: int = 10**9) -> tuple[int, int, float, float, bool]:
    n = graph.n_nodes
    size, sites, added, lost, _tick, capped = earthquake(
        force, graph.indptr, graph.indices, alpha, 1.0, np.empty(n, np.int64), np.empty(n, np.int64),
        np.empty(n, np.float64), np.zeros(n, np.int64), np.zeros(n, np.int64), 0, np.zeros(n, np.int64), limit)
    return int(size), int(sites), float(added), float(lost), bool(capped)


def test_small_array_worked_by_hand() -> None:
    g = _lattice(2, 2)  # sites 0 1 / 2 3: site 0 touches 1 and 2, site 3 touches 1 and 2
    assert [sorted(g.indices[g.indptr[i]:g.indptr[i + 1]]) for i in range(4)] == [[1, 2], [0, 3], [0, 3], [1, 2]]
    # alpha = 1/4, threshold 1.  Largest is site 2 (7/8): 1/8 is added everywhere, giving
    # (7/8, 5/8, 1, 3/8).  Site 2 slips: sites 0 and 3 gain 1/4 -> (9/8, 5/8, 0, 5/8).
    # Site 0 slips with 9/8: sites 1 and 2 gain 9/32 -> (0, 29/32, 9/32, 5/8).  Two slips.
    # Lost: 1 - 2/4 from site 2 and 9/8 - 18/32 from site 0, together 17/16.
    f = np.array([0.75, 0.5, 0.875, 0.25])
    assert _quake(g, f, 0.25) == (2, 2, 0.125, 1.0625, False)
    assert f.tolist() == [0.0, 0.90625, 0.28125, 0.625]
    # next: site 1 (29/32) is largest, 3/32 is added -> (3/32, 1, 12/32, 23/32); it slips alone
    assert _quake(g, f, 0.25) == (1, 1, 0.09375, 0.5, False)
    assert f.tolist() == [0.34375, 0.0, 0.375, 0.96875]
    # two sites exactly equal reach the threshold together: (1/2, 1/4, 1/4, 1/2) + 1/2.
    # Sites 0 and 3 slip: sites 1 and 2 each gain 1/4 twice -> (0, 5/4, 5/4, 0); both slip
    # with 5/4: sites 0 and 3 each gain 5/16 twice -> (5/8, 0, 0, 5/8).  Four slips, lost 9/4.
    f = np.array([0.5, 0.25, 0.25, 0.5])
    assert _quake(g, f, 0.25) == (4, 4, 0.5, 2.25, False)
    assert f.tolist() == [0.625, 0.0, 0.0, 0.625]


def _reference(a: int, b: int, start: list[float], alpha: float, n_quakes: int) -> tuple[list[int], int, list[Fraction], Fraction, Fraction]:
    """The printed algorithm in exact arithmetic on coordinates (x, y), site number x + a*y.

    Returns the sizes, the number of earthquakes before the first one in which
    two sites were exactly tied for the largest value (the comparison with
    floating-point numbers is meaningful up to there), and at that point the
    values, the total added per site and the total lost.
    """
    al = Fraction(alpha)
    force = {(x, y): Fraction(start[x + a * y]) for y in range(b) for x in range(a)}
    sizes: list[int] = []
    added = lost = Fraction(0)
    for _ in range(n_quakes):
        top = max(force.values())
        if sum(1 for v in force.values() if v == top) > 1:
            break
        for k in force:
            force[k] += 1 - top
        added += 1 - top
        size = 0
        while True:
            over = [k for k, v in force.items() if v >= 1]
            if not over:
                break
            size += len(over)
            give = {k: al * force[k] for k in over}
            for k in over:
                force[k] = Fraction(0)
            for (x, y), amount in give.items():
                lost += amount / al
                for nb in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if nb in force:
                        force[nb] += amount
                        lost -= amount
        sizes.append(size)
    return sizes, len(sizes), [force[(i % a, i // a)] for i in range(a * b)], added, lost


@pytest.mark.parametrize(("a", "b", "alpha", "seed"), [(6, 7, 0.2, 1), (5, 5, 0.25, 2), (8, 4, 0.1, 3)])
def test_matches_an_independent_implementation(a: int, b: int, alpha: float, seed: int) -> None:
    g = _lattice(a, b)
    first = unde.simulate(MODEL, g, params={"alpha": alpha}, seed=seed, max_steps=1).node["initial_force"]
    sizes, compared, force, added, lost = _reference(a, b, first.tolist(), alpha, 400)
    # exact ties are frequent (two blocks that slip together rise together), so each case is
    # compared up to its first one; require that this is a comparison of some length
    assert compared >= 100
    run = unde.simulate(MODEL, g, params={"alpha": alpha}, seed=seed, max_steps=compared)
    assert run.stop_reason == "step-limit" and np.array_equal(run.node["initial_force"], first)
    assert run.series["size"][1:].astype(int).tolist() == sizes
    assert max(sizes) > 3 and len(set(sizes)) > 3  # the comparison covers chain reactions
    assert np.allclose(run.node["force"], [float(v) for v in force], rtol=0, atol=1e-10)
    assert run.scalars["earthquakes"] == compared and run.scalars["relaxations"] == sum(sizes)
    assert run.scalars["largest_size"] == max(sizes)
    assert run.scalars["loading"] == pytest.approx(float(added), rel=1e-10)
    assert run.scalars["lost"] == pytest.approx(float(lost), rel=1e-10)
    assert int(run.node["relaxations"].sum()) == sum(sizes)
    assert np.all(run.series["sites"] <= run.series["size"]) and run.series["sites"][1:].min() >= 1


@pytest.mark.parametrize("alpha", [0.0, 0.07, 0.2, 0.25])
def test_force_is_accounted_for_exactly(alpha: float) -> None:
    g = _lattice(12, 9)
    run = unde.simulate(MODEL, g, params={"alpha": alpha, "threshold": 4.0}, seed=4, max_steps=5000)
    s = run.scalars
    before, after = run.node["initial_force"].sum(), run.node["force"].sum()
    # forces are reported in units of the threshold in the scalars, in absolute units per node
    assert after == pytest.approx(before + 4.0 * (g.n_nodes * s["loading"] - s["lost"]), rel=1e-9)
    assert s["mean_force"] == pytest.approx(after / g.n_nodes / 4.0, rel=1e-12)
    assert 0.0 <= run.node["force"].min() and run.node["force"].max() < 4.0
    assert np.all(run.node["initial_force"] < 4.0) and run.node["initial_force"].max() > 3.0
    # a slip of a block with k neighbours loses (1 - k alpha) of at least the threshold
    assert s["lost"] >= (1 - 4 * alpha) * s["relaxations"] - 1e-9
    # the threshold only sets the unit: with threshold 1 the same seed gives the same
    # earthquakes (4 is a power of 2, so the two runs agree digit for digit)
    unit = unde.simulate(MODEL, g, params={"alpha": alpha}, seed=4, max_steps=5000)
    assert np.array_equal(unit.series["size"], run.series["size"])
    assert np.array_equal(4.0 * unit.node["force"], run.node["force"])
    assert unit.scalars["loading"] == s["loading"]


def test_without_coupling_every_earthquake_is_one_slip() -> None:
    g = _lattice(7, 5)
    n = g.n_nodes
    run = unde.simulate(MODEL, g, params={"alpha": 0.0}, seed=9, max_steps=n)
    first = run.node["initial_force"]
    # alpha = 0: blocks do not interact, so they slip one at a time in the order of their
    # starting values; after n earthquakes each has slipped once and the drive has added
    # the threshold minus the smallest starting value
    assert np.all(run.series["size"][1:] == 1) and np.all(run.node["relaxations"] == 1)
    assert run.scalars["loading"] == pytest.approx(1.0 - first.min(), rel=1e-12)
    assert run.scalars["lost"] == pytest.approx(float(n), rel=1e-12)
    gaps = -np.diff(np.sort(first)[::-1])
    assert np.allclose(run.series["loading"][2:], gaps, rtol=0, atol=1e-12)
    assert run.node["force"][np.argmin(first)] == 0.0


def _exponent(alpha: float, seed: int, warmup: int, n_quakes: int, lo: int, hi: int) -> float:
    """1 + B: minus the least-squares slope of log P(E) against log E for lo <= E <= hi."""
    g = _lattice(35, 35)  # the array of the source's Fig. 2
    n = g.n_nodes
    force = np.random.default_rng(seed).random(n)
    count = np.zeros(n, np.int64)
    done, _, _ = sequence(force, g.indptr, g.indices, alpha, 1.0, np.empty(warmup, np.int64), count, 10**9)
    sizes = np.empty(n_quakes, np.int64)
    done, _, _ = sequence(force, g.indptr, g.indices, alpha, 1.0, sizes, count, 10**9)
    assert done == n_quakes
    p = np.bincount(sizes, minlength=hi + 1)[lo:hi + 1] / n_quakes
    assert p.min() > 0
    return float(-np.polyfit(np.log(np.arange(lo, hi + 1)), np.log(p), 1)[0])


@pytest.mark.slow
def test_exponent_at_alpha_0_20_matches_fig_3() -> None:
    # Source, p. 1246 and Fig. 3: P(E) ~ E^-(1+B) with B ~ 0.91 at alpha = 0.20 for L = 15 to 50.
    # Here: L = 35, 10^6 earthquakes left out, 2 x 10^6 measured, slope fitted over 3 <= E <= 100
    # (below the cutoff, which is at a few hundred for this size).  Four seeds gave 1.909 to
    # 1.927 for this fit; moving the fit range within 3..100 moves the slope by about 0.03.
    # The tolerance covers both, and the source's own rounding ('B ~ 0.91').
    slope = _exponent(0.2, seed=2, warmup=1_000_000, n_quakes=2_000_000, lo=3, hi=100)
    assert slope == pytest.approx(1.91, abs=0.05)


@pytest.mark.slow
def test_exponent_of_the_conservative_case_matches_the_paper() -> None:
    # Source, p. 1247: 'between 0.22 for the conservative case and 2.5'; Fig. 2(b) shows
    # B ~ 0.22 at alpha = 0.25 (35 x 35).  Here: 2 x 10^5 earthquakes left out, 10^6 measured,
    # the same fit range as above.
    slope = _exponent(0.25, seed=1, warmup=200_000, n_quakes=1_000_000, lo=3, hi=100)
    assert slope == pytest.approx(1.22, abs=0.05)
    # and the exponent falls as alpha rises (Fig. 2b): steeper at 0.20 than at 0.25
    assert _exponent(0.2, seed=3, warmup=300_000, n_quakes=500_000, lo=3, hi=60) > slope + 0.4


def test_runs_are_reproducible_and_ensembles_agree_with_single_runs() -> None:
    g = _lattice(10, 10)
    a = unde.simulate(MODEL, g, seed=6, max_steps=800, params={"warmup": 500})
    b = unde.simulate(MODEL, g, seed=6, max_steps=800, params={"warmup": 500})
    assert a.scalars == b.scalars and np.array_equal(a.node["force"], b.node["force"])
    assert np.array_equal(a.series["size"], b.series["size"])
    other = unde.simulate(MODEL, g, seed=7, max_steps=800, params={"warmup": 500})
    assert not np.array_equal(a.series["size"], other.series["size"])
    # the warm-up is the same process: a run of 1300 earthquakes ends where 500 + 800 ends
    whole = unde.simulate(MODEL, g, seed=6, max_steps=1300)
    assert np.array_equal(whole.node["force"], a.node["force"])
    assert np.array_equal(whole.series["size"][501:], a.series["size"][1:])
    # the ensemble's one-call path and the stepped run give the same scalars
    spec = unde.models.get(MODEL)
    engine = engine_for("E7", spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params({"warmup": 500}))
    stop = StopSpec(max_steps=800)
    fast, why = engine._one(compiled, InitSpec(), 6, stop)  # type: ignore[attr-defined]
    state = engine.initialise(compiled, InitSpec(), 6)
    assert engine.advance(state, stop) == "step-limit" and why == 2
    slow = engine.scalars(state)  # type: ignore[attr-defined]
    assert fast.keys() == slow.keys()
    assert all(fast[k] == pytest.approx(slow[k], rel=1e-12) for k in fast)
    ens = unde.ensemble(MODEL, g, n=6, seed=1, max_steps=300)
    assert np.all(ens.scalars["earthquakes"] == 300) and len(set(ens.scalars["relaxations"])) > 1


def test_refusals_and_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    g = _lattice(6, 6)
    with pytest.raises(ValueError, match="open edges"):
        unde.simulate(MODEL, unde.graphs.lattice([6, 6], periodic=True), seed=1)
    with pytest.raises(ValueError, match="two-dimensional"):
        unde.simulate(MODEL, unde.graphs.random_regular(20, 4, seed=1), seed=1)
    with pytest.raises(ValueError, match="alpha"):
        unde.simulate(MODEL, g, params={"alpha": 0.26}, seed=1)  # more than is released
    with pytest.raises(ValueError, match="above 0"):
        unde.simulate(MODEL, g, params={"threshold": 0.0}, seed=1)
    with pytest.raises(ValueError, match="whole number"):
        unde.simulate(MODEL, g, params={"warmup": 2.5}, seed=1)
    with pytest.raises(ValueError, match="too large"):
        unde.simulate(MODEL, g, params={"warmup": 1e9}, seed=1)
    # the guard on the work of one step: an earthquake that would pass the limit is cut off,
    # the run ends with 'size-limit' and the cut-off earthquake is not counted
    f = np.array([0.75, 0.5, 0.875, 0.25])
    assert _quake(_lattice(2, 2), f, 0.25, limit=1)[::4] == (1, True)
    monkeypatch.setattr(e7_release, "MAX_RELAXATIONS_PER_SITE", 0.05)  # 1 slip on 36 sites
    free = unde.simulate(MODEL, g, seed=3, max_steps=200)
    cut = unde.simulate(MODEL, g, seed=3, max_steps=200, params={"alpha": 0.2})
    assert cut.stop_reason == "size-limit" and cut.scalars["largest_size"] <= 1
    assert cut.scalars["earthquakes"] < 200 and cut.scalars["earthquakes"] == cut.scalars["relaxations"]
    assert free.scalars == cut.scalars
    ens = unde.ensemble(MODEL, g, n=3, seed=1, max_steps=200)
    assert np.all(ens.scalars["largest_size"] <= 1) and np.all(ens.scalars["earthquakes"] < 200)
