"""Verification of engine E1 group updates: Galam's majority rule (PM-107).

Source: S. Galam, "Minority opinion spreading in random geometry", Eur. Phys.
J. B 25, 403 (2002), read as arXiv:cond-mat/0203553v1.  The paper analyses an
infinite population through its Eq. 4 and prints numbers obtained from it; it
contains no simulation.  The tests therefore check (a) our Eq. 4 against the
printed numbers, (b) the simulated finite process against an exact Markov chain
worked out independently by enumeration, and (c) the simulated process in a
large population against Eq. 4.
"""

from __future__ import annotations

import itertools
from math import sqrt

import numpy as np
import pytest
from scipy.stats import binom

from unde import analytic, ensemble, simulate
from unde.substrates import Hypergraph, equal_groups, gatherings

#: the group-size settings of the paper: shares a_1, a_2, ... of people by group size
SET_A = [0.2, 0.2, 0.2, 0.2, 0.1, 0.1]   # Fig. 1 dashed line, Fig. 2 line 3
SET_B = [0.0, 0.1, 0.9]                  # Fig. 1 plain line
SET_C = [0.2, 0.3, 0.2, 0.2, 0.1, 0.0]   # p. 7, Fig. 2 line 2
SET_D = [0.0, 0.5, 0.5]                  # p. 9, Fig. 2 line 1
SET_E = [0.0, 0.3, 0.7]                  # p. 9, Fig. 2 line 4

#: series printed in the paper, all starting from P+ = 0.70
PRINTED = {
    "A": (SET_A, [0.68, 0.66, 0.63, 0.58, 0.51, 0.41, 0.27, 0.14, 0.05, 0.01, 0.00]),
    "C": (SET_C, [0.66, 0.60, 0.52, 0.41, 0.28, 0.15, 0.05, 0.01, 0.00]),
    "D": (SET_D, [0.64, 0.55, 0.44, 0.30, 0.16, 0.05, 0.00]),
}


def _iterate(shares: list[float], p: float, steps: int) -> np.ndarray:
    out = []
    for _ in range(steps):
        p = float(analytic.majority_rule_map(p, shares))
        out.append(p)
    return np.asarray(out)


def _spread(shares: list[float], p: float, steps: int, n: int) -> np.ndarray:
    """Standard deviation of the simulated support after 1..steps cycles around
    the iterated Eq. 4, to first order in 1/n.

    One cycle adds the variance of the new support given the old one: the
    groups decide almost independently, a group of size k contributes
    k^2 q_k (1 - q_k) with q_k its probability of ending in favour, and there
    are n a_k / k such groups.  Earlier deviations are multiplied by the slope
    of the map, which is above 1 near the unstable fixed point.
    """
    a = np.asarray(shares)
    k = np.arange(1, a.size + 1)
    var, out = 0.0, []
    for _ in range(steps):
        h = 1e-6
        slope = float(analytic.majority_rule_map(p + h, a) - analytic.majority_rule_map(p - h, a)) / (2 * h)
        q = binom.sf(k // 2, k, p)
        var = slope**2 * var + float(np.sum(a * k * q * (1 - q))) / n
        p = float(analytic.majority_rule_map(p, a))
        out.append(sqrt(var))
    return np.asarray(out)


# ------------------------------------------------------------ the map itself
def test_map_reproduces_printed_series() -> None:
    """Galam (2002), pp. 5, 7 and 9: three series of P+ printed to two decimals,
    each starting from 0.70, for the settings called A, C and D here.

    Iterating our Eq. 4 reproduces all 27 printed values to within 0.0052.
    24 of them agree to rounding (0.005).  Three do not: the paper prints 0.41,
    0.41 and 0.30 where exact iteration gives 0.4049, 0.4151 and 0.3051.  The
    tolerance is set by those three; the differences are recorded in the
    model's source notes.  Also checked: the statements that setting A has a
    majority against "within six days", setting C "in less than four days",
    and that setting E reaches 0.00 at the sixteenth cycle."""
    off = 0
    for shares, printed in PRINTED.values():
        got = _iterate(shares, 0.70, len(printed))
        err = np.abs(got - printed)
        assert err.max() < 0.0052
        off += int(np.count_nonzero(err > 0.005))
    assert off == 3
    a = _iterate(SET_A, 0.70, 6)
    assert a[4] > 0.5 > a[5]
    c = _iterate(SET_C, 0.70, 4)
    assert c[2] > 0.5 > c[3]
    e = _iterate(SET_E, 0.70, 16)
    assert e[14] >= 0.005 > e[15]


def test_map_is_a_probability_and_symmetric_for_odd_groups() -> None:
    """Independent check of Eq. 4 by brute force over all 2^k opinions of one
    group (k = 1..7), and of the two properties the paper states: without ties
    (odd k) the rule treats both opinions alike, f(1 - p) = 1 - f(p); with even
    k the tie goes against, so f(1/2) < 1/2."""
    for k in range(1, 8):
        shares = [0.0] * (k - 1) + [1.0]
        for p in (0.1, 0.37, 0.5, 0.8):
            brute = sum(p ** sum(x) * (1 - p) ** (k - sum(x))
                        for x in itertools.product((0, 1), repeat=k) if 2 * sum(x) > k)
            assert float(analytic.majority_rule_map(p, shares)) == pytest.approx(brute, abs=1e-13)
            mirror = float(analytic.majority_rule_map(1 - p, shares))
            if k % 2:
                assert mirror == pytest.approx(1 - brute, abs=1e-13)
        half = float(analytic.majority_rule_map(0.5, shares))
        assert half == pytest.approx(0.5) if k % 2 else half < 0.5


def test_faith_points_match_table_and_text() -> None:
    """Galam (2002), Table 1, Eq. 7 and the values quoted in the text.

    Table 1: unstable fixed point 1 for groups of two, 1/2 for three and five,
    (1 + sqrt 13)/6 for four, "about 0.65" for six.  Eq. 7: 1/(2(1 - a_2)) for
    groups of two and three only.  Text and figure captions: 0.74 (setting A),
    0.56 (B), 0.85 (C), 1 (D), 0.71 (E).  Exact values are compared to 1e-9,
    two-decimal ones to 0.005, except setting A, where the root is 0.7451 and
    the paper prints 0.74 (0.0051 off)."""
    fp = analytic.majority_rule_faith_point
    assert fp([0, 1]) == 1.0
    assert fp([0, 0, 1]) == pytest.approx(0.5, abs=1e-9)
    assert fp([0, 0, 0, 1]) == pytest.approx((1 + sqrt(13)) / 6, abs=1e-9)
    assert fp([0, 0, 0, 0, 1]) == pytest.approx(0.5, abs=1e-9)
    assert fp([0, 0, 0, 0, 0, 1]) == pytest.approx(0.65, abs=0.005)
    for a2 in (0.0, 0.1, 0.3, 0.45):
        assert fp([0, a2, 1 - a2]) == pytest.approx(1 / (2 * (1 - a2)), abs=1e-9)
    for a2 in (0.5, 0.7):  # Eq. 7 gives 1 or more: no tipping point below unanimity
        assert fp([0, a2, 1 - a2]) == 1.0
    assert fp(SET_A) == pytest.approx(0.7451, abs=1e-4)
    assert abs(fp(SET_A) - 0.74) < 0.0052
    assert fp(SET_B) == pytest.approx(0.56, abs=0.005)
    assert fp(SET_C) == pytest.approx(0.85, abs=0.005)
    assert fp(SET_D) == 1.0
    assert fp(SET_E) == pytest.approx(0.71, abs=0.005)


def test_unanimity_can_be_unstable() -> None:
    """The paper says the stable fixed points are always 0 and 1.  That holds
    for every setting it shows, but not in general: the slope of Eq. 4 at
    P+ = 1 is a_1 + 2 a_2, and when it exceeds 1 with larger groups present,
    unanimity is unstable and a stable fixed point appears just below it.
    Example: 51% in pairs, 49% in groups of eleven."""
    shares = [0, 0.51, 0, 0, 0, 0, 0, 0, 0, 0, 0.49]
    assert not analytic.majority_rule_unanimity_is_stable(shares)
    assert analytic.majority_rule_unanimity_is_stable(SET_A)
    pf = analytic.majority_rule_faith_point(shares)
    assert 0.5 < pf < 0.9
    p = 0.95
    for _ in range(2000):
        p = float(analytic.majority_rule_map(p, shares))
    assert pf < p < 0.999 and float(analytic.majority_rule_map(p, shares)) == pytest.approx(p, abs=1e-12)
    assert float(analytic.majority_rule_map(0.9995, shares)) < 0.9995


# ------------------------------------------------- exact small population
def _exact_chain(sizes: list[int]) -> np.ndarray:
    """Transition matrix of the number in favour, by enumerating every way of
    seating k supporters on the n seats (all equally likely after a shuffle)."""
    n = sum(sizes)
    ends = np.cumsum(sizes)
    t = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        for seats in itertools.combinations(range(n), k):
            x = np.zeros(n, np.int64)
            x[list(seats)] = 1
            new = sum(s for s, e in zip(sizes, ends, strict=True) if 2 * x[e - s:e].sum() > s)
            t[k, new] += 1
        t[k] /= t[k].sum()
    return t


def test_exact_small_case_matches_markov_chain() -> None:
    """Twelve people in groups of sizes 1, 2, 2, 3 and 4.

    The number in favour is a Markov chain on 0..12 whose transition matrix is
    obtained here by enumerating all C(12, k) seatings, with no use of the
    engine or of Eq. 4.  From it, by linear algebra: the probability of ending
    with everyone in favour and the mean number of cycles until everyone
    agrees, for each starting number.

    Simulated with 20,000 runs per starting number (7, 9, 10, 11; a different
    seed each, so the comparisons are independent):
      * the distribution of the number in favour after one cycle: every
        probability within 4.5 binomial standard errors (about 40 comparisons),
        and no outcome the chain excludes;
      * the fraction ending all in favour: within 4 binomial standard errors;
      * the mean number of cycles: within 4 standard errors of the mean.
    """
    sizes = [1, 2, 2, 3, 4]
    n = sum(sizes)
    t = _exact_chain(sizes)
    assert t[0, 0] == 1.0 and t[n, n] == 1.0
    inner = np.eye(n - 1) - t[1:n, 1:n]
    win = np.linalg.solve(inner, t[1:n, n])
    cycles = np.linalg.solve(inner, np.ones(n - 1))
    # worked by hand: 11 in favour, one against.  The opponent sits in a pair with
    # probability 4/12 (a tie: the pair turns against, 10 remain), alone with 1/12
    # (nothing changes) and otherwise is outvoted (unanimity).
    assert t[11, 10] == pytest.approx(4 / 12) and t[11, 11] == pytest.approx(1 / 12)
    assert t[11, 12] == pytest.approx(7 / 12)

    ends = np.cumsum(sizes)
    g = Hypergraph.from_groups(n, [range(e - s, e) for s, e in zip(sizes, ends, strict=True)])
    runs = 20_000
    for k0 in (7, 9, 10, 11):
        one = ensemble("PM-107", g, initial=k0, n=runs, seed=100 + k0, max_steps=1)
        freq = np.bincount(one.scalars["final_in_favour"].astype(np.int64), minlength=n + 1) / runs
        row = t[k0]
        assert np.all(freq[row == 0] == 0)
        se = np.sqrt(row * (1 - row) / runs)
        assert np.all(np.abs(freq - row)[row > 0] < 4.5 * se[row > 0])

        full = ensemble("PM-107", g, initial=k0, n=runs, seed=200 + k0)
        assert np.all(full.stop_reasons == "absorbed")
        p = win[k0 - 1]
        assert abs(full.scalars["all_in_favour"].mean() - p) < 4 * sqrt(p * (1 - p) / runs)
        assert np.all(full.scalars["all_in_favour"] + full.scalars["all_against"] == 1)
        c = full.scalars["cycles"]
        assert abs(c.mean() - cycles[k0 - 1]) < 4 * c.std() / sqrt(runs)


# ---------------------------------------------------- large populations
def test_one_cycle_matches_eq4() -> None:
    """One cycle in a population of 1.2 million against Eq. 4.

    For settings A and C and for groups of four only, from five starting levels
    each, the simulated support after one cycle must lie within 4 standard
    deviations of Eq. 4 (15 comparisons).  The standard deviation is that of a
    sum of independent group decisions (see ``_spread``); it is about 0.0005 to
    0.001, so the test resolves the map to a tenth of a percentage point.  The
    difference between seating without replacement and Eq. 4's binomial is of
    order 1/n and negligible here."""
    n = 1_200_000
    for i, shares in enumerate((SET_A, SET_C, [0, 0, 0, 1.0])):
        g = gatherings(n, shares, seed=i)
        assert np.allclose(g.size_shares(), np.trim_zeros(np.asarray(shares), "b"), atol=1e-12)
        for j, p in enumerate((0.2, 0.5, 0.7, 0.8, 0.95)):
            r = simulate("PM-107", g, initial=round(p * n), seed=10 * i + j, max_steps=1)
            sd = _spread(shares, p, 1, n)[0]
            assert 2e-4 < sd < 1.5e-3
            assert abs(r.scalars["support"] - float(analytic.majority_rule_map(p, shares))) < 4 * sd


def test_large_population_follows_printed_series() -> None:
    """Settings A and D from 70% support in a population of 1.2 million, against
    the iterated Eq. 4 and against the numbers printed in the paper.

    Chance deviations grow from cycle to cycle because the map is unstable; to
    first order their standard deviation is ``_spread`` (at most 0.0073 for A
    and 0.0020 for D).  The simulated support must stay within 4 of those
    standard deviations of the iterated map at every cycle, and within that
    plus 0.0052 (the paper's printing accuracy, see
    ``test_map_reproduces_printed_series``) of the printed value."""
    n = 1_200_000
    for name, seed in (("A", 2), ("D", 3)):
        shares, printed = PRINTED[name]
        steps = len(printed)
        g = gatherings(n, shares, seed=seed)
        r = simulate("PM-107", g, initial=round(0.70 * n), seed=seed, max_steps=steps)
        sim = r.series["in favour"][1:] / n
        assert sim.size == steps
        sd = _spread(shares, 0.70, steps, n)
        assert sd.max() < 0.008
        assert np.all(np.abs(sim - _iterate(shares, 0.70, steps)) < 4 * sd)
        assert np.all(np.abs(sim - printed) < 4 * sd + 0.0052)
        assert np.all(r.series["in favour"] + r.series["against"] == n)


def test_faith_point_separates_outcomes() -> None:
    """Table 1 and Eq. 7 as statements about outcomes.

    Groups of four (tipping point 0.7676) and a 30%/70% mix of pairs and
    triples (0.7143), 40,000 or 42,000 people, 30 runs from each side.  Starts
    0.03 below the tipping point must all end with everyone against, starts
    0.03 above with everyone in favour.  One cycle's standard deviation is
    below 0.005 at this size, so the start is more than 6 standard deviations
    from the tipping point and the drift carries it further away; an initial
    majority of 73% (68%) in favour therefore loses in every run."""
    cases = ((equal_groups(40_000, 4, seed=1), (1 + sqrt(13)) / 6),
             (gatherings(42_000, [0, 0.3, 0.7], seed=1), 1 / 1.4))
    for g, pf in cases:
        shares = list(g.size_shares())
        assert analytic.majority_rule_faith_point(shares) == pytest.approx(pf, abs=1e-9)
        n = g.n_nodes
        for p in (pf - 0.03, pf + 0.03):
            assert _spread(shares, p, 1, n)[0] < 0.005
        low = ensemble("PM-107", g, initial=round((pf - 0.03) * n), n=30, seed=4)
        high = ensemble("PM-107", g, initial=round((pf + 0.03) * n), n=30, seed=5)
        assert np.all(low.scalars["all_against"] == 1) and np.all(low.stop_reasons == "absorbed")
        assert np.all(high.scalars["all_in_favour"] == 1) and np.all(high.stop_reasons == "absorbed")
