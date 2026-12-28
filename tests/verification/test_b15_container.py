"""PM-398, the container model of human mobility.

Checked against L. Alessandretti, U. Aslak and S. Lehmann, 'The scales of
human mobility' (Nature 587 (2020) 402-407; arXiv:2109.07381v1): the
transition law of Methods is a probability distribution over destinations;
simulated moves follow it (level-distance by p, destination by a); for a
known hierarchy, counting recovers p and a (Supplementary Note 3 reports a
median relative error of 0.03 for p on 2,000-step traces) and the counted p
maximises the likelihood; each level has its own typical trip length.
"""

from __future__ import annotations

import itertools

import numpy as np

from unde import simulate
from unde.engines.e9_container import Hierarchy, estimate_a, estimate_p, log_likelihood
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-398")


def _trace(h: Hierarchy, n: int, seed: int) -> tuple[list[tuple[int, int]], list, list[int]]:
    rng = np.random.default_rng(seed)
    trace = [(int(rng.integers(h.side)), int(rng.integers(h.side)))]
    choices: list = []
    levels = []
    for _ in range(n):
        k, d = h.move(trace[-1], rng, choices)
        trace.append(k)
        levels.append(d)
    return trace, choices, levels


def test_transition_probabilities_sum_to_one() -> None:
    """P(j -> k) of Methods sums to one over k for every j, with P(j -> j) = 0."""
    h = Hierarchy(3, 2, 1.3, np.random.default_rng(1))
    locs = [(x, y) for x in range(h.side) for y in range(h.side)]
    for j in locs:
        total = sum(h.probability(j, k) for k in locs)
        assert abs(total - 1.0) < 1e-12 and h.probability(j, j) == 0.0


def test_moves_follow_the_two_stage_choice() -> None:
    """Simulated destinations from a fixed location have the frequencies P(j -> k)."""
    h = Hierarchy(3, 2, 0.8, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    j = (1, 2)
    n = 60_000
    counts: dict[tuple[int, int], int] = {}
    for _ in range(n):
        k, _d = h.move(j, rng)
        counts[k] = counts.get(k, 0) + 1
    for k, c in counts.items():
        pk = h.probability(j, k)
        assert abs(c / n - pk) < 4 * np.sqrt(pk * (1 - pk) / n) + 1e-4


def test_counting_estimates_recover_p_and_a() -> None:
    """Supplementary Note 3: from 2,000-step traces the recovered p has median relative error
    of a few per cent (source: 0.03 with H also estimated); errors shrink with the trace."""
    errs_short, errs_long = [], []
    for seed in range(10):
        h = Hierarchy(4, 2, 1.0, np.random.default_rng(10 + seed))
        trace, choices, _ = _trace(h, 2000, seed)
        est = estimate_p(h, trace)
        ok = ~np.isnan(est)
        errs_short.append(np.median(np.abs(h.p[ok] - est[ok]) / est[ok]))
        trace, choices, _ = _trace(h, 20000, seed)
        est = estimate_p(h, trace)
        ok = ~np.isnan(est)
        errs_long.append(np.median(np.abs(h.p[ok] - est[ok]) / est[ok]))
        a = estimate_a(h, choices)
        for lev in range(1, h.L - 1):   # the top level's children are only chosen at d*
            seen = ~np.isnan(a[lev]).any(axis=1)
            assert seen.any()
            assert np.abs(a[lev][seen] - h.a[lev][seen]).max() < 0.25
    assert np.median(errs_short) < 0.12
    assert np.median(errs_long) < np.median(errs_short) / 2


def test_estimated_p_maximises_the_likelihood() -> None:
    """Methods, Likelihood optimization: with H and a fixed, the fractions of transitions are
    the maximum likelihood p; the true p and perturbed versions score lower."""
    h = Hierarchy(4, 2, 1.0, np.random.default_rng(5))
    trace, _, _ = _trace(h, 3000, 6)
    est = estimate_p(h, trace)
    est = np.where(np.isnan(est), h.p, est)
    best = log_likelihood(h, trace, est)
    assert best >= log_likelihood(h, trace) - 1e-9
    rng = np.random.default_rng(7)
    for _ in range(5):
        q = est * np.exp(0.2 * rng.standard_normal(est.shape))
        q /= q.sum(axis=1, keepdims=True)
        assert log_likelihood(h, trace, q) < best


def test_each_level_has_its_own_trip_length() -> None:
    """Containers at each level have a typical size, so the median trip length grows with the
    level-distance travelled, by about the branching factor per level (Fig. 1)."""
    s = simulate(MODEL, None, {"displacements": 5000}, seed=4).scalars
    med = [s[f"median_displacement_level_{lev}"] for lev in range(1, 5)]
    assert all(b > a for a, b in itertools.pairwise(med))
    ratios = np.array(med[1:]) / np.array(med[:-1])
    assert np.all((ratios > 1.8) & (ratios < 5.0)), med
    assert abs(sum(s[f"share_of_moves_level_{lev}"] for lev in range(1, 5)) - 1) < 1e-12
