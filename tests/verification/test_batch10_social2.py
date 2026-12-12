"""Verification of PM-270 Cultural market model (popularity-market rule of engine E1).

Source: Krumme, Cebrian, Pickard, Pentland, 'Quantifying Social Influence in an
Online Cultural Market', PLoS ONE 7(5), e33785 (2012).  'Model Description:
Pólya Urn': a listen picks song i with probability V_i (D_i + α A_i) / Σ_j V_j
(D_j + α A_j) and downloads it with probability q_i; in the independent
condition the probability is V_i A_i / Σ_j V_j A_j.  'Inequality and
Unpredictability' defines the two measures.

The paper's own numbers (Table 1) need the appeals, qualities and
availabilities of the MusicLab data, which the paper does not print, so none of
them is asserted here.  The checks are: the exact distribution of the download
counts of a small market, computed here by enumeration with fractions; the
Dirichlet-multinomial law of a Pólya urn and the binomial law without social
signal; the two measures against hand calculations.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.stats import chisquare

import unde
from unde import analytic, ensemble, simulate
from unde.engines import engine_for
from unde.engines.e1_market import gini, market_shares, unpredictability
from unde.run.config import InitSpec, StopSpec
from unde.substrates.wellmixed import NoGraph

Counts = tuple[int, ...]


def _final_downloads(params: dict[str, Any], seed: int) -> NDArray[np.int64]:
    """Download counts of every world (rows) at the end of one run of the engine."""
    spec = unde.models.get("PM-270")
    engine = engine_for("E1", spec.rule)
    compiled = engine.compile(spec, NoGraph(), spec.resolve_params(params))
    state = engine.initialise(compiled, InitSpec(), seed)
    assert engine.advance(state, StopSpec()) == "absorbed"
    return np.asarray(state.data["downloads"], np.int64)


def _exact_social(appeal: list[Fraction], quality: list[Fraction], avail: list[Fraction],
                  alpha: Fraction, listens: int) -> dict[Counts, Fraction]:
    """Exact distribution of the download counts after ``listens`` listens with
    visible counts, written from the text of the source and of the spec: songs
    shown in descending order of downloads, ties keep their order, random
    order at the start.  States are (counts, order of songs on the screen)."""
    s = len(appeal)
    orders = list(itertools.permutations(range(s)))
    dist: dict[tuple[Counts, Counts], Fraction] = {((0,) * s, o): Fraction(1, len(orders)) for o in orders}
    for _ in range(listens):
        new: dict[tuple[Counts, Counts], Fraction] = defaultdict(Fraction)
        for (counts, order), p in dist.items():
            weight = [avail[order.index(i)] * (counts[i] + alpha * appeal[i]) for i in range(s)]
            total = sum(weight)
            for i in range(s):
                pick = p * weight[i] / total
                new[counts, order] += pick * (1 - quality[i])
                up = list(counts)
                up[i] += 1
                # the song moves up past every song with fewer downloads than it now has
                moved = list(order)
                place = moved.index(i)
                while place > 0 and up[moved[place - 1]] < up[i]:
                    moved[place - 1], moved[place] = moved[place], moved[place - 1]
                    place -= 1
                new[tuple(up), tuple(moved)] += pick * quality[i]
        dist = {k: v for k, v in new.items() if v}
    out: dict[Counts, Fraction] = defaultdict(Fraction)
    for (counts, _order), p in dist.items():
        out[counts] += p
    return dict(out)


def _exact_independent(appeal: list[Fraction], quality: list[Fraction], avail: list[Fraction],
                       listens: int) -> dict[Counts, Fraction]:
    """Exact distribution of the download counts without visible counts: every
    listen draws a fresh random order and picks song i with probability
    V(place of i) A_i / Σ; listens are independent of each other."""
    s = len(appeal)
    orders = list(itertools.permutations(range(s)))
    pick = [Fraction(0)] * s
    for order in orders:
        weight = [avail[order.index(i)] * appeal[i] for i in range(s)]
        for i in range(s):
            pick[i] += weight[i] / sum(weight) / len(orders)
    dist: dict[Counts, Fraction] = {(0,) * s: Fraction(1)}
    for _ in range(listens):
        new: dict[Counts, Fraction] = defaultdict(Fraction)
        for counts, p in dist.items():
            for i in range(s):
                new[counts] += p * pick[i] * (1 - quality[i])
                up = list(counts)
                up[i] += 1
                new[tuple(up)] += p * pick[i] * quality[i]
        dist = dict(new)
    return dist


def _compare(downloads: NDArray[np.int64], exact: dict[Counts, Fraction]) -> float:
    """p-value of a chi-square test of simulated worlds against an exact
    distribution; outcomes expected fewer than 5 times are pooled."""
    assert sum(exact.values()) == 1
    worlds = downloads.shape[0]
    seen: dict[Counts, int] = defaultdict(int)
    for row in downloads:
        seen[tuple(int(v) for v in row)] += 1
    assert set(seen) <= set(exact)  # nothing impossible happened
    observed, expected, rare_o, rare_e = [], [], 0.0, 0.0
    for counts, p in exact.items():
        e = float(p) * worlds
        if e < 5:
            rare_o += seen.get(counts, 0)
            rare_e += e
        else:
            observed.append(float(seen.get(counts, 0)))
            expected.append(e)
    if rare_e > 0:
        observed.append(rare_o)
        expected.append(rare_e)
    assert len(expected) > 10
    return float(chisquare(observed, expected).pvalue)


_APPEAL = [Fraction(1, 2), Fraction(3, 10), Fraction(1, 5)]
_QUALITY = [Fraction(3, 10), Fraction(9, 10), Fraction(3, 5)]
_AVAIL = [Fraction(3), Fraction(1), Fraction(1, 2)]


def _as_params(alpha: float, listens: int, worlds: int, condition: str) -> dict[str, Any]:
    return {"songs": 3, "appeal": [float(a) for a in _APPEAL], "quality": [float(q) for q in _QUALITY],
            "availability": [float(v) for v in _AVAIL], "alpha": alpha, "listens": listens,
            "worlds": worlds, "condition": condition}


def test_cultural_market_matches_exact_small_case() -> None:
    """Three songs with different appeal, quality and a strong position effect,
    α = 1.5, five listens: the engine's download counts over 60 000 worlds
    against the exact distribution (which includes the ranking of the songs)."""
    exact = _exact_social(_APPEAL, _QUALITY, _AVAIL, Fraction(3, 2), 5)
    downloads = _final_downloads(_as_params(1.5, 5, 60_000, "social"), seed=11)
    assert _compare(downloads, exact) > 0.001
    # the exact mean of each song's count, within five standard errors
    for i in range(3):
        mean = float(sum(p * c[i] for c, p in exact.items()))
        var = float(sum(p * c[i] ** 2 for c, p in exact.items())) - mean ** 2
        assert abs(downloads[:, i].mean() - mean) < 5 * math.sqrt(var / downloads.shape[0])
    # the position effect and the ranking are really in play: without them the law differs
    flat = _exact_social(_APPEAL, _QUALITY, [Fraction(1)] * 3, Fraction(3, 2), 5)
    assert _compare(downloads, flat) < 1e-6


def test_cultural_market_independent_condition_matches_exact_small_case() -> None:
    """The same three songs without visible counts, six listens."""
    exact = _exact_independent(_APPEAL, _QUALITY, _AVAIL, 6)
    downloads = _final_downloads(_as_params(1.5, 6, 60_000, "independent"), seed=12)
    assert _compare(downloads, exact) > 0.001
    # α has no effect in the independent condition
    other = _final_downloads(_as_params(40.0, 6, 60_000, "independent"), seed=13)
    assert _compare(other, exact) > 0.001


def test_cultural_market_is_a_polya_urn_when_every_listen_downloads() -> None:
    """Quality 1 and equal availability: the counts are Dirichlet-multinomial
    with parameters α A_i ('Model Description: Pólya Urn').  Mean n A_i and
    variance n A_i (1 - A_i)(n + α)/(1 + α), over 40 000 worlds."""
    appeal = np.array([0.4, 0.3, 0.2, 0.1])
    n, alpha, worlds = 60, 5.0, 40_000
    downloads = _final_downloads({"songs": 4, "appeal": list(appeal), "quality": [1.0], "alpha": alpha,
                                  "listens": n, "worlds": worlds}, seed=21)
    assert np.all(downloads.sum(axis=1) == n)
    mean, var = analytic.market_download_moments_polya(n, appeal, alpha)
    assert mean == pytest.approx(n * appeal) and var[0] == pytest.approx(60 * 0.4 * 0.6 * 65 / 6)
    assert np.all(np.abs(downloads.mean(axis=0) - mean) < 5 * np.sqrt(var / worlds))
    # the sample variance of a count has relative standard error of about sqrt(2/worlds)
    # times a kurtosis factor; 5% is more than five such errors here
    assert downloads.var(axis=0, ddof=1) == pytest.approx(var, rel=0.05)
    # a plain multinomial (no reinforcement) would have a variance (n + α)/(1 + α) = 10.8 times smaller
    assert np.all(downloads.var(axis=0) > 8 * n * appeal * (1 - appeal))
    # exact probability that one song takes every download: Π_k (α A_i + k)/(α + k)
    all_first = math.prod((alpha * 0.4 + k) / (alpha + k) for k in range(n))
    share = float(np.mean(downloads[:, 0] == n))
    assert abs(share - all_first) < 5 * math.sqrt(all_first * (1 - all_first) / worlds)


def test_cultural_market_independent_downloads_are_binomial() -> None:
    """Without visible counts and with equal availability each song's count is
    binomial with n listens and success probability A_i q_i."""
    appeal = np.array([0.5, 0.25, 0.125, 0.125])
    quality = np.array([0.2, 0.9, 0.5, 1.0])
    n, worlds = 80, 40_000
    downloads = _final_downloads({"songs": 4, "appeal": list(appeal), "quality": list(quality),
                                  "listens": n, "worlds": worlds, "condition": "independent"}, seed=31)
    mean, var = analytic.market_download_moments_independent(n, appeal, quality)
    assert mean == pytest.approx(n * appeal * quality)
    assert np.all(np.abs(downloads.mean(axis=0) - mean) < 5 * np.sqrt(var / worlds))
    assert downloads.var(axis=0, ddof=1) == pytest.approx(var, rel=0.05)


def test_cultural_market_measures_match_hand_calculation() -> None:
    """The Gini coefficient and the unpredictability as printed in the source."""
    # counts 1, 2, 5: Σ_i Σ_j |D_i - D_j| = 2 (1 + 4 + 3) = 16; 2 S Σ D = 2 * 3 * 8 = 48
    assert gini([1, 2, 5]) == pytest.approx(16 / 48)
    assert gini([4, 4, 4, 4]) == 0.0 and gini([0, 0, 0]) == 0.0
    assert gini([0, 0, 0, 7]) == pytest.approx(3 / 4)  # one song has everything: (S - 1)/S
    # three worlds, two songs; shares of song 1: 0.5, 0.25, 1.0
    shares = market_shares([[2, 2], [1, 3], [5, 0]])
    assert shares == pytest.approx(np.array([[0.5, 0.5], [0.25, 0.75], [1.0, 0.0]]))
    # pairs of worlds: |0.5 - 0.25| + |0.5 - 1| + |0.25 - 1| = 1.5, over 3 pairs: 0.5 for either song
    assert unpredictability(shares) == pytest.approx(0.5)
    assert unpredictability(shares[:1]) == 0.0
    # the sampling probability of the source and the weight of the social signal
    p = analytic.market_sampling_probabilities([0.5, 0.3, 0.2], [4, 0, 1], 10.0, [1.0, 2.0, 0.5])
    assert p == pytest.approx(np.array([9.0, 6.0, 1.5]) / 16.5)
    assert analytic.market_social_weight(1000, 200.0) == pytest.approx(5 / 6)
    # through the engine: the recorded measures are those of the final counts
    r = simulate("PM-270", params={"songs": 6, "worlds": 3, "listens": 200, "alpha": 4.0}, seed=5)
    assert r.stop_reason == "absorbed" and r.t[-1] == 200 and r.scalars["listens_per_world"] == 200
    assert r.series["downloads per listen so far"][-1] == pytest.approx(r.scalars["downloads_per_listen"])
    assert r.scalars["downloads_per_world"] == pytest.approx(r.node["mean_downloads"].sum())
    assert r.node["mean_market_share"].sum() == pytest.approx(1.0)
    assert r.series["unpredictability"][-1] == pytest.approx(r.scalars["unpredictability"])


def test_cultural_market_social_signal_raises_inequality_and_unpredictability() -> None:
    """The direction of the source's Table 1 (not its numbers, which need the
    experiment's data): with visible counts both inequality and
    unpredictability are higher than without, here at the defaults (48 equal
    songs, 8 worlds, 2500 listens, α = 200) over 40 runs each.  Without the
    signal the songs differ only by sampling noise."""
    social = ensemble("PM-270", n=40, seed=7)
    alone = ensemble("PM-270", n=40, seed=8, params={"condition": "independent"})
    for name in ("inequality", "unpredictability"):
        a, b = social.scalars[name], alone.scalars[name]
        gap = float(a.mean() - b.mean())
        err = math.sqrt(float(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
        assert gap > 10 * err, (name, float(a.mean()), float(b.mean()), err)
    # equal quality 0.4: 1000 downloads per world on average in either condition (binomial)
    for e in (social, alone):
        x = e.scalars["downloads_per_world"]  # a mean over 8 worlds of Binomial(2500, 0.4)
        assert abs(float(x.mean()) - 1000.0) < 5 * math.sqrt(2500 * 0.4 * 0.6 / (8 * x.size))
    # the share of the sampling weight that comes from the counts at the end: 1000/(1000 + 200)
    assert analytic.market_social_weight(1000, 200.0) == pytest.approx(0.8333, abs=1e-4)
