"""Verification of Gai–Kapadia default contagion (PM-090) on engine E2.

Source: Gai & Kapadia, 'Contagion in financial networks', Proc. R. Soc. A 466,
2401 (2010), read as Bank of England Working Paper No. 383.  Equation, section
and chart numbers are the working paper's.  Chart values were read off the
charts by eye, to about 0.015.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import poisson

from unde import analytic, ensemble, simulate
from unde.substrates.generators import directed_random
from unde.substrates.static import StaticGraph

N_BANKS = 1000
GRAPHS = 40
SHOCKS = 25

# Tolerance on a frequency of contagion: 0.015 for reading the chart, plus three
# standard errors of the difference of two frequencies of 1,000 draws each
# (the paper's and ours), at most 3 * sqrt(2 * 0.25 / 1000) = 0.067.
FREQ_TOL = 0.08
# Tolerance on the extent of contagion: 0.01 for reading the chart; the sampling
# error of a mean over several hundred outbreaks is below 0.005 for z >= 2.
EXTENT_TOL = 0.02


def _graph(n: int, links: list[tuple[int, int]]) -> StaticGraph:
    src = np.array([u for u, _ in links], dtype=np.int64)
    dst = np.array([v for _, v in links], dtype=np.int64)
    return StaticGraph.from_edges(n, src, dst, directed=True)


def test_defaults_on_hand_worked_networks() -> None:
    """Small networks worked by hand from Eq. 1 with q = 1 and no recovery: a
    bank defaults when (share of its debtors in default) * A exceeds K."""
    # Banks 0..4 owe bank 5, bank 5 owes bank 6.  K = 0.04, A = 0.2 (Sec. 3.1).
    # Bank 0 defaults: bank 5 loses 0.2 / 5 = 0.04, exactly its buffer.
    g = _graph(7, [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 6)])
    r = simulate("PM-090", g, loss_equal_to_buffer="default", initial=[0])
    assert np.array_equal(r.node["first_activation_time"], [0, np.nan, np.nan, np.nan, np.nan, 1, 2],
                          equal_nan=True)
    assert r.scalars["cascade_size"] == 3
    r = simulate("PM-090", g, loss_equal_to_buffer="survive", initial=[0])
    assert r.scalars["cascade_size"] == 1
    # the default is the Eq. 3 reading
    assert simulate("PM-090", g, initial=[0]).scalars["cascade_size"] == 1
    # two of five debtors: loss 0.08 > 0.04 under either reading; bank 6 loses everything
    for tie in ("default", "survive"):
        r = simulate("PM-090", g, loss_equal_to_buffer=tie, initial=[0, 1])
        assert r.scalars["cascade_size"] == 4
        # a buffer just above the loss from one debtor holds, one just below does not
        assert simulate("PM-090", g, loss_equal_to_buffer=tie, capital_buffer=0.0401,
                        initial=[0]).scalars["cascade_size"] == 1
        assert simulate("PM-090", g, loss_equal_to_buffer=tie, capital_buffer=0.0399,
                        initial=[0]).scalars["cascade_size"] == 3
        # a buffer as large as all interbank assets can only be met with equality
        r = simulate("PM-090", g, loss_equal_to_buffer=tie, capital_buffer=0.2, initial=[0, 1, 2, 3, 4])
        assert r.scalars["cascade_size"] == (7 if tie == "default" else 5)

    # Equality that is not exact in floating point: K / A = 0.06 / 0.2 and 3 of 10 debtors.
    star = _graph(11, [(i, 10) for i in range(10)])
    for tie, size in (("default", 4), ("survive", 3)):
        r = simulate("PM-090", star, loss_equal_to_buffer=tie, capital_buffer=0.06, initial=[0, 1, 2])
        assert r.scalars["cascade_size"] == size
        r = simulate("PM-090", star, loss_equal_to_buffer=tie, capital_buffer=0.06, initial=[0, 1, 2, 3])
        assert r.scalars["cascade_size"] == 5

    # Banks differ: bank 2 (K = 0.05, A = 0.2, debtors 0 and 1) fails when one debtor
    # does (loss 0.1); bank 3 (K = 0.15, A = 0.2, debtors 0 and 2) needs both (0.1, then 0.2).
    g = _graph(4, [(0, 2), (1, 2), (0, 3), (2, 3)])
    r = simulate("PM-090", g, capital_buffer=[0.04, 0.04, 0.05, 0.15], initial=[0])
    assert np.array_equal(r.node["first_activation_time"], [0, np.nan, 1, 2], equal_nan=True)
    r = simulate("PM-090", g, capital_buffer=[0.04, 0.04, 0.12, 0.15], initial=[0])
    assert r.scalars["cascade_size"] == 1


def _balance_sheet_reference(n: int, debtors: list[list[int]], buffer: list[Fraction],
                             interbank: list[Fraction], shocked: list[int],
                             equality_defaults: bool) -> np.ndarray:
    """Rounds of default from the balance sheets themselves, in exact rational
    arithmetic.  Every bank holds interbank assets A_i in equal claims on its
    debtors, outside assets and deposits such that assets minus liabilities are
    K_i; a claim on a defaulted bank is worth nothing (Eq. 1 with q = 1)."""
    outside = [Fraction(4) * interbank[i] for i in range(n)]
    liabilities = [interbank[i] + outside[i] - buffer[i] for i in range(n)]
    when = np.full(n, np.nan)
    when[shocked] = 0
    failed = set(shocked)
    step = 0
    while True:
        step += 1
        new = []
        for i in range(n):
            if i in failed or not debtors[i]:
                continue
            claim = interbank[i] / len(debtors[i])
            assets = outside[i] + sum((claim for j in debtors[i] if j not in failed), Fraction(0))
            net = assets - liabilities[i]
            if net < 0 or (equality_defaults and net == 0):
                new.append(i)
        if not new:
            return when
        failed.update(new)
        when[new] = step


@pytest.mark.parametrize("tie", ["survive", "default"])
def test_matches_balance_sheet_reference(tie: str) -> None:
    """The round in which every bank defaults equals that of an independent
    exact computation from the balance sheets, on directed random graphs, with
    equal banks (where losses equal to the buffer are common) and with banks
    that differ in buffer and interbank assets, for both readings of equality."""
    n = 300
    ties_seen = 0
    for seed in range(12):
        g = directed_random(n, 2.0 + 0.5 * (seed % 5), seed=40 + seed)
        debtors: list[list[int]] = [[] for _ in range(n)]
        rows = np.repeat(np.arange(n), np.diff(g.indptr))
        for u, v in zip(rows.tolist(), g.indices.tolist(), strict=True):
            debtors[v].append(u)
        rng = np.random.default_rng(seed)
        if seed % 2 == 0:
            buffer = [Fraction(4, 100)] * n
            interbank = [Fraction(1, 5)] * n
        else:
            buffer = [Fraction(int(k), 100) for k in rng.integers(1, 9, n)]
            interbank = [Fraction(int(a), 20) for a in rng.integers(2, 7, n)]
        shocked = sorted(rng.choice(n, size=1 + seed % 3, replace=False).tolist())
        ref = _balance_sheet_reference(n, debtors, buffer, interbank, shocked, tie == "default")
        other = _balance_sheet_reference(n, debtors, buffer, interbank, shocked, tie != "default")
        ties_seen += int(not np.array_equal(ref, other, equal_nan=True))
        r = simulate("PM-090", g, capital_buffer=[float(k) for k in buffer],
                     interbank_assets=[float(a) for a in interbank], loss_equal_to_buffer=tie,
                     initial=shocked)
        assert np.array_equal(r.node["first_activation_time"], ref, equal_nan=True)
    assert ties_seen >= 3  # the two readings differ on these networks, so the case is exercised


def _contagion(z: float, **params: object) -> tuple[float, float]:
    """Frequency of outbreaks in which more than 5% of banks default after the
    default of one bank chosen at random, and the mean share of banks in default
    in those outbreaks (Sec. 3.1), over GRAPHS networks of N_BANKS banks with
    SHOCKS shocks each."""
    sizes = []
    for i in range(GRAPHS):
        g = directed_random(N_BANKS, z, seed=7000 + 100 * round(z * 10) + i)
        e = ensemble("PM-090", g, n=SHOCKS, seed=i, **params)
        sizes.append(np.asarray(e.scalars["cascade_size"]))
    s = np.concatenate(sizes)
    big = s > 0.05 * N_BANKS
    return float(big.mean()), float(s[big].mean() / N_BANKS) if big.any() else float("nan")


# average degree: (frequency of contagion, extent of contagion) read off Chart 3
CHART_3 = {1.0: (0.08, None), 2.0: (0.675, 0.80), 3.0: (0.79, 0.945), 4.0: (0.775, 0.985),
           5.0: (0.655, 0.995), 6.0: (0.37, 1.0), 7.0: (0.09, None), 8.0: (0.01, None)}


def test_benchmark_chart_3() -> None:
    """Chart 3 (1,000 banks, 20% interbank assets, 4% buffer).  In this set-up a
    bank with five debtors loses exactly its buffer when one defaults, and the
    paper's equations disagree on what then happens.  What is checked:

    * the extent of contagion, which does not depend on that choice, agrees with
      the chart under both readings;
    * the paper's frequency of contagion lies between the frequencies of the two
      readings at every average degree (it is not reproduced by either: see
      docs/REGISTRY_ISSUES.md, 9.3);
    * 'when z > 8, contagion never occurs more than five times in 1,000 draws'
      (Sec. 3.2) holds under the default reading."""
    for z, (freq, extent) in CHART_3.items():
        low, low_extent = _contagion(z, loss_equal_to_buffer="survive")
        high, high_extent = _contagion(z, loss_equal_to_buffer="default")
        assert low - FREQ_TOL <= freq <= high + FREQ_TOL, (z, low, high)
        if extent is not None:
            assert low_extent == pytest.approx(extent, abs=EXTENT_TOL), z
            assert high_extent == pytest.approx(extent, abs=EXTENT_TOL), z
    for z in (9.0, 10.0):
        freq, _ = _contagion(z, loss_equal_to_buffer="survive")
        assert freq * GRAPHS * SHOCKS <= 5


# average degree: frequency of contagion read off Chart 5
CHART_5_BUFFER_3 = {3.0: 0.92, 5.0: 0.955, 7.0: 0.855, 8.0: 0.64, 9.0: 0.34, 10.0: 0.115, 11.0: 0.02}
CHART_5_BUFFER_5 = {2.0: 0.46, 3.0: 0.46, 4.0: 0.26, 5.0: 0.06}


def test_capital_buffers_chart_5() -> None:
    """Chart 5 (frequency of contagion for other capital buffers).  With a 3%
    buffer no bank can lose exactly its buffer (0.2 / j = 0.03 has no whole
    solution), the two readings coincide, and the paper's curve is reproduced.
    With a 5% buffer every bank with four debtors is on the edge, and the
    paper's curve lies between the two readings."""
    for z, freq in CHART_5_BUFFER_3.items():
        ours, _ = _contagion(z, capital_buffer=0.03)
        assert ours == pytest.approx(freq, abs=FREQ_TOL), z
    for tie in ("survive", "default"):
        assert _contagion(8.0, capital_buffer=0.03, loss_equal_to_buffer=tie)[0] == _contagion(
            8.0, capital_buffer=0.03)[0]
    for z, freq in CHART_5_BUFFER_5.items():
        low, _ = _contagion(z, capital_buffer=0.05, loss_equal_to_buffer="survive")
        high, _ = _contagion(z, capital_buffer=0.05, loss_equal_to_buffer="default")
        assert low - FREQ_TOL <= freq <= high + FREQ_TOL, (z, low, high)


def test_contagion_window_condition() -> None:
    """Eq. 18: contagion can spread through the system when
    sum_{j,k} j k v_j p_jk > z.  The closed evaluation for Poisson degrees is
    compared with the double sum itself, and the window it gives with runs on
    10,000 banks: outbreaks inside the window, none outside either end."""
    for ratio, ties in ((0.2, False), (0.2, True), (0.25, False), (0.15, False), (0.5, True), (1.0, False)):
        big_j = analytic.gai_kapadia_most_debtors(ratio, ties)
        # by definition: the largest j with 1 / j > ratio (>= if equality defaults)
        by_hand = max((j for j in range(1, 50)
                       if (Fraction(1, j) >= Fraction(ratio).limit_denominator(100) if ties
                           else Fraction(1, j) > Fraction(ratio).limit_denominator(100))), default=0)
        assert big_j == by_hand
        for z in (0.5, 1.5, 3.0, 6.0, 9.0):
            j = np.arange(0, 120)
            p = poisson.pmf(j, z)
            v = (j <= big_j) & (j >= 1)
            double_sum = float(np.sum(np.outer(j * v * p, j * p)))
            assert analytic.gai_kapadia_condition_poisson(z, ratio, ties) == pytest.approx(double_sum / z, rel=1e-9)
    assert analytic.gai_kapadia_most_debtors(0.2, False) == 4
    assert analytic.gai_kapadia_most_debtors(0.2, True) == 5
    assert analytic.gai_kapadia_window_poisson(1.0, False) is None

    window = analytic.gai_kapadia_window_poisson(0.2, False)
    assert window is not None
    lower, upper = window
    assert lower == pytest.approx(1.02, abs=0.01) and upper == pytest.approx(5.765, abs=0.01)
    for end in (lower, upper):  # the ends are where the condition holds with equality
        assert analytic.gai_kapadia_condition_poisson(end, 0.2, False) == pytest.approx(1.0, abs=1e-3)

    def frequency(z: float) -> float:
        big = 0
        for i in range(8):
            g = directed_random(10_000, z, seed=i)
            e = ensemble("PM-090", g, n=25, seed=i)
            big += int((np.asarray(e.scalars["cascade_size"]) > 500).sum())
        return big / 200

    assert frequency(0.7) == 0.0
    assert frequency(3.0) > 0.5
    assert frequency(8.0) == 0.0
