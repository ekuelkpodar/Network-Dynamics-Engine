"""Verification of PM-223, the zero-intelligence order book, against Farmer,
Patelli, Zovko, 'The Predictive Power of Zero Intelligence in Financial
Markets' (arXiv cond-mat/0309233v2).

The value of the source's Eq. (1) for the mean spread is not asserted: the
simulated rule gives 59 to 76 per cent of it (REGISTRY_ISSUES 17.C.2).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve

from unde import analytic, ensemble, simulate
from unde.engines import e9_orderbook as ob
from unde.engines.rng import seed_state

State = tuple[tuple[int, ...], int, int]


def _next_states(state: State, market: float, per_level: float, cancel: float,
                 cap: int) -> list[tuple[State, float]]:
    """Every change of a book on a fixed row of levels, with its rate, written
    out from the rule: ``state`` is (orders on each level, level of the best
    bid or -1, level of the best ask or the number of levels)."""
    depth, bid, ask = state
    n = len(depth)
    out: list[tuple[State, float]] = []

    def best_bid(d: list[int], start: int) -> int:
        while start >= 0 and d[start] == 0:
            start -= 1
        return start

    def best_ask(d: list[int], start: int) -> int:
        while start < n and d[start] == 0:
            start += 1
        return start

    if ask < n:  # a market buy order takes a sell order at the best ask
        d = list(depth)
        d[ask] -= 1
        out.append(((tuple(d), bid, best_ask(d, ask)), 0.5 * market))
    if bid >= 0:  # a market sell order takes a buy order at the best bid
        d = list(depth)
        d[bid] -= 1
        out.append(((tuple(d), best_bid(d, bid), ask), 0.5 * market))
    for j in range(n):
        if j < ask and depth[j] < cap:  # a limit buy order below the best ask
            d = list(depth)
            d[j] += 1
            out.append(((tuple(d), max(bid, j), ask), per_level))
        if j > bid and depth[j] < cap:  # a limit sell order above the best bid
            d = list(depth)
            d[j] += 1
            out.append(((tuple(d), bid, min(ask, j)), per_level))
        if depth[j]:  # one of the orders on the level is cancelled
            d = list(depth)
            d[j] -= 1
            new_bid = best_bid(d, bid) if j == bid else bid
            new_ask = best_ask(d, ask) if j == ask else ask
            out.append(((tuple(d), new_bid, new_ask), cancel * depth[j]))
    return out


def _stationary(n: int, market: float, per_level: float, cancel: float,
                cap: int) -> dict[State, float]:
    """Stationary distribution of the book on ``n`` fixed levels (levels hold
    at most ``cap`` orders, a bound that is reached with negligible probability)."""
    start: State = ((0,) * n, -1, n)
    index = {start: 0}
    todo = [start]
    rows, cols, vals = [], [], []
    while todo:
        state = todo.pop()
        i = index[state]
        for target, rate in _next_states(state, market, per_level, cancel, cap):
            if target not in index:
                index[target] = len(index)
                todo.append(target)
            rows += [index[target], i]
            cols += [i, i]
            vals += [rate, -rate]
    size = len(index)
    generator = sparse.csr_matrix((vals, (rows, cols)), shape=(size, size)).tolil()
    generator[0, :] = 1.0  # replace one balance equation by the normalisation
    rhs = np.zeros(size)
    rhs[0] = 1.0
    pi = spsolve(generator.tocsc(), rhs)
    assert pi.min() > -1e-12 and pi.sum() == pytest.approx(1.0, abs=1e-9)
    return {state: float(pi[i]) for state, i in index.items()}


def test_small_book_matches_the_exact_markov_chain() -> None:
    """On four fixed price levels the book is a finite Markov chain.  Its
    stationary distribution, solved from the balance equations written out
    from the rule, against the engine's kernel with the moving window switched
    off: the time average of the spread (40 batches), the mean number of
    orders and the joint distribution of best bid and best ask at 20 000
    well separated moments (chi-square)."""
    n, market, per_level, cancel = 4, 1.0, 0.3, 1.0
    exact = _stationary(n, market, per_level, cancel, cap=6)
    assert max(p for (d, _, _), p in exact.items() if max(d) == 6) < 1e-6, "the cap is not felt"
    spread = sum(p * (a - b) for (_, b, a), p in exact.items())
    orders = sum(p * sum(d) for (d, _, _), p in exact.items())
    best: dict[tuple[int, int], float] = {}
    for (_, b, a), p in exact.items():
        best[(b, a)] = best.get((b, a), 0.0) + p

    depth = np.zeros(n, np.int64)
    tree = np.zeros(n + 1, np.int64)
    c = np.zeros(12, np.int64)
    c[0], c[1] = -1, n
    f = np.zeros(6, np.float64)
    rng = seed_state(np.uint64(2024))
    gap, samples, per_batch = 6.0, 20_000, 500
    seen: dict[tuple[int, int], int] = {}
    counts, batch_means, last = [], [], 0.0
    for k in range(1, samples + 1):
        assert ob.book_events(10**9, k * gap, market, per_level, cancel, -1, depth, tree, 4, c, f, rng)
        key = (int(c[0]), int(c[1]))
        seen[key] = seen.get(key, 0) + 1
        counts.append(int(c[2]))
        assert c[2] == depth.sum()
        if k % per_batch == 0:
            batch_means.append((f[1] - last) / (per_batch * gap))
            last = f[1]
    assert f[0] == samples * gap and c[9] == 0  # the window never moved

    means = np.asarray(batch_means)
    z = (means.mean() - spread) / (means.std(ddof=1) / math.sqrt(means.size))
    assert abs(z) < 4.0, (means.mean(), spread, z)
    assert means.mean() == pytest.approx(spread, rel=0.01)
    z = (np.mean(counts) - orders) / (np.std(counts, ddof=1) / math.sqrt(samples))
    assert abs(z) < 4.0, (np.mean(counts), orders, z)
    assert set(seen) <= set(best)
    observed = [float(seen.get(key, 0)) for key in best]
    expected = [p * samples for p in best.values()]
    assert min(expected) > 5.0
    assert stats.chisquare(observed, expected).pvalue > 0.001


def test_levels_far_from_the_best_prices_hold_poisson_numbers_of_orders() -> None:
    """A level that market orders never reach gains orders at the rate
    α dp / σ and loses each at the rate δ, so it holds a Poisson number with
    mean α dp / (σ δ) (exact; the stationary law of a queue with unlimited
    servers).  Checked on the books at the end of five runs, on levels more
    than ten price scales from the mid price: mean, and a chi-square test of
    the whole distribution.  Buy orders lie below the best bid, sell orders
    above the best ask."""
    params = {"market_rate": 4.0, "limit_density": 3.0, "cancel_rate": 0.5, "order_size": 2.0,
              "tick": 0.05, "levels": 4000}
    far = analytic.order_book_far_depth(3.0, 0.5, 2.0, 0.05)
    assert far["mean_orders"] == pytest.approx(0.15) and far["mean_shares"] == pytest.approx(0.3)
    scale = analytic.order_book_scales(4.0, 3.0, 0.5, 2.0, 0.05)["price"]
    counts: list[int] = []
    for k in range(5):
        r = simulate("PM-223", params=params, max_time=100.0, seed=31, realisation=k)
        assert r.stop_reason == "time-limit"
        price, shares = r.events["book_price"], r.events["book_shares"]
        assert np.all(shares[price < -r.scalars["spread"]] <= 0.0)
        assert np.all(shares[price > r.scalars["spread"]] >= 0.0)
        assert abs(shares).sum() == pytest.approx(2.0 * r.scalars["orders_in_window"])
        orders = np.abs(shares[np.abs(price) > 10.0 * scale]) / 2.0
        assert np.array_equal(orders, np.round(orders))
        counts += [int(v) for v in orders]
    total = len(counts)
    assert total > 15_000
    mean = far["mean_orders"]
    z = (np.mean(counts) - mean) / math.sqrt(mean / total)
    assert abs(z) < 4.0, (np.mean(counts), mean)
    observed = [float(sum(1 for v in counts if v == k)) for k in range(3)]
    observed.append(float(total) - sum(observed))
    expected = [total * stats.poisson.pmf(k, mean) for k in range(3)]
    expected.append(total - sum(expected))
    assert stats.chisquare(observed, expected).pvalue > 0.001


def test_only_the_two_ratios_of_the_source_matter() -> None:
    """Supplementary Material of the source: 'Any variations of the parameters
    μ, α, and δ that keep these two non-dimensional parameters [ε = σδ/μ and
    dp/p_c = α dp/μ] constant gives exactly the same market properties.'  Two
    parameter sets with the same ratios and all rates twice as large: with the
    same seed the same events happen in half the time, and the spread is the
    same number of price scales p_c = μ/α."""
    one = {"market_rate": 1.0, "limit_density": 1.0, "cancel_rate": 0.05, "order_size": 1.0,
           "tick": 0.01, "levels": 4000}
    two = {"market_rate": 6.0, "limit_density": 2.0, "cancel_rate": 0.1, "order_size": 3.0,
           "tick": 0.03, "levels": 4000}
    for name in ("granularity", "tick_scaled"):
        assert (analytic.order_book_scales(*[one[k] for k in list(one)[:5]])[name]
                == pytest.approx(analytic.order_book_scales(*[two[k] for k in list(two)[:5]])[name]))
    a = simulate("PM-223", params=one, max_time=3000.0, seed=8)
    b = simulate("PM-223", params=two, max_time=1500.0, seed=8)
    assert a.scalars["events"] > 200_000
    for name in ("events", "market_orders", "limit_orders", "cancellations", "mid_price_changes",
                 "orders_in_window", "window_moves"):
        assert a.scalars[name] == b.scalars[name], name
    assert np.allclose(b.t, a.t / 2.0, rtol=1e-12)
    assert b.scalars["mean_spread_late_scaled"] == pytest.approx(a.scalars["mean_spread_late_scaled"],
                                                                 rel=1e-9)
    assert b.scalars["mean_spread_late"] == pytest.approx(3.0 * a.scalars["mean_spread_late"], rel=1e-9)
    assert np.allclose(b.series["mid price"], 3.0 * a.series["mid price"], rtol=1e-9, atol=1e-12)
    # every order is accounted for (while the window has not moved)
    if a.scalars["window_moves"] == 0:
        filled = a.scalars["market_orders"] - a.scalars["market_orders_unfilled"]
        assert (a.scalars["orders_in_window"] == a.series["orders in the price window"][0]
                + a.scalars["limit_orders"] - a.scalars["cancellations"] - filled)


def test_spread_grows_with_granularity_and_price_changes_are_anticorrelated() -> None:
    """Two statements of the source about the model, on ensembles of 8 runs at
    ε = 0.01, 0.05 and 0.25 (dp/p_c = 0.01): the mean spread in units of
    p_c = μ/α is an increasing function of ε = σδ/μ (below Eq. (1)), and
    successive changes of the mid price are anti-correlated (Supplementary
    Material).  The value of Eq. (1) itself is not asserted."""
    spreads, errors = [], []
    for eps in (0.01, 0.05, 0.25):
        e = ensemble("PM-223", n=8, seed=17, max_time=400.0 / eps, cancel_rate=eps)
        assert set(e.stop_reasons) == {"time-limit"}
        s = e.scalars["mean_spread_late_scaled"]
        spreads.append(float(s.mean()))
        errors.append(float(s.std(ddof=1) / math.sqrt(s.size)))
        rho = e.scalars["mid_price_change_autocorrelation"]
        assert rho.max() < 0.0
        assert rho.mean() + 4.0 * rho.std(ddof=1) / math.sqrt(rho.size) < 0.0
    for i in (0, 1):
        assert spreads[i + 1] - spreads[i] > 4.0 * math.hypot(errors[i], errors[i + 1])


def test_mean_spread_does_not_depend_on_the_price_window() -> None:
    """The window that stands in for the endless price axis is a device of the
    simulation.  With the default parameters the mean spread from 2000 levels
    (20 price scales) and from 8000 (80 price scales) agree within the spread
    of 12 runs each."""
    out = []
    for levels in (2000, 8000):
        e = ensemble("PM-223", n=12, seed=23, max_time=20_000.0, levels=levels)
        s = e.scalars["mean_spread_late"]
        out.append((float(s.mean()), float(s.std(ddof=1) / math.sqrt(s.size))))
        assert e.scalars["market_orders_unfilled"].max() == 0
    (m1, e1), (m2, e2) = out
    assert abs(m1 - m2) < 4.0 * math.hypot(e1, e2), out
    assert m1 == pytest.approx(m2, rel=0.03)
