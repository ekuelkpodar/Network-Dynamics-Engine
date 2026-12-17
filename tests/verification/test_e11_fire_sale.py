"""Verification of PM-135 Fire-sale clearing (engine E11).

Source: Cifuentes, Ferrucci & Shin, "Liquidity risk and contagion", Bank of
England Working Paper 264 (2005), Sec. 2.

Edge u -> v of weight w: u owes v the amount w.  A creditor outside the
banking system (depositors) is a node that owes nothing and holds nothing.
The model is deterministic; the price iteration stops at a relative step of
1e-12, so fixed points are compared to 1e-8.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from unde import analytic, simulate
from unde.run.results import RunResult
from unde.substrates.static import StaticGraph

TOL = 1e-8


def _graph(liabilities: np.ndarray) -> StaticGraph:
    src, dst = np.nonzero(liabilities)
    return StaticGraph.from_edges(liabilities.shape[0], src, dst, liabilities[src, dst], directed=True)


def _run(lia: np.ndarray, e: np.ndarray, c: np.ndarray, alpha: float, r: float = 0.07,
         p0: float = 1.0) -> RunResult:
    return simulate("PM-135", _graph(lia), illiquid_assets=e, liquid_assets=c, price_impact=alpha,
                    capital_ratio=r, initial_price=p0)


def _with_depositors(deposits: np.ndarray) -> np.ndarray:
    """Banks 0..n-1 that owe ``deposits`` to node n and nothing to each other."""
    n = len(deposits)
    lia = np.zeros((n + 1, n + 1))
    lia[:n, n] = deposits
    return lia


def test_hand_worked_first_sale() -> None:
    """One bank with 50 units of the asset, no cash, deposits of 47, r* = 7%.
    At price 1 its equity is 3, 6% of assets.  Selling s units leaves 50 - s
    of weighted assets: 3 >= 0.07 (50 - s) needs s = 50 - 3/0.07 = 7.142857...,
    the paper's formula (47 - 0.93 * 50) / 0.07.  With alpha = 0.01 the next
    price is exp(-0.0714285...) = 0.931063...; at that price the bank's assets
    (46.55) are below its deposits, so it is in default and all 50 units are
    sold: price exp(-0.5), where it stays."""
    r = _run(_with_depositors(np.array([47.0])), np.array([50.0, 0.0]), np.zeros(2), 0.01)
    first = 50.0 - 3.0 / 0.07
    np.testing.assert_allclose(first, (47.0 - 0.93 * 50.0) / 0.07, rtol=1e-12)
    np.testing.assert_allclose(r.series["units sold"][:3], [first, 50.0, 50.0], rtol=1e-12)
    np.testing.assert_allclose(r.series["price"][:3], [1.0, math.exp(-0.01 * first), math.exp(-0.5)],
                               rtol=1e-12)
    np.testing.assert_allclose(r.series["selling"][:2], [1, 0])
    np.testing.assert_allclose(r.series["in default"][:3], [0, 1, 1])
    assert r.stop_reason == "absorbed" and r.scalars["n_rounds"] == 3
    np.testing.assert_allclose(r.node["payment"][0], 50.0 * math.exp(-0.5), rtol=1e-12)
    np.testing.assert_allclose(r.scalars["shortfall"], 47.0 - 50.0 * math.exp(-0.5), rtol=1e-12)


def _single_bank_root(e: float, c: float, deposits: float, r: float, alpha: float) -> float:
    """Highest equilibrium price of one bank that stays solvent, from the
    capital condition (4) held with equality after all cash is sold:
    p e + c - D = r p (e - s), and the demand curve p = exp(-alpha s)."""
    def gap(p: float) -> float:
        s = e - (p * e + c - deposits) / (r * p)
        return p - math.exp(-alpha * min(e, max(0.0, s)))
    return float(brentq(gap, 0.9, 1.0 - 1e-9, xtol=1e-15, rtol=1e-15))


def test_single_bank_price_matches_scalar_root() -> None:
    """One solvent bank: the equilibrium price solves one scalar equation,
    found here by bracketing.  e = 60, c = 5, deposits 61, r* = 7%: at price 1
    equity is 4 against 0.07 * 60 = 4.2 of requirement after the cash is
    sold, so the bank must sell; with a weak price impact it stays solvent."""
    e, c, dep, r, alpha = 60.0, 5.0, 61.0, 0.07, 0.0004
    run = _run(_with_depositors(np.array([dep])), np.array([e, 0.0]), np.array([c, 0.0]), alpha, r)
    p = _single_bank_root(e, c, dep, r, alpha)
    assert 0.9 < p < 1.0 and run.scalars["n_default"] == 0 and run.scalars["n_selling"] == 1
    np.testing.assert_allclose(run.scalars["price"], p, rtol=TOL)
    s = -math.log(p) / alpha
    np.testing.assert_allclose(run.node["units_sold"][0], s, rtol=1e-6)
    np.testing.assert_allclose(run.node["cash_sold"][0], c, rtol=1e-12)
    # condition (4) holds with equality: equity = r* x value of the unsold units
    np.testing.assert_allclose(run.node["equity"][0], r * p * (e - s), rtol=1e-6)
    # the price falls monotonically to the nearest equilibrium below 1 (Sec. 2.3)
    assert np.all(np.diff(run.series["price"]) <= 0.0)


def test_identical_banks_match_scalar_root() -> None:
    """n identical banks that owe each other equal amounts on a ring and owe
    deposits outside: by symmetry all sell the same amount, interbank claims
    are paid in full while all are solvent, and the price solves the
    single-bank equation with alpha replaced by n alpha."""
    n, e, c, dep, inter, r, alpha = 5, 60.0, 5.0, 61.0, 30.0, 0.07, 0.00002
    lia = _with_depositors(np.full(n, dep))
    for i in range(n):
        lia[i, (i + 1) % n] = inter
    ee = np.r_[np.full(n, e), 0.0]
    cc = np.r_[np.full(n, c), 0.0]
    run = _run(lia, ee, cc, alpha, r)

    def gap(p: float) -> float:
        # interbank claims count as assets: p e + c + inter - (dep + inter) >= r (p (e - s) + inter)
        s = e + inter / p - (p * e + c - dep) / (r * p)
        return p - math.exp(-n * alpha * min(e, max(0.0, s)))
    p = float(brentq(gap, 0.95, 1.0 - 1e-9, xtol=1e-15, rtol=1e-15))
    assert run.scalars["n_default"] == 0 and run.scalars["n_selling"] == n
    np.testing.assert_allclose(run.scalars["price"], p, rtol=TOL)
    np.testing.assert_allclose(run.node["units_sold"][:n], -math.log(p) / (n * alpha), rtol=1e-6)


def _random_system(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lia = rng.uniform(1.0, 10.0, (n + 1, n + 1)) * (rng.random((n + 1, n + 1)) < 0.3)
    np.fill_diagonal(lia, 0.0)
    lia[n] = 0.0                                   # the depositors owe nothing
    lia[:n, n] = rng.uniform(20.0, 60.0, n)        # deposits
    owed = lia.sum(axis=1)
    due = lia.sum(axis=0)
    # outside assets worth a little more than what is needed to balance, split into asset and cash
    total = np.maximum(owed - due, 0.0) + rng.uniform(0.0, 8.0, n + 1)
    share = rng.uniform(0.0, 0.4, n + 1)
    e, c = total * (1.0 - share), total * share
    e[n] = c[n] = 0.0
    return lia, e, c


def _reference(lia: np.ndarray, e: np.ndarray, c: np.ndarray, alpha: float, r: float,
               p0: float) -> tuple[float, np.ndarray, np.ndarray]:
    """The model written out from Sec. 2 with dense arrays and plain fixed-point
    iterations: payments by iterating x <- min(x-bar, p e + c + Pi' x) down from
    x-bar (Eq. 3), sales from the rearranged condition (4), price from Eq. (5)."""
    owed = lia.sum(axis=1)
    pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
    p = p0
    for _ in range(100_000):
        x = owed.copy()
        for _ in range(100_000):
            new = np.minimum(owed, p * e + c + pi.T @ x)
            if np.abs(new - x).max() <= 1e-14 * max(1.0, owed.max()):
                break
            x = new
        receipts = pi.T @ x
        s = np.clip((x - (1.0 - r) * (receipts + p * e) - c) / (r * p), 0.0, e)
        nxt = math.exp(-alpha * s.sum())
        if abs(nxt - p) <= 1e-13 * p:
            break
        p = nxt
    return p, x, s


def test_matches_independent_reference() -> None:
    """Random systems against the plain iteration above (which finds the
    payments by repeated substitution, not by solving linear systems)."""
    rng = np.random.default_rng(135)
    spirals = 0
    for k in range(40):
        n = int(rng.integers(3, 9))
        lia, e, c = _random_system(rng, n)
        alpha = float(rng.uniform(0.0, 2.0) / max(e.sum(), 1.0))
        r = float(rng.uniform(0.03, 0.12))
        p0 = 1.0 if k % 2 else float(rng.uniform(0.7, 1.0))
        run = _run(lia, e, c, alpha, r, p0)
        p, x, s = _reference(lia, e, c, alpha, r, p0)
        np.testing.assert_allclose(run.scalars["price"], p, rtol=TOL)
        np.testing.assert_allclose(run.node["payment"], x, rtol=1e-7, atol=1e-7)
        np.testing.assert_allclose(run.node["units_sold"], s, rtol=1e-6, atol=1e-6)
        spirals += run.scalars["price"] < 0.999
    assert spirals >= 10


def test_equilibrium_conditions_on_random_networks() -> None:
    """The end state satisfies the three clauses of the equilibrium of
    Sec. 2.2: (1) every node pays the smaller of what it owes and what it has;
    (2) every node's sale is the smallest that meets the capital condition
    (4), or everything if none does; (3) the price is exp(-alpha x total sales)."""
    rng = np.random.default_rng(1350)
    for _ in range(40):
        n = int(rng.integers(3, 9))
        lia, e, c = _random_system(rng, n)
        alpha = float(rng.uniform(0.0, 2.0) / max(e.sum(), 1.0))
        r = float(rng.uniform(0.03, 0.12))
        run = _run(lia, e, c, alpha, r)
        p = run.scalars["price"]
        x, s, t = run.node["payment"], run.node["units_sold"], run.node["cash_sold"]
        owed = lia.sum(axis=1)
        pi = np.divide(lia, owed[:, None], out=np.zeros_like(lia), where=owed[:, None] > 0)
        receipts = pi.T @ x
        np.testing.assert_allclose(x, np.minimum(owed, p * e + c + receipts), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(p, math.exp(-alpha * s.sum()), rtol=1e-9)
        equity = p * e + c + receipts - x
        weighted = p * (e - s) + (c - t) + receipts
        for i in range(n + 1):
            assert -1e-9 <= s[i] <= e[i] + 1e-9 and -1e-9 <= t[i] <= c[i] + 1e-9
            if s[i] > 1e-9:
                assert t[i] >= c[i] - 1e-9                      # cash goes first
            meets = equity[i] >= r * weighted[i] - 1e-7
            if s[i] < e[i] - 1e-9 or (s[i] == 0.0 and e[i] == 0.0):
                assert meets, i                                 # not everything sold: (4) holds
            if 1e-7 < s[i] < e[i] - 1e-7:
                np.testing.assert_allclose(equity[i], r * weighted[i], rtol=1e-6, atol=1e-7)  # smallest sale
            if s[i] <= 1e-9 < t[i] < c[i] - 1e-9:
                np.testing.assert_allclose(equity[i], r * weighted[i], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(analytic.fire_sale_price(_graph(lia), e, c, r, alpha, p), p, rtol=1e-9)


def test_no_price_impact_is_eisenberg_noe() -> None:
    """Sec. 4.1: with alpha = 0 the price stays at 1 and the model 'is
    equivalent to the case in Eisenberg and Noe'.  Payments and defaults equal
    those of PM-088 with outside assets e + c."""
    rng = np.random.default_rng(88)
    defaults = 0
    for _ in range(25):
        n = int(rng.integers(3, 9))
        lia, e, c = _random_system(rng, n)
        e *= rng.uniform(0.6, 1.0)  # make some banks short
        run = _run(lia, e, c, 0.0)
        en = simulate("PM-088", _graph(lia), external_assets=e + c)
        assert run.scalars["price"] == 1.0 and run.scalars["n_rounds"] == 1
        np.testing.assert_allclose(run.node["payment"], en.node["payment"], rtol=1e-12, atol=1e-12)
        assert np.array_equal(run.node["final_state"] == 2, en.node["final_state"] == 1)
        defaults += run.scalars["n_default"] > 0
    assert defaults >= 5
