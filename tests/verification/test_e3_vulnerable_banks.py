"""Verification of PM-137 Vulnerable banks (engine E3, holdings operator).

Source: Greenwood, Landier & Thesmar, "Vulnerable Banks", draft of November
2011 (IDEI working paper 700), Sec. 3.

Network: an edge from a bank to an asset with weight h means that the bank
holds h of the asset.  The model is linear and deterministic; comparisons use
floating-point tolerances.
"""

from __future__ import annotations

import numpy as np
import pytest

from unde import analytic, simulate
from unde.substrates.static import StaticGraph


def _graph(holdings: np.ndarray) -> StaticGraph:
    """Banks are nodes 0..N-1, assets nodes N..N+K-1."""
    n, _k = holdings.shape
    i, j = np.nonzero(holdings)
    return StaticGraph.from_edges(sum(holdings.shape), i, n + j, holdings[i, j], directed=True)


def _round(holdings: np.ndarray, b: np.ndarray, liq: np.ndarray, shock: np.ndarray,
           bank_shock: np.ndarray | None = None, rounds: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Bank returns and asset price changes after ``rounds`` rounds of sales."""
    n, k = holdings.shape
    start = np.r_[np.zeros(n) if bank_shock is None else bank_shock, shock]
    r = simulate("PM-137", _graph(holdings), leverage=np.r_[b, np.zeros(k)],
                 price_impact=np.r_[np.zeros(n), liq], initial=start, max_steps=rounds)
    x = r.node["final_value"]
    return x[:n], x[n:]


def _av(holdings: np.ndarray, b: np.ndarray, liq: np.ndarray, shock: np.ndarray) -> float:
    """Aggregate vulnerability times total equity, 1' A R2 (Eq. 7), from the engine's end state."""
    r2, _ = _round(holdings, b, liq, shock)
    return float(holdings.sum(axis=1) @ r2)


def test_leverage_targeting_example() -> None:
    """Sec. 3.1: 'a bank with equity of 1 and debt of 9 experiences a 10%
    return on its assets ... will have to borrow an additional 9 and buy
    assets' (Eq. 2: a b r = 10 x 9 x 0.1 = 9).  With one asset and price
    impact l the purchase moves the price by 9 l (Eq. 5), which is also the
    bank's second-round return.  The default run is one round."""
    liq = 0.003
    g = _graph(np.array([[10.0]]))
    r = simulate("PM-137", g, leverage=9.0, price_impact=liq, initial=np.array([0.0, 0.1]))
    assert r.scalars["n_steps"] == 1 and r.stop_reason == "step-limit"
    np.testing.assert_allclose(r.node["initial_value"], [0.1, 0.1], rtol=1e-12)  # R1 = M S
    np.testing.assert_allclose(r.node["final_value"], [9.0 * liq, 9.0 * liq], rtol=1e-12)


def test_two_bank_closed_forms_of_section_3_3() -> None:
    """Sec. 3.3.1-3.3.2, two banks and two assets held in amounts H each
    (AV here is 1' A R2, the paper's AV times equity):

    * identical banks (each holds H/2 of both assets): 2 H^2 b* l* s*
    * unrelated banks (bank i holds all of asset i):   H^2 (l1 b1 s1 + l2 b2 s2)
    * one bank holding everything, with leverage b1:   2 H^2 b1 s* l*

    x* is the mean of x1 and x2.  With equal leverage the first two reduce to
    the printed b* H^2 2 l* s* and b* H^2 (l1 s1 + l2 s2), and identical banks
    are safer exactly when (l1 - l2)(s1 - s2) > 0 (Eq. 18)."""
    rng = np.random.default_rng(137)
    signs = set()
    for _ in range(30):
        h = float(rng.uniform(1.0, 50.0))
        b = rng.uniform(1.0, 30.0, 2)
        liq = rng.uniform(1e-4, 1e-2, 2)
        s = -rng.uniform(0.01, 0.5, 2)
        identical = np.full((2, 2), h / 2)
        unrelated = np.diag([h, h])
        one = np.array([[h, h]])
        np.testing.assert_allclose(_av(identical, b, liq, s), 2 * h * h * b.mean() * liq.mean() * s.mean(),
                                   rtol=1e-12)
        np.testing.assert_allclose(_av(unrelated, b, liq, s), h * h * (liq * b * s).sum(), rtol=1e-12)
        np.testing.assert_allclose(_av(one, b[:1], liq, s), 2 * h * h * b[0] * s.mean() * liq.mean(),
                                   rtol=1e-12)
        same = np.full(2, b.mean())
        # Eq. (18) compares the two formulas as printed, with s the size of the shock
        # (positive); the engine is linear, so it is checked with -s
        safer = _av(identical, same, liq, -s) < _av(unrelated, same, liq, -s)
        assert safer == ((liq[0] - liq[1]) * (s[1] - s[0]) > 0)
        signs.add(safer)
    assert signs == {True, False}


def test_merger_example() -> None:
    """Sec. 3.3.3: merging two unrelated banks of equal size with leverage b1
    and b2 gives one bank with debt-to-equity
    b = (b1/(1+b1) + b2/(1+b2)) / (1/(1+b1) + 1/(1+b2)) and
    AV = 2 H^2 b l* s*.  The paper's example: debt 90 and equity 10 merged with
    debt 10 and equity 90 has leverage 1, 'compared to the average leverage of
    4.55' ((9 + 1/9) / 2)."""
    b1, b2 = 9.0, 1.0 / 9.0
    merged = (b1 / (1 + b1) + b2 / (1 + b2)) / (1 / (1 + b1) + 1 / (1 + b2))
    assert merged == pytest.approx(1.0) and (b1 + b2) / 2 == pytest.approx(4.5556, abs=1e-4)
    h, liq, s = 100.0, np.array([2e-4, 5e-4]), np.array([-0.1, -0.3])
    after = _av(np.array([[h, h]]), np.array([merged]), liq, s)
    np.testing.assert_allclose(after, 2 * h * h * merged * liq.mean() * s.mean(), rtol=1e-12)
    before = _av(np.diag([h, h]), np.array([b1, b2]), liq, s)
    np.testing.assert_allclose(before, 2 * h * h * (b1 * liq[0] * s[0] + b2 * liq[1] * s[1]) / 2, rtol=1e-12)


def _random_system(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, k = int(rng.integers(2, 7)), int(rng.integers(2, 7))
    h = rng.uniform(1.0, 100.0, (n, k)) * (rng.random((n, k)) < 0.7)
    h[np.arange(n), rng.integers(k, size=n)] += 1.0      # every bank holds something
    h[rng.integers(n, size=k), np.arange(k)] += 1.0      # every asset is held
    return h, rng.uniform(0.5, 30.0, n), rng.uniform(0.0, 1e-3, k), -rng.uniform(0.0, 0.5, k)


def test_matches_dense_matrix_formula() -> None:
    """Random systems against Eqs. (1), (5) and (6) written with dense
    matrices: R1 = M S + eps, F = L M' B A R, R' = M F, for one round and for
    three (the paper: 'one can iterate for multiple rounds ... through further
    multiplying by M L M' B A')."""
    rng = np.random.default_rng(1370)
    for _ in range(30):
        h, b, liq, s = _random_system(rng)
        eps = rng.uniform(-0.1, 0.1, len(b)) * (rng.random(len(b)) < 0.3)
        a = h.sum(axis=1)
        m = h / a[:, None]
        spill = m @ np.diag(liq) @ m.T @ np.diag(b) @ np.diag(a)
        r1 = m @ s + eps
        for rounds in (1, 3):
            r_bank, f = _round(h, b, liq, s, eps, rounds)
            before = np.linalg.matrix_power(spill, rounds - 1) @ r1
            np.testing.assert_allclose(r_bank, spill @ before, rtol=1e-10, atol=1e-15)
            np.testing.assert_allclose(f, np.diag(liq) @ m.T @ np.diag(b * a) @ before, rtol=1e-10, atol=1e-15)


def test_measures_match_their_expansions() -> None:
    """The measures of Sec. 3.2 computed from the engine's end state against
    the paper's own expansions in sums: Eq. (8) for AV, Eq. (11) for
    systemicness, Eq. (14) for vulnerability and Eq. (17) for the effect of a
    shock to one bank; and AV is the sum of systemicness over banks."""
    rng = np.random.default_rng(13700)
    for _ in range(20):
        h, b, liq, s = _random_system(rng)
        n, k = h.shape
        a = h.sum(axis=1)
        m = h / a[:, None]
        equity = a / (1.0 + b)
        r = m @ s
        r2, _ = _round(h, b, liq, s)
        av = float(a @ r2) / equity.sum()
        eq8 = sum(sum(m[i, kk] * a[i] for i in range(n)) * sum(liq[kk] * m[i, kk] * b[i] * a[i] * r[i]
                                                                for i in range(n)) for kk in range(k))
        np.testing.assert_allclose(av * equity.sum(), eq8, rtol=1e-10)
        eq11 = np.array([b[i] * a[i] / equity.sum() * sum(m[i, kk] * s[kk] for kk in range(k))
                         * sum(liq[kk] * m[i, kk] * sum(a[j] * m[j, kk] for j in range(n)) for kk in range(k))
                         for i in range(n)])
        eq14 = np.array([(1 + b[i]) * sum(m[i, kk] * sum(liq[kk] * m[j, kk] * b[j] * a[j] * r[j] for j in range(n))
                                          for kk in range(k)) for i in range(n)])
        np.testing.assert_allclose((1.0 + b) * r2, eq14, rtol=1e-10)
        got = analytic.fire_sale_measures(_graph(h), np.r_[b, np.zeros(k)], np.r_[np.zeros(n), liq],
                                          np.r_[np.zeros(n), s])
        np.testing.assert_allclose(got["aggregate_vulnerability"], av, rtol=1e-10)
        np.testing.assert_allclose(got["systemicness"][:n], eq11, rtol=1e-10)
        np.testing.assert_allclose(got["systemicness"][:n].sum(), av, rtol=1e-10)
        np.testing.assert_allclose(got["vulnerability"][:n], eq14, rtol=1e-10)
        assert np.all(np.isnan(got["vulnerability"][n:]))
        # Eq. (17): a shock sigma to bank j alone
        j, sigma = int(rng.integers(n)), -0.01
        eps = np.zeros(n)
        eps[j] = sigma
        r_bank, _ = _round(h, b, liq, np.zeros(k), eps)
        eq17 = np.array([sigma * b[j] * a[j] * (1 + b[i]) * sum(liq[kk] * m[i, kk] * m[j, kk] for kk in range(k))
                         for i in range(n)])
        np.testing.assert_allclose((1.0 + b) * r_bank, eq17, rtol=1e-10, atol=1e-18)
