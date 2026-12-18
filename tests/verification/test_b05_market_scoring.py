"""Verification of PM-347, Hanson's logarithmic market scoring rule
(J. Prediction Markets, 2007)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_lmsr import (
    msr_conditional_bet,
    msr_entropy,
    msr_inference,
    msr_market_maker,
    msr_score,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-347")


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_scoring_rules_are_proper() -> None:
    """Scoring rules (p. 5): the report that maximises sum_i p_i s_i(r) is
    r = p, for the logarithmic and the quadratic rule."""
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(6))
    for rule in ("log", "quadratic"):
        best = float(p @ msr_score(p, 2.0, rule))  # type: ignore[arg-type]
        for _ in range(200):
            r = rng.dirichlet(np.ones(6))
            assert float(p @ msr_score(r, 2.0, rule)) < best  # type: ignore[arg-type]


def test_exponential_market_maker() -> None:
    """Eq. (6): the logarithmic rule's market maker returns p = m(-s(p));
    Eq. (7): grad_i m_j = -m_i (1_ij - m_j) / b, and Eqs. (4)-(5): the
    rows and columns of the gradient sum to zero."""
    rng = np.random.default_rng(2)
    p, b = rng.dirichlet(np.ones(5)), 1.7
    np.testing.assert_allclose(msr_market_maker(-msr_score(p, b), b), p, atol=1e-12)
    x = rng.normal(size=5)
    m = msr_market_maker(x, b)
    h = 1e-6
    num = np.array([(msr_market_maker(x + h * e, b) - msr_market_maker(x - h * e, b)) / (2 * h)
                    for e in np.eye(5)])
    g = msr_inference(m, b)
    np.testing.assert_allclose(num, g, atol=1e-8)
    np.testing.assert_allclose(g.sum(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(g.sum(axis=1), 0, atol=1e-14)


def test_costs_depend_on_first_and_last_reports() -> None:
    """Market scoring rules (p. 7): the payments add up to s_i(r_T) -
    s_i(r_0); each trader expects a gain.  Costs: if traders become sure,
    the patron's expected payment is b times the entropy of r_0, which for
    combined events is no more than the sum over the base variables."""
    r = simulate(M, None, _params(b=2.5), seed=4)
    s = r.scalars
    assert np.isclose(s["patron_cost"], s["cost_from_reports"], atol=1e-10)
    assert np.isclose(float(r.events["payment"].sum()), s["patron_cost"])
    assert s["smallest_expected_gain"] >= -1e-12
    rng = np.random.default_rng(5)
    p, b = rng.dirichlet(np.ones(8)), 2.5
    sure = sum(p[i] * (msr_score(np.clip(np.eye(8)[i], 1e-300, None), b)[i] - msr_score(p, b)[i])
               for i in range(8))
    assert np.isclose(sure, b * msr_entropy(p))
    idx = np.arange(8)
    marginals = sum(msr_entropy(np.array([p[(idx >> k) & 1 == 0].sum(), p[(idx >> k) & 1 == 1].sum()]))
                    for k in range(3))
    assert msr_entropy(p) <= marginals + 1e-12


def test_theorems_1_and_2() -> None:
    """Theorem 1: a logarithmic bet on A given B leaves p(B), p(C | A B),
    p(C | not-A B) and p(C | not-B) unchanged while p(A | B) moves.
    Theorem 2: the quadratic rule moves p(B) under the same bet."""
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(8))
    idx = np.arange(8)
    a, bb, c = (idx & 1) > 0, (idx & 2) > 0, (idx & 4) > 0

    def cond(x: np.ndarray, ev: np.ndarray, given: np.ndarray) -> float:
        return float(x[ev & given].sum() / x[given].sum())

    q = msr_conditional_bet(p, a, bb, 1.0, 0.02, "log")
    assert cond(q, a, bb) > cond(p, a, bb) + 0.005
    assert np.isclose(q[bb].sum(), p[bb].sum(), atol=1e-12)
    for given in (a & bb, ~a & bb, ~bb):
        assert np.isclose(cond(q, c, given), cond(p, c, given), atol=1e-12)
    q2 = msr_conditional_bet(p, a, bb, 1.0, 0.02, "quadratic")
    assert abs(q2[bb].sum() - p[bb].sum()) > 1e-3


def test_market_aggregates_the_signals() -> None:
    """The prices gather the traders' information: the true event's price
    rises towards 1 as reports arrive, and the report's entropy falls; the
    quadratic variant pays the same way (payments telescope)."""
    for v in (None, "quadratic"):
        r = simulate(M, None, _params(traders=200), seed=7, variant=v)
        s = r.scalars
        assert r.stop_reason == "absorbed" and len(r.events["payment"]) == 200
        assert s["final_true_price"] > 0.99 > s["initial_true_price"]
        assert s["final_entropy"] < 0.1 < s["initial_entropy"]
        assert np.isclose(s["patron_cost"], s["cost_from_reports"], atol=1e-10)
