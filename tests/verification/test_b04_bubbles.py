"""Verification of PM-518, Abreu and Brunnermeier's bubbles and crashes
(LSE FMG Discussion Paper 401, 2002; Econometrica 71, 173-204, 2003)."""

from __future__ import annotations

import itertools
import math

import pytest

from unde import simulate
from unde.analytic_bubbles import (
    ab_backward_iteration,
    ab_beta,
    ab_beta_inverse,
    ab_equilibrium,
    ab_hazard,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-518")
BASE = {"lam": 0.01, "eta": 60.0, "kappa": 0.3, "g": 0.03, "r": 0.01, "tau_bar": 150.0}


def _args(**kw: float) -> tuple[float, float, float, float, float, float]:
    p = {**BASE, **kw}
    return p["lam"], p["eta"], p["kappa"], p["g"], p["r"], p["tau_bar"]


def test_propositions_two_and_three() -> None:
    """Proposition 2 (lam / (1 - e^{-lam eta kappa}) <= (g - r) / beta_bar):
    wait tau_1 and an exogenous crash at the largest size; at tau_1 the
    hazard of Fig. 3 equals (g - r) / beta_bar.  Proposition 3 otherwise: the
    bubble bursts at eta kappa + tau* with size beta* = (g - r)(1 - e^{-lam
    eta kappa}) / lam, where the hazard h* of Fig. 4 meets (g - r) / beta."""
    lam, eta, kappa, g, r, tb = _args(eta=300.0)
    ex = ab_equilibrium(lam, eta, kappa, g, r, tb)
    beta_bar = ab_beta(tb, g, r)
    assert ex["regime"] == "exogenous" and ex["burst_after_t0"] == tb and ex["bubble_at_burst"] == beta_bar
    assert lam / (1 - math.exp(-lam * eta * kappa)) <= (g - r) / beta_bar
    assert ab_hazard(float(ex["wait"]), lam, tb) == pytest.approx((g - r) / beta_bar)
    assert tb - float(ex["wait"]) <= eta * kappa  # fewer than kappa have sold by t0 + tau_bar
    lam, eta, kappa, g, r, tb = _args()
    en = ab_equilibrium(lam, eta, kappa, g, r, tb)
    assert en["regime"] == "endogenous"
    b_star = (g - r) * (1 - math.exp(-lam * eta * kappa)) / lam
    assert en["bubble_at_burst"] == pytest.approx(b_star)
    assert en["burst_after_t0"] == pytest.approx(ab_beta_inverse(b_star, g, r))
    assert en["burst_after_t0"] == pytest.approx(eta * kappa + float(en["wait"]))
    assert en["hazard"] == pytest.approx((g - r) / b_star)
    assert ab_beta(ab_beta_inverse(0.4, g, r), g, r) == pytest.approx(0.4)


def test_backward_iteration_converges_to_the_equilibrium() -> None:
    """Sec. 5: best responses to a crash at t0 + tau_bar, then at t0 + eta
    kappa + tau_1, ... give a decreasing sequence that converges to tau*
    (Proposition 3) and stays at tau_1 when Proposition 2 applies."""
    seq = ab_backward_iteration(*_args())
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(seq))
    assert seq[-1] == pytest.approx(float(ab_equilibrium(*_args())["wait"]), abs=1e-9)
    assert seq[0] > 10 * seq[-1]
    flat = ab_backward_iteration(*_args(eta=300.0))
    assert flat[0] == pytest.approx(flat[-1]) == pytest.approx(float(ab_equilibrium(*_args(eta=300.0))["wait"]))


def test_engine_crashes_when_the_propositions_say() -> None:
    """With N arbitrageurs the crash comes within a few eta / N of the
    continuum's time after t0, for the reason the propositions give, and
    the bubble at the crash has the predicted size."""
    for eta, endo in ((60.0, True), (300.0, False)):
        for seed in range(5):
            r = simulate(M, None, {"eta": eta, "N": 2000}, seed=seed)
            s = r.scalars
            assert s["endogenous_crash"] is endo and s["endogenous_regime"] is endo
            assert s["crash_after_t0"] == pytest.approx(s["predicted_crash_after_t0"], abs=3 * eta / 2000)
            assert s["bubble_at_crash"] == pytest.approx(s["predicted_bubble_at_crash"], abs=0.01)
            assert r.stop_reason == "absorbed"
            if not endo:
                assert s["sold_before_crash"] < 0.3 * 2000


def test_immediate_selling_and_holding_benchmarks() -> None:
    """If arbitrageurs sold as soon as they became aware, the bubble would
    burst once kappa of them are aware (at t0 + eta kappa), as the efficient
    market view has it; if none sold, at t0 + tau_bar.  The equilibrium lies
    between: the bubble outlives the moment enough arbitrageurs know of it."""
    now = simulate(M, None, {}, seed=1, variant="immediate").scalars
    hold = simulate(M, None, {}, seed=1, variant="hold").scalars
    eq = simulate(M, None, {}, seed=1).scalars
    assert now["crash_after_t0"] == pytest.approx(60 * 0.3, abs=0.2)
    assert hold["crash_after_t0"] == pytest.approx(150.0) and not hold["endogenous_crash"]
    assert now["crash_after_t0"] < eq["crash_after_t0"] < hold["crash_after_t0"]


def test_bubble_grows_with_dispersion_and_absorption() -> None:
    """Sec. 5.2: beta* rises with the awareness window eta, with kappa and
    with the excess growth rate g - r."""
    b = [float(ab_equilibrium(*_args(eta=e))["bubble_at_burst"]) for e in (20.0, 40.0, 60.0)]
    assert b[0] < b[1] < b[2]
    k = [float(ab_equilibrium(*_args(kappa=x))["bubble_at_burst"]) for x in (0.2, 0.25, 0.3)]
    assert k[0] < k[1] < k[2]
    gs = [float(ab_equilibrium(*_args(g=x))["bubble_at_burst"]) for x in (0.025, 0.03)]
    assert gs[0] < gs[1]
