"""Verification of PM-420, the trade superposition ('propagator') model of
Bouchaud, Gefen, Potters and Wyart (Quantitative Finance, 2004)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_propagator import (
    bp_beta_critical,
    bp_diffusion_independent,
    bp_effective_number,
    bp_prefactor,
    bp_propagator,
    bp_response,
    bp_sign_correlation,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-420")
SEEDS = range(20)


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _mean(params: dict[str, float], keys: list[str]) -> np.ndarray:
    runs = [simulate(M, None, params, seed=s).scalars for s in SEEDS]
    return np.array([[r[k] for k in keys] for r in runs]).mean(axis=0)


def test_independent_signs() -> None:
    """Eqs. (14)-(16): with independent signs R(l) = G0(l) and D(l) follows
    Eq. (15); with a constant propagator D(l) = l (Gamma0^2 + D_eta), pure
    diffusion."""
    lags = [1, 4, 16, 64]
    g = 2.8e-3
    flat = _mean(_params(C0=0.0, beta=0.0, D_eta=1e-6), [f"diffusion_{ell}" for ell in lags])
    np.testing.assert_allclose(flat / np.array(lags), g**2 + 1e-6, rtol=0.05)
    keys = [f"response_{ell}" for ell in lags] + [f"diffusion_{ell}" for ell in lags]
    got = _mean(_params(C0=0.0), keys)
    g0 = bp_propagator(np.arange(1 << 16), g, 20.0, 0.42)
    np.testing.assert_allclose(got[:4], g0[lags], rtol=0.05)
    np.testing.assert_allclose(got[4:], [bp_diffusion_independent(ell, g0) for ell in lags], rtol=0.05)


def test_sign_correlations_and_effective_number() -> None:
    """Eq. (7): the signs' autocorrelation is C0 / l^gamma (to 0.015, the
    sampling noise of long-memory signs over 20 runs); Eq. (8): with
    gamma ~ 1/5 and C0 ~ 0.2, about 50 of 1000 trades act together."""
    lags = [1, 4, 16, 64, 256]
    got = _mean(_params(), [f"sign_correlation_{ell}" for ell in lags])
    np.testing.assert_allclose(got, bp_sign_correlation(np.array(lags), 0.20, 0.24), atol=0.015)
    ne = bp_effective_number(0.2, 0.2, 1000)
    total = 1.0 + float(bp_sign_correlation(np.arange(1, 1001), 0.2, 0.2).sum())
    assert abs(ne - total) / total < 0.1
    assert 40 < ne < 70


def test_response_follows_eq_17() -> None:
    """Eq. (17): with correlated signs the measured response equals
    R_t(l) summed exactly (to 3% up to lag 16 and 10% at lag 64; the
    measured lags see a finite history and long-memory sampling noise), and the sign correlations turn the falling G0(l) into a rising
    response (Eq. 19 and after)."""
    lags = [1, 4, 16, 64]
    got = _mean(_params(), [f"response_{ell}" for ell in lags])
    g0 = bp_propagator(np.arange(1 << 16), 2.8e-3, 20.0, 0.42)
    rt = bp_response(np.array(lags), g0, bp_sign_correlation(np.arange(1 << 16), 0.2, 0.24))
    np.testing.assert_allclose(got[:3], rt[:3], rtol=0.03)
    np.testing.assert_allclose(got[3], rt[3], rtol=0.1)
    assert np.all(np.diff(rt) > 0) and np.all(np.diff(g0[lags]) < 0)


def test_critical_exponent() -> None:
    """Eqs. (23)-(24): beta_c = (1 - gamma) / 2; the prefactor of
    l^(1 - beta - gamma) in R_t(l) vanishes at beta_c, is positive below and
    negative above, so R_t(l) rises for a slower propagator and falls (even
    below zero) for a faster one (Fig. 9).  The diffusion is super-diffusive
    below beta_c and sub-diffusive above (Sec. 3.2)."""
    assert np.isclose(bp_beta_critical(0.24), 0.38)
    assert abs(bp_prefactor(0.38, 0.24)) < 1e-12
    assert bp_prefactor(0.3, 0.24) > 0 > bp_prefactor(0.45, 0.24)
    c = bp_sign_correlation(np.arange(1 << 16), 0.2, 0.24)
    lags = np.array([100, 1000])
    slow = bp_response(lags, bp_propagator(np.arange(1 << 16), 1.0, 20.0, 0.2), c)
    fast = bp_response(lags, bp_propagator(np.arange(1 << 16), 1.0, 20.0, 0.6), c)
    assert slow[1] > slow[0] and fast[1] < fast[0] and fast[1] < 0
    lags_d = [16, 64, 256, 1024]
    h = {}
    for beta in (0.2, 0.6):
        d = _mean(_params(beta=beta), [f"diffusion_{ell}" for ell in lags_d])
        h[beta] = np.polyfit(np.log(lags_d), np.log(d), 1)[0] / 2
    assert h[0.2] > 0.6 and h[0.6] < 0.5
