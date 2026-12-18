"""Verification of PM-479, Hong and Stein's gradual information diffusion
with momentum traders (J. Finance, 1999)."""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_momentum import (
    hs_autocovariance,
    hs_equilibrium,
    hs_impulse,
    hs_phi_map,
    hs_pricing_error_sd,
    hs_stationary,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-479")
G = 1.0 / 3.0


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_newswatchers_only() -> None:
    """Eq. (1): without momentum traders news enters the price linearly over
    z months, never overshooting; returns are positively correlated up to
    lag z - 1 and uncorrelated beyond (Sec. II.A); the pricing error has
    standard deviation 0.9373 (Tables AI-AII, phi = 0)."""
    cum = np.cumsum(hs_impulse(0.0, 12, 12))
    np.testing.assert_allclose(cum[:12], np.arange(1, 13) / 12)
    assert np.allclose(cum[12:], 1.0) and cum.max() <= 1 + 1e-12
    a = hs_autocovariance(0.0, 12, 12, 0.5, 14)
    assert np.all(a[:12] > 0) and np.allclose(a[12:], 0.0)
    assert round(hs_pricing_error_sd(0.0, 12, 12, 0.5), 4) == 0.9373
    assert hs_phi_map(1e-9, 12, 12, 0.5, G) > 0  # Lemma 1: phi = 0 is not an equilibrium


def test_table_ai() -> None:
    """Table AI (z = 12, sigma = 0.5, gamma = 1/3; j from 3 to 18): phi, the
    standard deviations of Delta P and of P - P*, the cumulative impulse
    response at lags 1, 12 and 24 and the return autocorrelations at lags 1
    and 2, all to the table's four decimals."""
    rows = {3: (0.5550, 0.2229, 0.8011, 0.2129, 1.1412, 1.0574, 0.8630, 0.5441),
            6: (0.4455, 0.2322, 0.8438, 0.2038, 1.2151, 1.0810, 0.9331, 0.7888),
            9: (0.3262, 0.2179, 0.9103, 0.1939, 1.3389, 0.8733, 0.9458, 0.8415),
            12: (0.2605, 0.2028, 0.9365, 0.1884, 1.3420, 0.9038, 0.9466, 0.8504),
            15: (0.2263, 0.1908, 0.9524, 0.1855, 1.2854, 1.0274, 0.9465, 0.8673),
            18: (0.2015, 0.1833, 0.9604, 0.1835, 1.2471, 1.1076, 0.9436, 0.8634)}
    for j, row in rows.items():
        phi = hs_equilibrium(12, j, 0.5, G)
        a = hs_autocovariance(phi, 12, j, 0.5, 2)
        cum = np.cumsum(hs_impulse(phi, 12, j))
        got = (phi, np.sqrt(a[0]), hs_pricing_error_sd(phi, 12, j, 0.5), cum[1], cum[12], cum[24],
               a[1] / a[0], a[2] / a[0])
        np.testing.assert_allclose(got, row, atol=1.5e-4)


def test_table_aii() -> None:
    """Table AII (z = j = 12, sigma = 0.5): phi rises with the risk tolerance
    gamma = 1/13, ..., 1/3 as the table gives, and so does the peak of the
    impulse response at lag 12."""
    want = {13: 0.1316, 11: 0.1453, 9: 0.1625, 7: 0.1848, 5: 0.2152, 3: 0.2605}
    peak = {13: 1.1496, 11: 1.1676, 9: 1.1909, 7: 1.2224, 5: 1.2679, 3: 1.3420}
    for d, phi_want in want.items():
        phi = hs_equilibrium(12, 12, 0.5, 1.0 / d)
        assert abs(phi - phi_want) < 1.5e-4
        assert abs(np.cumsum(hs_impulse(phi, 12, 12))[12] - peak[d]) < 1.5e-4


def test_propositions_1_and_2() -> None:
    """Proposition 1: the cumulative impulse response peaks above one; with
    j >= z - 1 it peaks at lag j.  Sec. II.E: the first negative
    autocorrelation comes at lag 6 for j = 6 and lag 12 for j = 18.
    Eq. (A9) and Lemma A.1: stationarity needs |phi| < 1."""
    for j in (11, 12, 15, 18):
        phi = hs_equilibrium(12, j, 0.5, G)
        cum = np.cumsum(hs_impulse(phi, 12, j))
        assert cum.max() > 1 and int(np.argmax(cum)) in (j, j + 1)
    for j, lag in ((6, 6), (18, 12)):
        a = hs_autocovariance(hs_equilibrium(12, j, 0.5, G), 12, j, 0.5, 30)
        assert int(np.argmax(a[1:] < 0)) + 1 == lag
    assert hs_stationary(0.9, 1) and not hs_stationary(1.0, 1) and not hs_stationary(1.2, 3)


def test_simulated_market() -> None:
    """The engine runs Eq. (A2) with the equilibrium phi: its monthly price
    changes have the standard deviation and lag-1 autocorrelation of
    Table AI (j = 12), and the price tracks P* in the long run."""
    sd, ac = [], []
    for seed in range(8):
        r = simulate(M, None, _params(), seed=seed, max_steps=3000)
        assert abs(r.scalars["phi"] - 0.2605) < 1.5e-4
        sd.append(r.scalars["sample_sd_price_change"])
        ac.append(r.scalars["sample_autocorrelation_1"])
    assert abs(np.mean(sd) / 0.2028 - 1) < 0.05
    assert abs(np.mean(ac) - 0.9466) < 0.03
    gap = np.asarray(r.series["price"]) - np.asarray(r.series["rational-expectations price"])
    assert abs(float(gap[100:].std()) / 0.9365 - 1) < 0.3
