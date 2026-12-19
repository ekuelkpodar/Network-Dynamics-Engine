"""Verification of PM-574, spatial segregation of interacting species
(Shigesada, Kawasaki and Teramoto, J. Theor. Biol. 79, 1979)."""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_crossdiff import (
    shigesada_alpha_over_beta,
    shigesada_lyapunov,
    shigesada_pair_eq24,
    shigesada_single_stationary,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-574")
DX = 3.0 / 150


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _run(steps: int = 60, variant: str | None = None, **kw: float) -> Any:
    return simulate(M, None, _params(**kw), seed=0, max_steps=steps, variant=variant)


def _u(x: Any) -> Any:
    return 1.5 * (np.asarray(x) - 1.0) ** 2


def test_single_species_stationary_state() -> None:
    # Eq. 13; with beta = 0 it is n(0) exp(-(U - U(0)) / alpha).  Fig. 1b: population pressure flattens
    # the profile, the more so the more individuals there are.
    peaks = {}
    for beta, total in ((0.0, 6.0), (0.5, 6.0), (0.5, 1.5)):
        r = _run(n2=0.0, beta11=beta, n1=total)
        x, n = r.events["position"], r.events["species1"]
        want = shigesada_single_stationary(_u(x), DX, total, 1.0, beta)
        assert np.abs(n - want).max() < 1e-3 * want.max()
        assert abs(r.scalars["species1_total"] - total) < 1e-9
        assert 2 * beta * (want[-1] - want[0]) + np.log(want[-1] / want[0]) + (_u(x)[-1] - _u(x)[0]) < 1e-9
        peaks[beta, total] = (n.max() / n.mean(), n.max())
    b0 = np.exp(-_u(r.events["position"]))
    assert np.allclose(shigesada_single_stationary(_u(r.events["position"]), DX, 6.0, 1.0, 0.0),
                       6.0 * b0 / (b0.sum() * DX), rtol=1e-10)
    assert peaks[0.5, 6.0][0] < peaks[0.0, 6.0][0]
    assert peaks[0.5, 6.0][0] < peaks[0.5, 1.5][0]


def test_lyapunov_function_decreases() -> None:
    # Eq. 14-15: H >= 0 and dH/dt <= 0, H = 0 only at the stationary state.
    x = (np.arange(150) + 0.5) * DX
    star = shigesada_single_stationary(_u(x), DX, 6.0, 1.0, 0.5)
    h = [shigesada_lyapunov(np.full(150, 2.0), star, DX, 1.0, 0.5)]
    for k in range(1, 9):
        n = _run(steps=k, n2=0.0, beta11=0.5, dt=0.1).events["species1"]
        h.append(shigesada_lyapunov(n, star, DX, 1.0, 0.5))
    assert all(v >= 0 for v in h)
    assert all(b < a for a, b in itertools.pairwise(h))
    assert abs(shigesada_lyapunov(star, star, DX, 1.0, 0.5)) < 1e-15


def test_alpha_over_beta_from_two_totals() -> None:
    # Eq. 16 recovers alpha / beta from the stationary profiles of two totals N and N'.
    for alpha, beta in ((1.0, 0.5), (2.0, 0.25)):
        n = _run(n2=0.0, alpha1=alpha, beta11=beta, n1=1.5).events["species1"]
        n_prime = _run(n2=0.0, alpha1=alpha, beta11=beta, n1=6.0).events["species1"]
        # reference at the right end, where U takes a value found nowhere else (no other 0/0)
        ratio = shigesada_alpha_over_beta(n, n_prime, i0=149)
        far = np.arange(149) < 139
        assert np.abs(ratio[far] - alpha / beta).max() < 5e-3 * alpha / beta  # O(dx^2) from the finite differences


def test_two_species_eq_24() -> None:
    # Figs. 6-7 setting (beta11 = beta12 = beta22 = 0): the stationary pair is Eq. 24.
    for beta21, n1 in ((0.1, 6.0), (0.5, 6.0), (10.0, 6.0), (10.0, 0.3), (10.0, 1.5)):
        r = _run(beta21=beta21, n1=n1)
        x = r.events["position"]
        s1, s2 = shigesada_pair_eq24(_u(x), DX, n1, 6.0, alpha1=1.0, alpha2=1.0, beta21=beta21)
        assert np.abs(r.events["species1"] - s1).max() < 1e-3 * s1.max()
        assert np.abs(r.events["species2"] - s2).max() < 1e-3 * s2.max()
        # Eq. 23: the gradients have opposite signs exactly where n1 > alpha1 gamma2 / (beta21 gamma1).
        g1, g2 = np.diff(s1), np.diff(s2)
        mid = 0.5 * (s1[1:] + s1[:-1])
        clear = (np.abs(mid - 1.0 / beta21) > 0.05 * (1.0 / beta21)) & (np.abs(g1) > 1e-12)  # not at x = 1
        assert np.all(((g1 * g2) < 0)[clear] == (mid > 1.0 / beta21)[clear])


def test_segregation_grows_with_cross_diffusion() -> None:
    # Fig. 6: as beta21 grows species 2 is pushed out of species 1's range.  Fig. 7: the push is weak
    # when species 1 is rare.
    sc = {b: _run(beta21=b).scalars for b in (0.1, 0.5, 10.0)}
    assert sc[0.1]["overlap"] > sc[0.5]["overlap"] > sc[10.0]["overlap"]
    assert abs(sc[0.1]["species2_peak_position"] - 1.0) < 0.1
    assert sc[10.0]["species2_peak_position"] > 2.4
    assert abs(sc[10.0]["species1_peak_position"] - 1.0) < 0.05
    rare = _run(n1=0.3).scalars
    assert rare["overlap"] > sc[10.0]["overlap"]


def test_coexistence_by_segregation() -> None:
    # Section 5, Fig. 8: without space the parameters give competitive exclusion
    # (mu21/eps2 > mu11/eps1 and mu12/eps1 > mu22/eps2); with segregation both species persist.
    p = _params()
    assert p["mu21"] / p["eps2"] > p["mu11"] / p["eps1"] and p["mu12"] / p["eps1"] > p["mu22"] / p["eps2"]
    r = _run(steps=100, variant="competition")
    sc = r.scalars
    assert sc["species1_total"] > 3.0 and sc["species2_total"] > 2.0
    assert sc["residual"] < 1e-6
    assert abs(sc["species1_peak_position"] - 1.0) < 0.05 and sc["species2_peak_position"] > 2.3
    # The same stationary pattern from other starts (the text after Fig. 8).
    other = _run(steps=100, variant="competition", n1=4.0, n2=8.0)
    assert np.abs(other.events["species2"] - r.events["species2"]).max() < 1e-4
    # Without the cross-diffusion one species dies out.
    gone = _run(steps=100, variant="competition", beta21=0.0, n1=6.3).scalars
    assert gone["species2_total"] < 1e-3 < gone["species1_total"]
