"""Verification of PM-331, slime-mould aggregation as an instability (Keller
and Segel, J. Theor. Biol. 26, 1970)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import jn_zeros

from unde import simulate
from unde.analytic_chemotaxis import (
    keller_segel_decay,
    keller_segel_drop_critical,
    keller_segel_equilibrium,
    keller_segel_growth_rate,
    keller_segel_kbar,
    keller_segel_unstable,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-331")
PHYS = ("delta", "d2", "d_rho", "k_max", "k_sat", "f0", "f1")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def _phys(p: dict[str, Any]) -> dict[str, float]:
    rho0 = keller_segel_equilibrium(p["a0"], p["k_max"], p["k_sat"], p["f0"], p["f1"])
    return {"a0": p["a0"], "rho0": rho0, **{k: p[k] for k in PHYS}}


def test_uniform_state() -> None:
    # Eq. 4.2: a0 f(rho0) = k(rho0) rho0, and k_bar = k + rho0 k' (Eq. 4.7).
    for a0, km, ks, f0, f1 in ((0.5, 1.0, 1.0, 1.0, 0.0), (2.0, 3.0, 0.5, 0.2, 0.1), (0.1, 1.0, 4.0, 1.0, 0.5)):
        r = keller_segel_equilibrium(a0, km, ks, f0, f1)
        assert abs(a0 * (f0 + f1 * r) - keller_segel_decay(r, km, ks) * r) < 1e-12
        h = 1e-6
        kp = (keller_segel_decay(r + h, km, ks) - keller_segel_decay(r - h, km, ks)) / (2 * h)
        assert abs(keller_segel_kbar(r, km, ks) - (keller_segel_decay(r, km, ks) + r * kp)) < 1e-8
    # With no perturbation nothing moves.
    run = simulate(M, None, _params(eps=0.0), seed=0, max_steps=20)
    assert max(run.series["amoebae max / mean"]) - 1 < 1e-12


def test_dispersion_relation() -> None:
    # Eq. 4.11 is the characteristic equation of the linear system 4.9.
    p = _phys(_params())
    kbar = keller_segel_kbar(p["rho0"], p["k_max"], p["k_sat"])
    d1, f = p["delta"] * p["a0"] / p["rho0"], p["f0"] + p["f1"] * p["rho0"]
    for q in (0.05, 0.3, 1.0, 3.0):
        big_f = p["f1"] * p["a0"] - kbar - q * q * p["d_rho"]
        mat = np.array([[big_f, f], [d1 * q * q, -p["d2"] * q * q]])
        assert abs(max(np.linalg.eigvals(mat).real) - keller_segel_growth_rate(q, **p)) < 1e-12
    # The amoeba branch has growth rate 0 at q = 0 (amoebae are conserved), so the
    # fastest-growing wave sits at a finite q (a note against the source's "q = 0 grows fastest").
    assert abs(keller_segel_growth_rate(1e-6, **p)) < 1e-10
    qs = np.linspace(0.01, 2.0, 400)
    s = [keller_segel_growth_rate(q, **p) for q in qs]
    assert 0.1 < qs[int(np.argmax(s))] < 1.0


def test_growth_rate_matches_eq_4_11() -> None:
    for kw in ({"mode": 1}, {"mode": 2, "f1": 0.1, "k_sat": 0.5, "delta": 1.5}):
        prm = _params(eps=1e-4, **kw)
        run = simulate(M, None, prm, seed=0, max_steps=30)
        a = np.asarray(run.series["amoebae max / mean"]) - 1.0
        measured = math.log(a[30] / a[10]) / 20.0
        want = keller_segel_growth_rate(2 * math.pi * kw["mode"] / prm["length"], **_phys(prm))
        assert want > 0.02
        assert abs(measured - want) < 0.003 * want


def test_onset_condition() -> None:
    # Eq. 4.13 on the ring's longest wave q = 2 pi / L: onset at delta = D2 (k_bar + D_rho q^2) rho0 / (a0 f).
    prm = _params()
    q = 2 * math.pi / prm["length"]
    crit = prm["d2"] * (0.25 + prm["d_rho"] * q * q) * 1.0 / (prm["a0"] * prm["f0"])
    for delta, grows in ((0.9 * crit, False), (1.1 * crit, True)):
        prm = _params(delta=delta, mode=1, eps=1e-3)
        assert keller_segel_unstable(q, **_phys(prm)) is grows
        a = np.asarray(simulate(M, None, prm, seed=0, max_steps=100).series["amoebae max / mean"]) - 1.0
        assert bool(a[100] > a[0]) is grows
    # Eq. 4.14 (q -> 0) with f' = 0: onset at D1 f / (D2 k_bar) = 1, here delta = 0.5.
    p = _phys(_params(delta=0.5 * 1.001))
    assert keller_segel_unstable(1e-9, **p)
    assert not keller_segel_unstable(1e-9, **_phys(_params(delta=0.5 * 0.999)))


def test_amoebae_clump_and_are_conserved() -> None:
    run = simulate(M, None, _params(), seed=1, max_steps=200)
    sc = run.scalars
    assert sc["unstable"]
    assert abs(sc["amoeba_total"] - 0.5 * 20.0) < 1e-9
    assert sc["peak_amoeba_ratio"] > 3.0
    stable = simulate(M, None, _params(delta=0.5), seed=1, max_steps=200)
    assert not stable.scalars["unstable"]
    assert max(stable.series["amoebae max / mean"]) < 1.02


def test_drop_condition() -> None:
    # Appendix B: in a drop of radius R the first mode has J0'(qR) = 0, qR = 3.8 and q^2 = 45 / A
    # (A = pi R^2); B_c = Phi (1 + Psi / A) is Eq. 4.13 at that q and tends to D2 k_bar as A grows.
    z = jn_zeros(1, 1)[0]
    assert abs(z - 3.8) < 0.04 and abs(z * z * math.pi - 45) < 0.03 * 45
    d2, d_rho, kbar = 1.3, 0.7, 0.25
    for area in (10.0, 100.0, 1e3):
        assert abs(keller_segel_drop_critical(area, d2=d2, d_rho=d_rho, kbar=kbar)
                   - d2 * (kbar + d_rho * 45 / area)) < 1e-12
    assert abs(keller_segel_drop_critical(1e12, d2=d2, d_rho=d_rho, kbar=kbar) - d2 * kbar) < 1e-9
    b1 = keller_segel_drop_critical(5.0, d2=d2, d_rho=d_rho, kbar=kbar)
    b2 = keller_segel_drop_critical(10.0, d2=d2, d_rho=d_rho, kbar=kbar)
    assert b1 > b2  # smaller drops aggregate later (Eq. B.4)
