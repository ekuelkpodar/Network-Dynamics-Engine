"""Verification of PM-359, communicative and cultural memory (Candia,
Jara-Figueroa, Rodriguez-Sickert, Barabasi and Hidalgo, Nature Human
Behaviour, 2019)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from unde import simulate
from unde.analytic_memory import (
    memory_attention,
    memory_communicative,
    memory_critical_time,
    memory_cultural,
    memory_decay_rate,
    memory_exact_critical_time,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-359")
FIG2B = ((0.75, 0.05, 0.10), (0.75, 0.05, 0.03), (0.75, 0.005, 0.10), (0.25, 0.005, 0.10))


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_eqs_4_to_6_solve_eqs_2_and_3() -> None:
    """u(0) = N, v(0) = 0: Eqs. 4-5 solve Eqs. 2-3 and S = u + v is Eq. 6 (and Eq. 16)."""
    t = np.linspace(0, 80, 81)
    for p, q, r in FIG2B:
        a = np.array([[-(p + r), 0.0], [r, -q]])

        def rhs(_t: float, y: np.ndarray, a: np.ndarray = a) -> np.ndarray:
            return np.asarray(a @ y)

        sol = solve_ivp(rhs, (0, 80), [2.0, 0.0], t_eval=t, rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(sol.y[0], memory_communicative(t, p, q, r, 2.0), rtol=1e-7, atol=1e-13)
        np.testing.assert_allclose(sol.y[1], memory_cultural(t, p, q, r, 2.0), rtol=1e-7, atol=1e-13)
        s16 = 2.0 * (np.exp(-(p + r) * t) + r / (p + r - q) * (np.exp(-q * t) - np.exp(-(p + r) * t)))
        np.testing.assert_allclose(memory_attention(t, p, q, r, 2.0), s16, rtol=1e-12)
        np.testing.assert_allclose(sol.y[0] + sol.y[1], s16, rtol=1e-7, atol=1e-13)


def test_biexponential_shape() -> None:
    """S starts at N with decay rate p (communicative loss; the transfer r is kept) and
    ends decaying at the cultural rate q, the fast-then-slow curve of Fig. 2a."""
    for p, q, r in FIG2B:
        assert abs(float(memory_decay_rate(0.0, p, q, r)) - p) < 1e-12
        assert abs(float(memory_decay_rate(400.0, p, q, r)) - q) < 1e-9
        rate = memory_decay_rate(np.linspace(0, 80, 400), p, q, r)
        assert np.all(np.diff(rate) <= 1e-15)  # the decay slows down monotonically
    s = memory_attention(np.array([0.0, 80.0]), 0.75, 0.05, 0.10)
    assert abs(s[0] - 1.0) < 1e-12  # S(0) = N
    assert abs(s[1] / (0.10 / 0.80 * np.exp(-0.05 * 80)) - 1) < 1e-12  # late on only cultural memory is left


def test_critical_time_eq_23() -> None:
    """Eq. 7 (Eq. 23 with delta = 1) approximates the age at which the decay rate of S
    falls to 2q (Eq. 17): within 4% for the Fig. 2b parameters, better when q << p,
    and Eq. 23 shifts by -log(delta)/(p + r - q) for other delta."""
    for p, q, r in FIG2B:
        approx, exact = memory_critical_time(p, q, r), memory_exact_critical_time(p, q, r)
        assert abs(approx / exact - 1) < 0.04
        assert abs(float(memory_decay_rate(exact, p, q, r)) - 2 * q) < 1e-9
    assert abs(memory_critical_time(0.75, 0.005, 0.10) / memory_exact_critical_time(0.75, 0.005, 0.10) - 1) < 0.005
    shift = memory_critical_time(0.75, 0.05, 0.10, 2.0) - memory_critical_time(0.75, 0.05, 0.10)
    assert abs(shift + np.log(2.0) / 0.80) < 1e-12


def test_engine_rows_and_discrete_update() -> None:
    """The engine's yearly rows are Eqs. 4-6; the discrete variant follows
    u(t+1) = (1 - p - r) u(t), v(t+1) = (1 - q) v(t) + r u(t) exactly and stays
    close to the continuous curve while the rates are small."""
    r = simulate(M, None, _params(), seed=0)
    t = np.asarray(r.t)
    np.testing.assert_allclose(r.series["attention S"], memory_attention(t, 0.75, 0.05, 0.10), rtol=1e-9)
    assert abs(r.scalars["critical_time"] - memory_critical_time(0.75, 0.05, 0.10)) < 1e-12
    d = simulate(M, None, _params(p=0.05, q=0.005, r=0.02), seed=0, variant="discrete", max_steps=30)
    u = d.series["communicative memory u"]
    v = d.series["cultural memory v"]
    np.testing.assert_allclose(u[1:], 0.93 * np.asarray(u[:-1]), rtol=1e-12)
    np.testing.assert_allclose(v[1:], 0.995 * np.asarray(v[:-1]) + 0.02 * np.asarray(u[:-1]), rtol=1e-12)
    cont = memory_attention(np.asarray(d.t), 0.05, 0.005, 0.02)
    assert np.max(np.abs(np.asarray(d.series["attention S"]) / cont - 1)) < 0.05
