"""Verification of PM-504, HIV-1 decay after a protease inhibitor
(Perelson, Neumann, Markowitz, Leonard and Ho, Science, 1996)."""

from __future__ import annotations

from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_viral import (
    viral_fit_eq6,
    viral_generation_time,
    viral_infected_eq7,
    viral_load_eq6,
    viral_sampling_days,
    viral_trajectory,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-504")


def _params(**kw: float) -> dict[str, Any]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_eq6_and_eq7_solve_the_model() -> None:
    """With eta = 1, V_I + V_NI from Eqs. 3-5 is Eq. 6 and T* is Eq. 7 (note 15)."""
    t = np.linspace(0, 7, 50)
    for c, d in ((3.07, 0.49), (2.06, 0.53), (3.81, 0.26)):
        x = viral_trajectory(t, c, d, 1.0)
        np.testing.assert_allclose(x[:, 1] + x[:, 2], viral_load_eq6(t, c, d), rtol=1e-9)
        np.testing.assert_allclose(x[:, 0], viral_infected_eq7(t, c, d), rtol=1e-9)
        np.testing.assert_allclose(x[:, 1], np.exp(-c * t), rtol=1e-9)  # V_I = V0 e^(-ct)


def test_shoulder_then_exponential_decay() -> None:
    """Fig. 1: an initial lag (dV/dt = 0 at t = 0, as infected cells keep producing),
    then an approximately exponential decline at the slower rate delta."""
    c, d = 3.07, 0.49
    h = 1e-6
    assert abs((viral_load_eq6(h, c, d) - 1.0) / h) < 1e-4
    t = np.array([5.0, 7.0])
    v = viral_load_eq6(t, c, d)
    assert abs(-np.log(v[1] / v[0]) / 2.0 - d) < 1e-3


def test_table_1_half_lives_and_table_2_generation_times() -> None:
    """t1/2 = ln 2/c and ln 2/delta (Table 1); tau = 1/c + 1/delta (Table 2), per patient."""
    rows = {102: (3.81, 0.26, 0.18, 2.67, 4.1), 103: (2.73, 0.68, 0.25, 1.02, 1.8),
            104: (3.68, 0.50, 0.19, 1.39, 2.3), 105: (2.06, 0.53, 0.34, 1.31, 2.4),
            107: (3.09, 0.50, 0.22, 1.39, 2.3)}
    for c, d, tv, tc, tau in rows.values():
        assert round(np.log(2) / c, 2) == tv and round(np.log(2) / d, 2) == tc
        assert round(viral_generation_time(c, d), 1) == tau
    s = simulate(M, None, _params(), seed=0, max_steps=2).scalars
    assert abs(s["virion_life_span_days"] - 0.33) < 0.01 and abs(s["infected_cell_life_span_days"] - 2.04) < 0.01


def test_note_12_imperfect_drug_fits() -> None:
    """Note 12: data made with c = 3, delta = 0.5 and efficacy eta = 1, 0.99, 0.95, 0.90,
    fitted by Eq. 6 (which assumes eta = 1), give c = 3.000, 3.003, 3.015, 3.028 and
    delta = 0.500, 0.494, 0.470, 0.441."""
    t = viral_sampling_days()
    want = {1.0: (3.000, 0.500), 0.99: (3.003, 0.494), 0.95: (3.015, 0.470), 0.90: (3.028, 0.441)}
    for eta, (c, d) in want.items():
        x = viral_trajectory(t, 3.0, 0.5, eta)
        fc, fd, _ = viral_fit_eq6(t, x[:, 1] + x[:, 2])
        assert abs(fc - c) < 0.0015 and abs(fd - d) < 0.0015
        s = simulate(M, None, _params(c=3.0, delta=0.5, eta=eta), seed=0, max_steps=2).scalars
        assert abs(s["fitted_c"] - fc) < 1e-6 and abs(s["fitted_delta"] - fd) < 1e-6


def test_engine_follows_the_solution() -> None:
    """The engine's hourly rows over a week equal Eq. 6 times V0 (eta = 1)."""
    r = simulate(M, None, _params(), seed=0)
    t = np.asarray(r.t)
    v = np.asarray(r.series["plasma virions"])
    np.testing.assert_allclose(v, 216e3 * viral_load_eq6(t, 3.07, 0.49), rtol=1e-8)
    assert len(t) == 169 and abs(t[-1] - 7.0) < 1e-9
    assert abs(r.series["infectious virions"][-1] / 216e3 - np.exp(-3.07 * 7)) < 1e-12
