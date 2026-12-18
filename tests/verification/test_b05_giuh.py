"""Verification of PM-380, the geomorphologic instantaneous unit hydrograph
of Rodriguez-Iturbe and Valdes (Water Resources Research, 1979)."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.linalg import expm

from unde import simulate
from unde.analytic_giuh import (
    giuh_initial,
    giuh_iuh,
    giuh_peak,
    giuh_peak_regression,
    giuh_phi14,
    giuh_transitions,
)
from unde.models.catalogue import SPECS

M = next(s for s in SPECS if s.id == "PM-380")


def _params(**kw: float) -> dict[str, float]:
    p = {x.name: x.default for x in M.params}
    p.update(kw)
    return p


def test_initial_and_transition_probabilities() -> None:
    """Eqs. (22)-(26): p_12 + p_13 = 1 and the theta_i(0) sum to 1 with
    theta_1(0) = R_B^2 / R_A^2.  The source says they are proper
    probabilities wherever R_A / R_B >= 1.2; on this grid that holds from
    1.25 up, while R_B = 5, R_A = 6 (ratio 1.2, the first curve of Fig. 5)
    gives theta_3(0) = -0.019."""
    for rb in (2.5, 3.5, 5.0):
        p12, p13 = giuh_transitions(rb)
        assert np.isclose(p12 + p13, 1.0) and 0 <= p13 <= p12 <= 1
        for ra in (3.0, 4.5, 6.0):
            th = giuh_initial(rb, ra)
            assert np.isclose(th.sum(), 1.0) and np.isclose(th[0], rb**2 / ra**2)
            if ra / rb >= 1.25:
                assert th.min() >= 0
    assert np.isclose(giuh_initial(5.0, 6.0)[2], -1 / 54)


def test_partial_fractions_match_the_exponential() -> None:
    """Eq. (13), phi_14(t) of the four-state basin, equals the last entry of
    the first row of Phi(t) = exp(A t) (Eq. 7), and tends to 0 and 1."""
    lam, p13 = np.array([3.0, 1.0, 0.4]), 0.3
    a = np.zeros((4, 4))
    a[0, :3] = [-lam[0], lam[0] * (1 - p13), lam[0] * p13]
    a[1, 1:3] = [-lam[1], lam[1]]
    a[2, 2:] = [-lam[2], lam[2]]
    for t in (0.1, 0.5, 2.0, 10.0):
        assert np.isclose(giuh_phi14(np.array([t]), lam, p13)[0], expm(a * t)[0, 3], atol=1e-12)
    assert abs(giuh_phi14(np.array([0.0]), lam, p13)[0]) < 1e-12
    assert giuh_phi14(np.array([60.0]), lam, p13)[0] > 1 - 1e-9


def test_engine_follows_the_iuh() -> None:
    """Eq. (31): the engine's outflow is the IUH; it starts at zero (the
    two-stage third-order stream), integrates to one and all the rain
    leaves the basin."""
    r = simulate(M, None, _params(), seed=1)
    assert r.stop_reason == "absorbed"
    iuh = r.series["IUH (per hour)"]
    want = giuh_iuh(np.asarray(r.t), 3.2, 5.0, 2.7, 21.6, 2.0)
    np.testing.assert_allclose(iuh, want, atol=1e-10)
    assert iuh[0] == 0.0
    assert abs(trapezoid(iuh, r.t) - 1.0) < 1e-3
    assert np.isclose(r.scalars["at_outlet"], 1.0, atol=1e-6)


def test_peak_scales_with_velocity() -> None:
    """Eqs. (34)-(35) and Figs. 7-8: q_p = theta v and t_p = k / v, so
    q_p t_p does not depend on v."""
    q1, t1 = giuh_peak(3.2, 5.0, 2.7, 21.6, 1.0)
    for v in (0.5, 2.0, 6.0):
        q, t = giuh_peak(3.2, 5.0, 2.7, 21.6, v)
        assert np.isclose(q, q1 * v, rtol=1e-6) and np.isclose(t, t1 / v, rtol=1e-6)


def test_peak_regressions() -> None:
    """Eqs. (44)-(45) and IR = 0.58 (R_B / R_A)^0.55 R_L^0.05: the source's
    regression forms for q_p and t_p, fitted to its IUHs, agree with the
    exact third-order IUH on average to within 8% over the source's ranges
    of the Horton ratios (R_B 2.5-5, R_A 3-6, R_L 1.5-4.1), and every case
    within 25%."""
    errs = []
    for rb in (2.5, 3.5, 5.0):
        for ra in (3.0, 4.5, 6.0):
            for rl in (1.5, 2.5, 4.1):
                if ra / rb < 1.25:
                    continue
                q, t = giuh_peak(rb, ra, rl, 20.0, 2.0)
                qr, tr = giuh_peak_regression(rb, ra, rl, 20.0, 2.0)
                ir = 0.58 * (rb / ra) ** 0.55 * rl**0.05
                errs.append((q / qr - 1, t / tr - 1, q * t / ir - 1))
    e = np.abs(np.array(errs))
    assert len(e) >= 12
    assert np.all(e.mean(axis=0) < 0.08) and np.all(e.max(axis=0) < 0.25)


def test_figure_5_curves() -> None:
    """Fig. 5 (v = 2.5 m/s): four of its five IUHs, read off the figure,
    peak at about 3.5, 1.75, 1.5 and 0.75 per hour near 0.12, 0.3, 0.3 and
    0.55 hours.  L_Omega = L_1 R_L^2."""
    cases = [((4.0, 6.0, 1.5, 0.5), 3.5, 0.12), ((3.0, 4.0, 3.5, 0.25), 1.75, 0.3),
             ((3.0, 4.0, 2.5, 0.5), 1.5, 0.3), ((3.0, 5.0, 2.5, 1.0), 0.75, 0.55)]
    for (rb, ra, rl, l1), q_fig, t_fig in cases:
        q, t = giuh_peak(rb, ra, rl, l1 * rl**2, 2.5)
        assert abs(q / q_fig - 1) < 0.12 and abs(t / t_fig - 1) < 0.15
