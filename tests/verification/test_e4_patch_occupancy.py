"""The patch occupancy model (PM-160) against its source: Levins, 'Some
demographic and genetic consequences of environmental heterogeneity for
biological control', Bull. Entomol. Soc. Am. 15, 237-240 (1969).

The source prints Eq. 1, its equilibrium (Eq. 2), a sketch (Fig. 1) and, in
Appendix I, the solution of the formally identical Eq. 6 as integrals
(Eq. 16).  It prints no simulated curve and no value of E or T.  The checks
are of the equation against those closed forms.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from unde import analytic, simulate

CASES = (
    # migration m, extinction E, sites T, start N(0), time limit
    (0.1, 0.05, 100.0, 1.0, 300.0),     # the defaults
    (0.5, 0.02, 40.0, 35.0, 60.0),      # the source's m of an adjacent plot; start above the middle
    (0.02, 0.1, 100.0, 80.0, 100.0),    # the source's m at twice the distance; extinction faster
    (0.1, 0.1, 100.0, 50.0, 400.0),     # extinction exactly as fast as migration
    (0.1, 0.0, 10.0, 0.5, 150.0),       # no extinction: plain logistic filling of the sites
)


def _eq_16(t: float, n0: float, m: float, e: float, sites: float) -> float:
    """Eq. 16 of the source's appendix, read literally with r = m, k = T, p = E:
    x = x0 / { exp(-I(t)) + x0 exp(-I(t)) int_0^t (r/k) exp(I(s)) ds },
    I(t) = int_0^t (r - p) ds, the integrals done numerically."""
    def inner(s: float) -> float:
        return quad(lambda u: m - e, 0.0, s)[0]

    outer = quad(lambda s: (m / sites) * math.exp(inner(s)), 0.0, t, epsabs=1e-13, epsrel=1e-13)[0]
    return n0 / (math.exp(-inner(t)) + n0 * math.exp(-inner(t)) * outer)


def test_solution_is_the_closed_form_of_the_appendix() -> None:
    for m, e, sites, n0, limit in CASES:
        run = simulate("PM-160", migration=m, extinction=e, sites=sites, occupied_0=n0, max_time=limit)
        assert run.stop_reason == "time-limit"
        exact = analytic.levins_occupancy_curve(run.t, n0, m, e, sites)
        assert np.max(np.abs(run.series["occupied"] - exact)) < 1e-8 * sites
        assert np.allclose(run.series["occupied_share"], run.series["occupied"] / sites, rtol=0, atol=1e-15)
        # the appendix's formula with its integrals carried out numerically, at a few times
        for i in (20, 100, 200):
            literal = _eq_16(float(run.t[i]), n0, m, e, sites)
            assert run.series["occupied"][i] == pytest.approx(literal, rel=1e-8, abs=1e-10)


def test_equilibrium_of_eq_2() -> None:
    """'N will reach an equilibrium when the right side of the equation is 0.
    This gives the equilibrium level of N = T (1 - E/m)', from below and from
    above."""
    for m, e, sites in ((0.1, 0.05, 100.0), (0.5, 0.1, 30.0), (0.1, 0.02, 250.0)):
        level = sites * (1.0 - e / m)
        assert analytic.levins_equilibrium(m, e, sites) == pytest.approx(level, rel=1e-14)
        assert m * level * (1.0 - level / sites) - e * level == pytest.approx(0.0, abs=1e-12)
        low = simulate("PM-160", migration=m, extinction=e, sites=sites, occupied_0=0.01 * sites,
                       max_time=60.0 / (m - e))
        high = simulate("PM-160", migration=m, extinction=e, sites=sites, occupied_0=sites,
                        max_time=60.0 / (m - e))
        for run in (low, high):
            assert run.scalars["final_occupied"] == pytest.approx(level, rel=1e-9)
            assert run.scalars["equilibrium_occupied"] == pytest.approx(level, rel=1e-14)
        assert np.all(np.diff(low.series["occupied"]) >= -1e-9)
        assert np.all(np.diff(high.series["occupied"]) <= 1e-9)
        # a start on the equilibrium stays there
        still = simulate("PM-160", migration=m, extinction=e, sites=sites, occupied_0=level, max_time=50.0)
        assert np.max(np.abs(still.series["occupied"] - level)) < 1e-9 * sites


def test_pest_cannot_persist_when_extinction_exceeds_migration() -> None:
    """'when E is greater than m the pest cannot persist' (line E5 of Fig. 1)."""
    for m, e in ((0.1, 0.15), (0.02, 0.1), (0.0, 0.05)):
        run = simulate("PM-160", migration=m, extinction=e, occupied_0=100.0, max_time=20.0 / (e - m))
        assert np.all(np.diff(run.series["occupied"]) < 0)
        assert run.scalars["final_occupied"] < 1e-6 and run.scalars["equilibrium_occupied"] == 0.0
        # once few sites are occupied the decline is exponential at the rate E - m (between
        # 10 and 15 decay times N/T is below 5e-5, so the term m N/T changes the rate by
        # less than 1 part in 1000)
        late = run.series["occupied"][100:151]
        rate = -np.diff(np.log(late)) / np.diff(run.t[100:151])
        assert np.allclose(rate, e - m, rtol=1e-3)
    # at E = m the decline is slower than any exponential: N = N0 / (1 + N0 m t / T)
    edge = simulate("PM-160", migration=0.1, extinction=0.1, occupied_0=50.0, max_time=1000.0)
    assert edge.scalars["final_occupied"] == pytest.approx(50.0 / (1.0 + 50.0 * 0.1 * 1000.0 / 100.0), rel=1e-8)


def test_fig_1_same_change_of_extinction_matters_more_near_the_threshold() -> None:
    """'if E is small compared with m, N is near T, and changes in E have
    relatively little effect.  But when E is large compared with m a small
    change in E is more important' (text to Fig. 1).  By Eq. 2 the same step of
    E always removes the same number of local populations, T dE/m; it is the
    share of the remaining ones that grows towards the threshold E = m."""
    m, sites, step = 0.1, 100.0, 0.01
    finals = []
    for e in (0.01, 0.02, 0.08, 0.09):
        run = simulate("PM-160", migration=m, extinction=e, sites=sites, occupied_0=50.0, max_time=6000.0)
        finals.append(run.scalars["final_occupied"])
    assert finals[0] > 0.89 * sites                      # E small compared with m: N near T
    lost_far, lost_near = finals[0] - finals[1], finals[2] - finals[3]
    assert lost_far == pytest.approx(sites * step / m, rel=1e-6)
    assert lost_near == pytest.approx(sites * step / m, rel=1e-6)
    assert lost_near / finals[2] > 4.0 * lost_far / finals[0]
    assert lost_near / finals[2] == pytest.approx(step / (m - 0.08), rel=1e-6)


def test_inputs_and_start() -> None:
    for bad, message in (({"migration": -0.1}, "migration must be >= 0"),
                         ({"extinction": -1.0}, "extinction must be >= 0"),
                         ({"sites": 0.0}, "sites must be greater than 0"),
                         ({"occupied_0": 101.0}, "must not exceed sites")):
        with pytest.raises(ValueError, match=message):
            simulate("PM-160", max_time=1.0, **bad)
    for initial in ([1.0, 2.0], [-1.0], [200.0]):
        with pytest.raises(ValueError, match="initial values"):
            simulate("PM-160", initial=initial, max_time=1.0)
    given, default = simulate("PM-160", initial=[1.0], max_time=50.0), simulate("PM-160", max_time=50.0)
    assert np.array_equal(given.series["occupied"], default.series["occupied"])
    assert default.scalars["start_occupied"] == 1.0
    # nobody to send migrants: nothing happens
    assert np.all(simulate("PM-160", occupied_0=0.0, max_time=50.0).series["occupied"] == 0.0)
