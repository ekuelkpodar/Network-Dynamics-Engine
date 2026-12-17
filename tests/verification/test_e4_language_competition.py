"""The language competition (PM-175) against its source: Abrams and Strogatz,
'Modelling the dynamics of language death', Nature 424, 900 (2003).

The source prints one equation, the exponent a = 1.31 +- 0.25 and the fitted
status s of five data sets; it prints neither c nor x(0) nor the census data,
so its fitted curves cannot be recomputed.  The checks are of the equation: a
case with a known solution (a = 1, the logistic curve), the source's statement
about the fixed points, its symmetry between the two languages, and the
direction of change for the statuses of its Fig. 1.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from unde import analytic, simulate
from unde.models import get


def test_exponent_one_is_the_logistic_curve() -> None:
    """For a = 1, Eq. 1 is dx/dt = c (2s - 1) x (1 - x), solved in closed form."""
    for s, c, x0 in ((0.3, 1.0, 0.8), (0.75, 2.5, 0.05)):
        run = simulate("PM-175", status=s, exponent=1.0, rate=c, share_0=x0, max_time=12.0)
        exact = analytic.language_logistic(run.t, x0, c, s)
        assert np.max(np.abs(run.series["share_x"] - exact)) < 1e-9
        assert np.allclose(run.series["share_x"] + run.series["share_y"], 1.0, atol=1e-15)


def test_only_the_two_pure_states_are_stable_for_the_fitted_exponent() -> None:
    """'equation (1) generically has three fixed points. Of these, only x = 0
    and x = 1 are stable': a start just below the third point ends at 0, a
    start just above it at 1, and a start on it stays."""
    for s, a in ((0.33, 1.31), (0.46, 1.31), (0.55, 1.2), (0.4, 1.56)):
        tip = analytic.language_tipping_point(s, a)
        # the third fixed point: the two switching flows balance there
        assert (1 - tip) * tip ** a * s == pytest.approx(tip * (1 - tip) ** a * (1 - s), rel=1e-12)
        low = simulate("PM-175", status=s, exponent=a, share_0=tip - 0.01, max_time=3000.0)
        high = simulate("PM-175", status=s, exponent=a, share_0=tip + 0.01, max_time=3000.0)
        assert low.scalars["final_share_x"] < 1e-9 and high.scalars["final_share_x"] > 1 - 1e-9
        assert np.all(np.diff(low.series["share_x"]) <= 1e-12) and np.all(np.diff(high.series["share_x"]) >= -1e-12)
        assert low.scalars["tipping_point"] == pytest.approx(tip)
        on = simulate("PM-175", status=s, exponent=a, share_0=tip, max_time=5.0)
        assert np.max(np.abs(on.series["share_x"] - tip)) < 1e-9
    # the pure states themselves do not move
    for x0 in (0.0, 1.0):
        still = simulate("PM-175", share_0=x0, max_time=50.0)
        assert np.all(still.series["share_x"] == x0)


def test_symmetry_of_the_two_languages() -> None:
    """'interchanging languages should yield the same transition probability
    as a swap in the fraction of speakers and relative status':
    x(t; s, x0) = 1 - x(t; 1 - s, 1 - x0)."""
    one = simulate("PM-175", status=0.33, share_0=0.7, max_time=40.0)
    other = simulate("PM-175", status=0.67, share_0=0.3, max_time=40.0)
    assert np.max(np.abs(one.series["share_x"] - other.series["share_y"])) < 1e-10
    # equal status and equal shares: nothing changes
    even = simulate("PM-175", status=0.5, share_0=0.5, max_time=40.0)
    assert np.max(np.abs(even.series["share_x"] - 0.5)) < 1e-12


def test_rate_only_sets_the_unit_of_time() -> None:
    """c multiplies the whole right-hand side: x(t; c) = x(c t; 1).  Compared
    with an independent integration of Eq. 1 written out here."""
    s, a, x0 = 0.4, 1.31, 0.75

    def rhs(t: float, y: np.ndarray) -> list[float]:
        x = y[0]
        return [(1 - x) * x ** a * s - x * (1 - x) ** a * (1 - s)]

    slow = simulate("PM-175", status=s, exponent=a, share_0=x0, rate=1.0, max_time=30.0)
    fast = simulate("PM-175", status=s, exponent=a, share_0=x0, rate=3.0, max_time=10.0)
    assert np.max(np.abs(slow.series["share_x"] - fast.series["share_x"])) < 1e-9
    ref = solve_ivp(rhs, (0.0, 30.0), [x0], method="LSODA", rtol=1e-11, atol=1e-13, t_eval=slow.t)
    assert np.max(np.abs(slow.series["share_x"] - ref.y[0])) < 1e-8


def test_fig_1_statuses_all_lead_to_decline_from_their_plotted_start() -> None:
    """Fig. 1: the endangered language declines in all four panels.  With the
    printed s of each panel and a = 1.31 the tipping point lies above the
    largest share on the panel's axis (0.9, 0.7, 0.14, 0.5), so the model
    declines from any share shown.  The default parameters are the source's."""
    for s, top in ((0.33, 0.9), (0.26, 0.7), (0.40, 0.14), (0.46, 0.5), (0.43, 0.5)):
        assert analytic.language_tipping_point(s, 1.31) > top
        run = simulate("PM-175", status=s, share_0=top, max_time=2000.0)
        assert np.all(np.diff(run.series["share_x"]) <= 0) and run.scalars["final_share_x"] < 1e-6
    spec = {p.name: p for p in get("PM-175").params}
    assert spec["exponent"].default == 1.31 and spec["exponent"].default_origin == "source"
    assert spec["status"].default == 0.33 and spec["status"].default_origin == "source"
    assert spec["rate"].default_origin == spec["share_0"].default_origin == "chosen"
    # an exponent below 1 (outside the source's range) gives coexistence at the same point
    mixed = simulate("PM-175", status=0.4, exponent=0.8, share_0=0.9, max_time=400.0)
    assert mixed.scalars["final_share_x"] == pytest.approx(analytic.language_tipping_point(0.4, 0.8), abs=1e-8)
